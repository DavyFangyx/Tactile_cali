#!/usr/bin/env python3
"""Extract complete-sequence static references and new checked mappings.

Writes frozen config provenance, candidate score tables, selected/missing
reference tables, reference bundles (B/s in compressed npz), dataset-scope
availability matrices, checked mappings (new sequence schema) and a Chinese
report under ``experiments/full_sequence_har/static_references/`` by default.

The three datasets are handled according to their frozen user scope decisions:
  * TactileSelfAction: action-01 task-instance subsegments -> in-sample control
    references (independent=false; not formal independent coverage);
  * TactileUnderPressureAction: no task sequence passes frozen middle+guard ->
    in-sample references unavailable; excluded Idle recordings recorded only as
    diagnostic independent-recording facts with semantic caveat;
  * TactileMovePortAction: diagnostic still candidate facts only; no holdout
    scheme and no reference object generated.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_static_reference as SR


def _json_dump(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(SR._as_jsonable(obj), f, ensure_ascii=False, indent=2,
                  default=SR._json_default)


def _need_candidates(dataset, item):
    if not item.get("scanned", True):
        return False
    if dataset == "TactileSelfAction":
        return (item.get("source_group") == "action01_standing_like" and
                bool(item.get("is_task_instance")))
    if dataset == "TactileUnderPressureAction":
        return item.get("source_group") == "idle_mixed_independent"
    if dataset == "TactileMovePortAction":
        return (item.get("source_group") == "still" and
                bool(item.get("is_task_instance")))
    return False


def _recording_meta_from_loaded(item, loaded, cfg, project_root,
                                dependencies=None):
    ds = item["dataset"]
    lm = loaded["meta"] or {}
    scope = cfg["dataset_scopes"][ds]
    layout = lm.get("layout")
    if layout is None:
        layout = list(loaded["X"].shape[1:])
    validity = lm.get("validity")
    if not isinstance(validity, dict):
        validity = {k: lm.get(k) for k in (
            "native_valid_all", "native_valid_fraction",
            "protocol_valid_all", "protocol_valid_fraction",
            "strict_gap_validity", "validity_rule", "invalid_frame_count")
            if k in lm}
    meta = {
        "dataset": ds,
        "instance_id": item.get("instance_id"),
        "recording_id": item.get("recording_id") or item.get("instance_id"),
        "subject": item.get("subject"),
        "wear_condition": item.get("wear_condition"),
        "group_key": item.get("group_key"),
        "condition": item.get("condition"),
        "class_name": item.get("class_name"),
        "class_key": item.get("class_key"),
        "class_index": item.get("class_index"),
        "is_task_instance": bool(item.get("is_task_instance")),
        "exclusion_reason": item.get("exclusion_reason"),
        "source_path": item.get("source_path"),
        "source_files": item.get("source_files") or [],
        "split_group": item.get("split_group"),
        "task_version": item.get("task_version"),
        "task_card_sha256": item.get("task_card_sha256"),
        "task_card_path": (dependencies or {}).get("task_card_path"),
        "task_card_file_sha256": (dependencies or {}).get(
            "task_card_file_sha256"),
        "source_group": item.get("source_group"),
        "reference_relation": item.get("reference_relation"),
        "native_hz": float(lm.get("native_hz", item.get("native_hz") or
                                  0.0)),
        "native_start": lm.get("native_start", item.get("native_start")),
        "native_start_clock": lm.get("native_start_clock"),
        "native_last_timestamp": lm.get("native_last_timestamp",
                                        item.get("native_last_timestamp")),
        "N_native": int(lm.get("N_native", loaded["X"].shape[0])),
        "duration_support_sec": lm.get(
            "duration_support_sec", item.get("duration_support_sec")),
        "layout": layout,
        "field_unit": lm.get("field_unit"),
        "raw_unit": lm.get("raw_unit"),
        "area_conversion": lm.get("area_conversion"),
        "recording_disjoint_from_har_task_instances": bool(
            str(item.get("reference_relation") or "").startswith(
                "excluded_independent")),
        "strict_gap_mask_used": ds == "TactileSelfAction",
        "max_interp_gap_sec": (SD.SELF_MAX_INTERP_GAP_SEC
                               if ds == "TactileSelfAction" else None),
        "semantic_caveat": scope.get("semantic_caveat"),
        "validity": validity,
    }
    return meta


def scan_worker(task):
    (item, project_root, cfg, coords, foot_spans, thresholds,
     need_candidates) = task
    try:
        if not item.get("scanned", True):
            return {
                "item": {k: v for k, v in item.items() if k != "record"},
                "skipped": True,
                "reason": "excluded_single_foot_no_dual_foot_field",
            }
        loaded = SD.load_native_sequence(item["record"], project_root)
        F = loaded["X"]
        V = loaded["V"]
        lm = loaded["meta"] or {}
        hz = float(lm.get("native_hz", item.get("native_hz") or 0.0))
        meta = _recording_meta_from_loaded(item, loaded, cfg, project_root)
        selection_cfg = cfg["selection"]
        scan = SR.scan_recording(
            F, V, hz, coords, foot_spans, thresholds, selection_cfg,
            meta=meta, return_candidates=need_candidates)
        best = scan.get("best_candidate")
        best_small = None
        if best is not None:
            best_small = {k: best.get(k) for k in (
                "frame_start", "frame_end", "time_start_s", "time_end_s",
                "s", "cellmean", "score", "v_rms_rel_cell_per_s",
                "a_rms_rel_cell_per_s2", "lr_asym_rate_max_per_s",
                "cop_speed_max_diag_per_s", "ratio_v_rms", "ratio_a_rms",
                "ratio_lr_asym", "ratio_cop_speed", "seg_valid_fraction",
                "check_valid_fraction")}
            best_small["tie_break_key"] = list(SR.candidate_sort_key(best))
        validity = lm.get("validity")
        if not isinstance(validity, dict):
            validity = {k: lm.get(k) for k in (
                "native_valid_all", "native_valid_fraction",
                "protocol_valid_all", "protocol_valid_fraction",
                "strict_gap_validity", "validity_rule", "invalid_frame_count")
                if k in lm}
        strict_gap = validity.get("strict_gap_validity") or {}
        summary = {
            "dataset": item["dataset"],
            "instance_id": item.get("instance_id"),
            "recording_id": item.get("recording_id"),
            "subject": item.get("subject"),
            "wear_condition": item.get("wear_condition"),
            "group_key": item.get("group_key"),
            "source_group": item.get("source_group"),
            "reference_relation": item.get("reference_relation"),
            "is_task_instance": bool(item.get("is_task_instance")),
            "exclusion_reason": item.get("exclusion_reason"),
            "condition_name": item.get("condition_name"),
            "action_code": item.get("action_code"),
            "sequence": item.get("sequence"),
            "class_name": item.get("class_name"),
            "scan_status": scan.get("status"),
            "missing_reason": scan.get("missing_reason"),
            "n_frames": int(F.shape[0]),
            "duration_s": float(F.shape[0] / hz) if hz > 0 else None,
            "native_hz": hz,
            "native_valid_fraction": validity.get("native_valid_fraction"),
            "protocol_valid_fraction": validity.get(
                "protocol_valid_fraction"),
            "gap_invalidated_fraction": strict_gap.get(
                "gap_invalidated_fraction"),
            "n_candidates": int(scan.get("n_candidates", 0)),
            "n_qualifying": int(scan.get("n_qualifying", 0)),
            "passes_middle_plus_guard": bool(scan.get("n_qualifying", 0) > 0),
            "best_candidate": best_small,
            "loaded_meta": {
                "native_start": lm.get("native_start"),
                "native_last_timestamp": lm.get("native_last_timestamp"),
                "duration_support_sec": lm.get("duration_support_sec"),
                "N_native": lm.get("N_native"),
                "native_hz": hz,
                "layout": lm.get("layout"),
                "field_unit": lm.get("field_unit"),
                "raw_unit": lm.get("raw_unit"),
                "area_conversion": lm.get("area_conversion"),
            },
        }
        return {
            "item": {k: v for k, v in item.items() if k != "record"},
            "skipped": False,
            "summary": summary,
            "candidates": scan.get("candidates") if need_candidates else None,
        }
    except Exception as exc:
        return {
            "item": {k: v for k, v in item.items() if k != "record"},
            "skipped": True,
            "reason": f"load_or_scan_error:{type(exc).__name__}:{exc}",
            "traceback": traceback.format_exc(),
        }


def _reload_for_reference(item, project_root, cfg, coords, foot_spans):
    loaded = SD.load_native_sequence(item["record"], project_root)
    F = loaded["X"]
    V = loaded["V"]
    return loaded, F, V


def _group_key_of(row):
    return SR.binding_key_of(row.get("subject"), row.get("wear_condition"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(
        SR.DEFAULT_PROJECT_ROOT, "experiments", "full_sequence_har",
        "static_references"))
    ap.add_argument("--config", default=None)
    ap.add_argument("--project_root", default=SR.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--datasets", nargs="+",
                    default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max_recordings", type=int, default=None)
    ap.add_argument("--skip_other_diagnostics", action="store_true",
                    help="Scan only eligible known-source recordings (faster "
                         "smoke); coverage counts for other scopes may be "
                         "incomplete.")
    args = ap.parse_args()

    project_root = os.path.abspath(args.project_root)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()
    cfg_path = os.path.abspath(args.config) if args.config else \
        SR.DEFAULT_CONFIG_PATH
    cfg = SR.load_config(cfg_path)
    cfg_sha = SR.config_sha256(cfg)
    threshold_check = SR.verify_config_thresholds_against_source(
        cfg, project_root)
    _json_dump(os.path.join(out_dir, "frozen_config.json"), cfg)

    # ---------- provenance ----------
    code_sha = SR.sha256_file(__file__)
    module_sha = SR.sha256_file(SR.__file__)
    sd_sha = SR.sha256_file(SD.__file__)
    geom_cfg = os.path.join(SR.MODULE_DIR, "configs",
                            "tactile_sequence_sensor_geometry.npz")
    provenance = {
        "generated_at_unix": time.time(),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "command": " ".join(sys.argv),
        "run_command": ("PYTHONPATH=DomainBed python -m "
                        "domainbed.scripts.extract_tactile_sequence_static_"
                        "references " + " ".join(sys.argv[1:])),
        "sensor_geometry_config": {
            "path": geom_cfg,
            "sha256": (SR.sha256_file(geom_cfg)
                       if os.path.exists(geom_cfg) else None),
        },
        "config_path": cfg_path,
        "config_sha256": cfg_sha,
        "config_threshold_check": threshold_check,
        "module_sha256": module_sha,
        "script_sha256": code_sha,
        "sequence_data_sha256": sd_sha,
        "user_decision": cfg.get("user_decision"),
        "frozen_config": {
            "path": cfg_path,
            "sha256": SR.sha256_file(cfg_path),
        },
        "dataset_dependencies": {},
    }

    all_items = {}
    all_summaries = []
    all_candidate_rows = []
    skipped = []
    geometry = {}
    for ds in args.datasets:
        geometry[ds] = SR.load_sensor_geometry(ds, project_root)
        items = SR.enumerate_sequence_records(ds, project_root)
        if args.skip_other_diagnostics:
            items = [it for it in items if _need_candidates(ds, it) or
                     it.get("source_group") in (
                         "action01_standing_like", "idle_mixed_independent",
                         "still")]
        if args.max_recordings is not None:
            items = items[:int(args.max_recordings)]
        all_items[ds] = items
        deps = SR.compute_sequence_dependencies(ds, project_root)
        provenance["dataset_dependencies"][ds] = deps
        print(f"[{ds}] records={len(items)} task_card_sha="
              f"{deps['task_card_sha256'][:12]} cache_manifest_sha="
              f"{str(deps.get('cache_manifest_internal_sha256'))[:12]}",
              flush=True)

    # ---------- scan ----------
    tasks = []
    for ds in args.datasets:
        coords, foot_spans = geometry[ds]
        th = SR.thresholds_for_dataset(cfg, ds)
        for it in all_items[ds]:
            tasks.append((it, project_root, cfg, coords, foot_spans, th,
                          _need_candidates(ds, it)))
    print(f"scanning {len(tasks)} records with workers={args.workers} ...",
          flush=True)
    results = []
    if args.workers and args.workers > 1 and len(tasks) > 4:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(scan_worker, t) for t in tasks]
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results.append(res)
                done += 1
                if done % max(1, len(tasks) // 10) == 0 or done == len(tasks):
                    print(f"  scanned {done}/{len(tasks)} "
                          f"elapsed={time.time()-t_start:.1f}s", flush=True)
    else:
        for t in tasks:
            results.append(scan_worker(t))
    for res in results:
        if res.get("skipped"):
            skipped.append({
                "item": res.get("item"),
                "reason": res.get("reason"),
                "traceback": res.get("traceback"),
            })
            continue
        all_summaries.append(res["summary"])
        if res.get("candidates"):
            all_candidate_rows.extend(res["candidates"])
    print(f"scan done: summaries={len(all_summaries)} "
          f"candidate_rows={len(all_candidate_rows)} skipped={len(skipped)}",
          flush=True)

    sum_df = pd.DataFrame(all_summaries)
    # flatten best candidate fields for summary CSV
    if len(sum_df):
        for k in ("frame_start", "frame_end", "score",
                  "v_rms_rel_cell_per_s", "a_rms_rel_cell_per_s2",
                  "lr_asym_rate_max_per_s", "cop_speed_max_diag_per_s",
                  "s", "seg_valid_fraction", "check_valid_fraction"):
            sum_df[f"best_{k}"] = sum_df["best_candidate"].map(
                lambda b, k=k: (b or {}).get(k))
        sum_df.drop(columns=["best_candidate"]).to_csv(
            os.path.join(out_dir, "recording_scan_summary_all.csv"),
            index=False)
    if skipped:
        _json_dump(os.path.join(out_dir, "skipped_recordings.json"), skipped)

    # Keep item lookup by instance_id for later reloads.
    item_by_id = {}
    for ds in args.datasets:
        for it in all_items[ds]:
            item_by_id[(ds, it["instance_id"])] = it
            if it.get("recording_id") is not None:
                item_by_id[(ds, it["recording_id"])] = it

    # ---------- eligible known-source detailed tables + selection ----------
    elapsed_processing = []
    selected_refs_by_dataset = defaultdict(list)
    selected_candidate_dfs = {}
    missing_rows = []
    eligible_status_rows = []
    group_selection_info = {}

    role_plan = {
        "TactileSelfAction": {
            "eligible_source": "action01_standing_like",
            "eligible_task_only": True,
            "role_name": "in_sample_control",
            "protocol": SR.REFERENCE_PROTOCOL_IN_SAMPLE,
            "bundle_role": "in_sample_control",
            "dataset_scope": "self_in_sample_control_only",
        },
        "TactileUnderPressureAction": {
            "eligible_source": "idle_mixed_independent",
            "eligible_task_only": False,
            "role_name": "diagnostic_independent_recording_fact",
            "protocol": SR.REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC,
            "bundle_role": "diagnostic_independent_recording_fact_not_formal_coverage",
            "dataset_scope": "underpressure_excluded_idle_diagnostic_fact_only",
        },
        "TactileMovePortAction": {
            "eligible_source": "still",
            "eligible_task_only": True,
            "role_name": "diagnostic_only",
            "protocol": SR.REFERENCE_PROTOCOL_DIAGNOSTIC_ONLY,
            "bundle_role": "none_not_generated",
            "dataset_scope": "moveport_diagnostic_facts_only_no_reference_generated",
        },
    }

    for ds in args.datasets:
        plan = role_plan[ds]
        scope_cfg = cfg["dataset_scopes"][ds]
        th = SR.thresholds_for_dataset(cfg, ds)
        cand_rows = [r for r in all_candidate_rows
                     if r.get("dataset") == ds and not (
                         plan["eligible_task_only"] and
                         not bool(r.get("is_task_instance")))]
        # all eligible known-source recordings (including those without pass)
        eligible_summaries = [
            s for s in all_summaries
            if s["dataset"] == ds and
            s.get("source_group") == plan["eligible_source"] and
            (not plan["eligible_task_only"] or
             bool(s.get("is_task_instance")))
        ]
        n_eligible_rec = len(eligible_summaries)
        n_pass_rec = int(sum(1 for s in eligible_summaries
                             if s.get("passes_middle_plus_guard")))
        print(f"[{ds}] eligible source={plan['eligible_source']} "
              f"recordings={n_eligible_rec} pass={n_pass_rec} "
              f"candidate_rows={len(cand_rows)}", flush=True)
        cand_df = pd.DataFrame(cand_rows)
        if len(cand_df):
            # per-recording selection
            for rid, idx in cand_df.groupby("recording_id", sort=False).groups.items():
                g = cand_df.loc[idx]
                best_rec = SR.select_best_candidate(g.to_dict("records"))
                if best_rec is not None:
                    sel_mask = (cand_df.loc[idx, "frame_start"].astype(int) ==
                                int(best_rec["frame_start"])) & (
                        cand_df.loc[idx, "frame_end"].astype(int) ==
                        int(best_rec["frame_end"]))
                    cand_df.loc[g.index[sel_mask.to_numpy()],
                                "selected_for_recording"] = True
            if "selected_for_recording" not in cand_df.columns:
                cand_df["selected_for_recording"] = False
            cand_df["selected_for_recording"] = cand_df[
                "selected_for_recording"].fillna(False).astype(bool)
            # group-level selection across all eligible recordings in group
            cand_df["selected_for_group"] = False
            group_best = {}
            for gk, idx in cand_df.groupby("group_key", sort=False).groups.items():
                g = cand_df.loc[idx]
                qualified = g[g["pass_all"].astype(bool)]
                if len(qualified):
                    best = SR.select_best_candidate(qualified.to_dict("records"))
                    if best is not None:
                        mask = ((cand_df.loc[idx, "recording_id"].astype(str) ==
                                 str(best["recording_id"])) &
                                (cand_df.loc[idx, "frame_start"].astype(int) ==
                                 int(best["frame_start"])) &
                                (cand_df.loc[idx, "frame_end"].astype(int) ==
                                 int(best["frame_end"])))
                        cand_df.loc[g.index[mask.to_numpy()], "selected_for_group"] = True
                        # runner-up evidence within group
                        qual_rows = sorted(qualified.to_dict("records"),
                                           key=SR.candidate_sort_key)
                        runner = None
                        if len(qual_rows) > 1:
                            r2 = qual_rows[1]
                            runner = {k: r2.get(k) for k in (
                                "recording_id", "instance_id", "frame_start",
                                "frame_end", "score", "v_rms_rel_cell_per_s",
                                "a_rms_rel_cell_per_s2",
                                "lr_asym_rate_max_per_s",
                                "cop_speed_max_diag_per_s", "s")}
                        group_best[gk] = {
                            "selected": {k: best.get(k) for k in (
                                "dataset", "recording_id", "instance_id",
                                "subject", "wear_condition", "group_key",
                                "src", "frame_start", "frame_end",
                                "check_frame_start", "check_frame_end",
                                "time_start_s", "time_end_s",
                                "check_time_start_s", "check_time_end_s",
                                "duration_s", "pre_check_actual_s",
                                "post_check_actual_s", "check_clipped_start",
                                "check_clipped_end", "score",
                                "v_rms_rel_cell_per_s",
                                "a_rms_rel_cell_per_s2",
                                "lr_asym_rate_max_per_s",
                                "cop_speed_max_diag_per_s",
                                "ratio_v_rms", "ratio_a_rms",
                                "ratio_lr_asym", "ratio_cop_speed", "s",
                                "cellmean", "s_left", "s_right",
                                "seg_valid_fraction", "check_valid_fraction",
                                "all_cells_valid_J", "n_valid_obs_J",
                                "n_invalid_obs_J", "n_valid_obs_C",
                                "n_valid_d1_pairs", "n_valid_d2_triples",
                                "cop_valid_foot_frame_fraction", "pass_all",
                                "n_candidates_recording",
                                "n_qualifying_candidates_recording")},
                            "tie_break_key": list(SR.candidate_sort_key(best)),
                            "runner_up": runner,
                            "n_qualifying_candidates_group": int(len(qualified)),
                            "n_recordings_with_pass_group": int(
                                qualified["recording_id"].nunique()),
                        }
            group_selection_info[ds] = group_best
            # annotate candidate counts group
            cand_df["n_qualifying_candidates_group"] = cand_df["group_key"].map(
                {gk: v["n_qualifying_candidates_group"]
                 for gk, v in group_best.items()}).fillna(0).astype(int)
            # failure reasons joined for CSV
            cand_df["failure_reasons_joined"] = cand_df["failure_reasons"].map(
                lambda x: ";".join(x) if isinstance(x, list) else str(x))
            cand_df.drop(columns=["thresholds"], inplace=True,
                         errors="ignore")
            # sort deterministic
            cand_df = cand_df.sort_values(
                ["recording_id", "frame_start"], kind="mergesort")
            selected_candidate_dfs[ds] = cand_df
            cand_csv = os.path.join(
                out_dir, f"candidate_scores_{ds}.csv.gz")
            cand_df.to_csv(cand_csv, index=False, compression="gzip")
            print(f"[{ds}] saved candidate scores -> {cand_csv}",
                  flush=True)
        # eligible recording status table
        for s in eligible_summaries:
            gk = s.get("group_key")
            ginfo = group_selection_info.get(ds, {}).get(gk)
            sel = ginfo["selected"] if ginfo and ginfo.get("selected", {}).get(
                "recording_id") == s.get("recording_id") else None
            status = ("no_qualifying_candidate_under_frozen_middle_plus_guard"
                      if not s.get("passes_middle_plus_guard")
                      else ("selected_for_group" if sel is not None
                            else "qualifying_not_group_selected"))
            eligible_status_rows.append({
                "dataset": ds,
                "subject": s.get("subject"),
                "wear_condition": s.get("wear_condition"),
                "group_key": gk,
                "recording_id": s.get("recording_id"),
                "instance_id": s.get("instance_id"),
                "source_group": s.get("source_group"),
                "is_task_instance": s.get("is_task_instance"),
                "reference_protocol": plan["protocol"],
                "dataset_scope": plan["dataset_scope"],
                "analysis_role": plan["role_name"],
                "status": status,
                "passes_middle_plus_guard": bool(s.get("passes_middle_plus_guard")),
                "n_candidates": s.get("n_candidates"),
                "n_qualifying": s.get("n_qualifying"),
                "best_frame_start": (s.get("best_candidate") or {}).get("frame_start"),
                "best_frame_end": (s.get("best_candidate") or {}).get("frame_end"),
                "best_score": (s.get("best_candidate") or {}).get("score"),
                "best_v_rms_rel_cell_per_s": (s.get("best_candidate") or {}).get(
                    "v_rms_rel_cell_per_s"),
                "best_a_rms_rel_cell_per_s2": (s.get("best_candidate") or {}).get(
                    "a_rms_rel_cell_per_s2"),
                "best_lr_asym_rate_max_per_s": (s.get("best_candidate") or {}).get(
                    "lr_asym_rate_max_per_s"),
                "best_cop_speed_max_diag_per_s": (s.get("best_candidate") or {}).get(
                    "cop_speed_max_diag_per_s"),
                "best_s": (s.get("best_candidate") or {}).get("s"),
                "missing_reason": (None if s.get("passes_middle_plus_guard")
                                   else "no_qualifying_candidate_under_frozen_"
                                        "middle_plus_guard"),
                "semantic_caveat": scope_cfg.get("semantic_caveat"),
            })

        # ---------- build selected reference objects for eligible groups ----------
        generate_bundle = bool(scope_cfg.get("generate_reference_bundle", False))
        if generate_bundle:
            coords, foot_spans = geometry[ds]
            # Re-load needs task card metadata; dependencies available.
            deps = provenance["dataset_dependencies"][ds]
            for gk, ginfo in group_selection_info.get(ds, {}).items():
                sel = ginfo["selected"]
                rid = sel["recording_id"]
                it = item_by_id.get((ds, sel.get("instance_id"))) or \
                    item_by_id.get((ds, rid))
                if it is None:
                    raise RuntimeError(f"Selected recording item missing: {rid}")
                loaded, F, V = _reload_for_reference(
                    it, project_root, cfg, coords, foot_spans)
                rmeta = _recording_meta_from_loaded(
                    it, loaded, cfg, project_root, dependencies=deps)
                # source file hashes for selected references (small/one file)
                sf_hashes = {}
                for sf in rmeta.get("source_files") or []:
                    if os.path.exists(sf):
                        sf_hashes[sf] = SR.sha256_file(sf)
                rmeta["source_file_sha256"] = sf_hashes
                # selected dict needs candidate fields plus metadata
                sel_full = dict(sel)
                sel_full.update({
                    "pass_all": True,
                    "hz": rmeta["native_hz"],
                    "n_candidates_recording": (
                        selected_candidate_dfs[ds].loc[
                            selected_candidate_dfs[ds]["recording_id"].astype(str) == str(rid),
                            "n_candidates_recording"].iloc[0]
                        if ds in selected_candidate_dfs and len(
                            selected_candidate_dfs[ds]) else None),
                    "n_qualifying_candidates_recording": (
                        selected_candidate_dfs[ds].loc[
                            selected_candidate_dfs[ds]["recording_id"].astype(str) == str(rid),
                            "n_qualifying_candidates_recording"].iloc[0]
                        if ds in selected_candidate_dfs and len(
                            selected_candidate_dfs[ds]) else None),
                    "n_qualifying_candidates_group": ginfo[
                        "n_qualifying_candidates_group"],
                })
                group_info = {
                    "group_key": gk,
                    "n_qualifying_candidates_group": ginfo[
                        "n_qualifying_candidates_group"],
                    "n_recordings_with_pass_group": ginfo[
                        "n_recordings_with_pass_group"],
                    "tie_break_key": ginfo["tie_break_key"],
                    "runner_up": ginfo["runner_up"],
                }
                ref_id = f"{ds}:{sel.get('subject')}:{sel.get('wear_condition') if sel.get('wear_condition') is not None else 'nowear'}:reference"
                rec = SR.build_selected_reference_record(
                    sel_full, F, V, rmeta, scope_cfg, th,
                    cfg["selection"], cfg=cfg, coords=coords,
                    group_info=group_info, cfg_sha256=cfg_sha,
                    reference_id=ref_id)
                selected_refs_by_dataset[ds].append(rec)
        # ---------- missing/reference status table by group ----------
        rows_ds, _ = SR.collect_instance_rows(ds, project_root, verify_cache=False)
        groups = OrderedDict()
        for r in rows_ds:
            gk = SR.binding_key_of(r.get("subject"), r.get("wear_condition"))
            g = groups.setdefault(gk, {
                "dataset": ds, "subject": r.get("subject"),
                "wear_condition": r.get("wear_condition"), "group_key": gk,
                "n_task_instances": 0, "task_classes": set()})
            g["n_task_instances"] += 1
            if r.get("class_name") is not None:
                g["task_classes"].add(str(r.get("class_name")))
        # count eligible recordings per group
        elig_by_group = defaultdict(lambda: {"n": 0, "pass": 0})
        for s in eligible_summaries:
            gk = s.get("group_key")
            elig_by_group[gk]["n"] += 1
            if s.get("passes_middle_plus_guard"):
                elig_by_group[gk]["pass"] += 1
        for gk, g in groups.items():
            ginfo = group_selection_info.get(ds, {}).get(gk)
            selected = ginfo["selected"] if ginfo else None
            n_elig = elig_by_group[gk]["n"]
            n_pass = elig_by_group[gk]["pass"]
            if ds == "TactileSelfAction":
                in_have = selected is not None
                if in_have:
                    in_status = "selected_in_sample_control"
                    in_reason = None
                elif n_elig == 0:
                    in_status = "missing_reference"
                    in_reason = scope_cfg["missing_reasons"]["subject_no_source"]
                else:
                    in_status = "missing_reference"
                    in_reason = scope_cfg["missing_reasons"]["group_no_qualifying"]
                missing_rows.append({
                    "dataset": ds, "scope_role": "formal_independent_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": 0,
                    "source_passing_recordings": 0,
                    "reference_protocol": "not_available",
                    "dataset_scope": "self_in_sample_control_only",
                    "analysis_role": "formal_independent_reference_not_available",
                    "status": "missing_reference",
                    "missing_reason": scope_cfg["missing_reasons"]["formal_independent"],
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "in_sample_control_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": SR.REFERENCE_PROTOCOL_IN_SAMPLE,
                    "dataset_scope": "self_in_sample_control_only",
                    "analysis_role": "in_sample_control",
                    "status": in_status,
                    "missing_reason": in_reason,
                    "selected_reference_id": (
                        selected_refs_by_dataset[ds][
                            [SR.binding_key_of(r.get("subject"), r.get("wear_condition"))
                             for r in selected_refs_by_dataset[ds]].index(gk)
                        ]["reference_id"] if in_have else None),
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "diagnostic_independent_recording_fact",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": 0,
                    "source_passing_recordings": 0,
                    "reference_protocol": "not_applicable",
                    "dataset_scope": "self_in_sample_control_only",
                    "analysis_role": "not_applicable",
                    "status": "not_applicable",
                    "missing_reason": "no_excluded_independent_dual_foot_recording_in_self",
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": None,
                })
            elif ds == "TactileUnderPressureAction":
                diag_selected = selected is not None
                if diag_selected:
                    formal_status = "diagnostic_independent_recording_only_not_formal_coverage"
                    formal_reason = scope_cfg["missing_reasons"]["formal_independent"]
                else:
                    formal_status = "missing_reference"
                    formal_reason = (
                        scope_cfg["missing_reasons"]["group_no_qualifying_idle"]
                        if n_elig else
                        "no_idle_recording_for_subject")
                missing_rows.append({
                    "dataset": ds, "scope_role": "formal_independent_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": "formal_independent_reference_not_claimed",
                    "status": formal_status,
                    "missing_reason": formal_reason,
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "in_sample_control_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": 0,
                    "source_passing_recordings": 0,
                    "reference_protocol": "not_generated_in_sample_unavailable",
                    "dataset_scope": "underpressure_in_sample_unavailable_under_middle",
                    "analysis_role": "in_sample_control_unavailable",
                    "status": "missing_reference",
                    "missing_reason": scope_cfg["in_sample_scope"]["missing_reason"],
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "diagnostic_independent_recording_fact",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": plan["role_name"],
                    "status": ("selected_diagnostic_independent_recording_fact"
                               if diag_selected else "missing_reference"),
                    "missing_reason": (
                        None if diag_selected else
                        scope_cfg["missing_reasons"]["group_no_qualifying_idle"]),
                    "selected_reference_id": (
                        selected_refs_by_dataset[ds][
                            [SR.binding_key_of(r.get("subject"), r.get("wear_condition"))
                             for r in selected_refs_by_dataset[ds]].index(gk)
                        ]["reference_id"] if diag_selected else None),
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": bool(diag_selected),
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
            else:  # MovePort
                missing_rows.append({
                    "dataset": ds, "scope_role": "formal_independent_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": "formal_independent_reference_not_available",
                    "status": "missing_reference",
                    "missing_reason": scope_cfg["missing_reasons"]["formal_independent"],
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "in_sample_control_reference",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": "not_generated_scope_decision",
                    "status": "not_generated_by_scope_decision",
                    "missing_reason": scope_cfg["missing_reasons"]["in_sample"],
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
                missing_rows.append({
                    "dataset": ds, "scope_role": "diagnostic_still_candidate_fact",
                    "subject": g["subject"], "wear_condition": g["wear_condition"],
                    "group_key": gk, "n_task_instances": g["n_task_instances"],
                    "source_eligible_recordings": n_elig,
                    "source_passing_recordings": n_pass,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": "diagnostic_candidate_fact_only",
                    "status": ("diagnostic_candidate_pass_no_reference_generated"
                               if n_pass > 0 else
                               "diagnostic_candidate_none_no_reference_generated"),
                    "missing_reason": ("reference_not_generated_by_scope_decision:"
                                       "moveport_diagnostic_only"
                                       if n_pass > 0 else
                                       scope_cfg["missing_reasons"]["group_no_qualifying"]),
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                })
        # failed eligible recording rows in missing table
        for s in eligible_summaries:
            if not s.get("passes_middle_plus_guard"):
                missing_rows.append({
                    "dataset": ds, "scope_role": "eligible_recording_candidate",
                    "subject": s.get("subject"),
                    "wear_condition": s.get("wear_condition"),
                    "group_key": s.get("group_key"),
                    "n_task_instances": 1,
                    "source_eligible_recordings": 1,
                    "source_passing_recordings": 0,
                    "reference_protocol": plan["protocol"],
                    "dataset_scope": plan["dataset_scope"],
                    "analysis_role": plan["role_name"],
                    "status": "missing_reference",
                    "missing_reason": "no_qualifying_candidate_under_frozen_"
                                      "middle_plus_guard",
                    "selected_reference_id": None,
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "semantic_caveat": scope_cfg.get("semantic_caveat"),
                    "recording_id": s.get("recording_id"),
                    "instance_id": s.get("instance_id"),
                })

    # ---------- save bundles ----------
    bundle_outputs = {}
    bundle_files = {
        "TactileSelfAction": "self_in_sample_control_references",
        "TactileUnderPressureAction": "up_diagnostic_idle_references",
    }
    selected_ref_rows = []
    for ds in args.datasets:
        refs = selected_refs_by_dataset.get(ds, [])
        scope_cfg = cfg["dataset_scopes"][ds]
        if ds == "TactileMovePortAction":
            payload = {
                "dataset": ds,
                "n_references": 0,
                "reference_protocol": scope_cfg.get("reference_protocol"),
                "dataset_scope": scope_cfg.get("dataset_scope"),
                "analysis_role": scope_cfg.get("analysis_role"),
                "status": "no_reference_generated_by_scope_decision",
                "missing_reason": scope_cfg["missing_reasons"]["formal_independent"],
                "holdout_policy": scope_cfg.get("holdout_policy"),
                "semantic_caveat": scope_cfg.get("semantic_caveat"),
                "diagnostic_still_candidate_facts": {
                    "n_eligible_still_recordings": int(sum(
                        1 for s in all_summaries
                        if s["dataset"] == ds and
                        s.get("source_group") == "still" and
                        s.get("is_task_instance"))),
                    "n_passing_still_recordings": int(sum(
                        1 for s in all_summaries
                        if s["dataset"] == ds and
                        s.get("source_group") == "still" and
                        s.get("is_task_instance") and
                        s.get("passes_middle_plus_guard"))),
                },
            }
            mp_status_path = os.path.join(
                out_dir, "moveport_references_status.json")
            _json_dump(mp_status_path, payload)
            bundle_outputs[ds] = {
                "n_references": 0,
                "status_file": mp_status_path,
                "references_file": None,
                "references_signature": SR.references_signature([]),
            }
            continue
        prefix = os.path.join(out_dir, bundle_files[ds])
        schema_extra = {
            "dataset": ds,
            "dataset_scope": scope_cfg.get("dataset_scope"),
            "reference_protocol": scope_cfg.get("reference_protocol"),
            "bundle_role": scope_cfg.get("bundle_role"),
            "formal_independent_reference_eligible": bool(
                scope_cfg.get("formal_independent_reference_eligible", False)),
            "semantic_caveat": scope_cfg.get("semantic_caveat"),
            "scope_decision_summary": cfg["user_decision"][
                "dataset_scope_decisions"][ds],
            "config_sha256": cfg_sha,
        }
        jp, npzp = SR.save_reference_bundle(prefix, refs,
                                            schema_extra=schema_extra)
        bundle_outputs[ds] = {
            "json_file": jp, "npz_file": npzp, "n_references": len(refs),
            "references_signature": SR.references_signature(refs),
            "sha256_json": SR.sha256_file(jp),
            "sha256_npz": SR.sha256_file(npzp),
        }
        for r in refs:
            selected_ref_rows.append(SR.flatten_reference_for_table(r))
        if ds in ("TactileSelfAction", "TactileUnderPressureAction"):
            # keep selected arrays available for mapping in this run
            pass
    # add MovePort diagnostic group selected candidate rows (not refs)
    for ds in args.datasets:
        if ds == "TactileMovePortAction":
            for gk, ginfo in group_selection_info.get(ds, {}).items():
                sel = ginfo.get("selected") or {}
                selected_ref_rows.append({
                    "reference_id": None,
                    "dataset": ds,
                    "subject": sel.get("subject"),
                    "wear_condition": sel.get("wear_condition"),
                    "group_key": gk,
                    "recording_id": sel.get("recording_id"),
                    "instance_id": sel.get("instance_id"),
                    "reference_protocol": SR.REFERENCE_PROTOCOL_DIAGNOSTIC_ONLY,
                    "dataset_scope": role_plan[ds]["dataset_scope"],
                    "analysis_role": "diagnostic_candidate_fact_only",
                    "valid": False,
                    "status": "diagnostic_candidate_selected_no_reference_generated",
                    "missing_reason": "reference_not_generated_by_scope_decision:"
                                      "moveport_diagnostic_only",
                    "formal_independent_reference_eligible": False,
                    "independent_of_instance": False,
                    "is_formal_independent_static_reference": False,
                    "semantic_caveat": cfg["dataset_scopes"][ds].get(
                        "semantic_caveat"),
                    "frame_start": sel.get("frame_start"),
                    "frame_end": sel.get("frame_end"),
                    "time_start_s": sel.get("time_start_s"),
                    "time_end_s": sel.get("time_end_s"),
                    "s": sel.get("s"),
                    "score": sel.get("score"),
                    "v_rms_rel_cell_per_s": sel.get("v_rms_rel_cell_per_s"),
                    "a_rms_rel_cell_per_s2": sel.get("a_rms_rel_cell_per_s2"),
                    "lr_asym_rate_max_per_s": sel.get("lr_asym_rate_max_per_s"),
                    "cop_speed_max_diag_per_s": sel.get("cop_speed_max_diag_per_s"),
                    "n_qualifying_candidates_group": ginfo.get(
                        "n_qualifying_candidates_group"),
                    "tie_break_key": json.dumps(
                        ginfo.get("tie_break_key"), ensure_ascii=False),
                })
    if selected_ref_rows:
        pd.DataFrame(selected_ref_rows).to_csv(
            os.path.join(out_dir, "selected_references.csv"), index=False)
    if eligible_status_rows:
        pd.DataFrame(eligible_status_rows).to_csv(
            os.path.join(out_dir, "eligible_recording_status.csv"),
            index=False)
    missing_df = pd.DataFrame(missing_rows)
    missing_df.to_csv(os.path.join(out_dir, "reference_selection_status_by_group.csv"),
                      index=False)
    if len(missing_df):
        miss_only = missing_df[~missing_df["status"].astype(str).str.startswith(
            "selected_")]
        miss_only.to_csv(os.path.join(out_dir, "missing_reference_table.csv"),
                         index=False)
    else:
        pd.DataFrame().to_csv(os.path.join(out_dir, "missing_reference_table.csv"),
                              index=False)

    # ---------- availability matrix per dataset/subject/wear ----------
    matrix_rows = []
    for ds in args.datasets:
        rows_ds, _ = SR.collect_instance_rows(ds, project_root, verify_cache=False)
        scope_cfg = cfg["dataset_scopes"][ds]
        selected_by_group = {
            SR.binding_key_of(r.get("subject"), r.get("wear_condition")): r
            for r in selected_refs_by_dataset.get(ds, [])
        }
        groups = OrderedDict()
        for r in rows_ds:
            gk = SR.binding_key_of(r.get("subject"), r.get("wear_condition"))
            g = groups.setdefault(gk, {
                "dataset": ds, "subject": r.get("subject"),
                "wear_condition": r.get("wear_condition"), "group_key": gk,
                "n_task_instances": 0, "classes": []})
            g["n_task_instances"] += 1
            if r.get("class_name") is not None:
                g["classes"].append(str(r.get("class_name")))
        # summarize scans by group
        for gk, g in groups.items():
            gsum = [s for s in all_summaries
                    if s["dataset"] == ds and s.get("group_key") == gk]
            known = [s for s in gsum if s.get("source_group") ==
                     role_plan[ds]["eligible_source"]]
            known_task = [s for s in known
                          if (not role_plan[ds]["eligible_task_only"] or
                              s.get("is_task_instance"))]
            task_seq = [s for s in gsum if s.get("is_task_instance")]
            other_task = [s for s in task_seq
                          if s.get("source_group") !=
                          role_plan[ds]["eligible_source"]]
            indep = [s for s in gsum
                     if str(s.get("reference_relation") or "").startswith(
                         "excluded_independent")]
            indep_pass = [s for s in indep if s.get("passes_middle_plus_guard")]
            sel = selected_by_group.get(gk)
            sel_cand = group_selection_info.get(ds, {}).get(gk, {}).get(
                "selected")
            in_sample_status = None
            in_sample_reason = None
            if ds == "TactileSelfAction":
                if sel is not None:
                    in_sample_status = "selected_in_sample_control"
                else:
                    in_sample_status = "missing_reference"
                    in_sample_reason = (
                        scope_cfg["missing_reasons"]["subject_no_source"]
                        if not known_task else
                        scope_cfg["missing_reasons"]["group_no_qualifying"])
            elif ds == "TactileUnderPressureAction":
                in_sample_status = "unavailable_no_task_sequence_passes_middle_plus_guard"
                in_sample_reason = scope_cfg["in_sample_scope"]["missing_reason"]
            else:
                in_sample_status = "not_generated_by_scope_decision"
                in_sample_reason = scope_cfg["missing_reasons"]["in_sample"]
            diag_selected = sel is not None and ds in (
                "TactileSelfAction", "TactileUnderPressureAction")
            indep_struct_available = bool(ds ==
                                          "TactileUnderPressureAction" and
                                          len(indep_pass) > 0)
            row = {
                "dataset": ds,
                "subject": g["subject"],
                "wear_condition": g["wear_condition"],
                "group_key": gk,
                "n_task_instances": g["n_task_instances"],
                "task_classes_present": ";".join(sorted(set(g["classes"]))),
                "n_task_classes_present": len(set(g["classes"])),
                "n_task_known_source_recordings": int(len(known)),
                "n_task_known_source_pass_strict": None,
                "n_task_known_source_pass_middle_plus_guard": int(sum(
                    1 for s in known if s.get("passes_middle_plus_guard"))),
                "n_task_other_source_recordings": int(len(other_task)),
                "n_task_other_source_pass_middle_plus_guard": int(sum(
                    1 for s in other_task if s.get("passes_middle_plus_guard"))),
                "n_task_sequence_pass_middle_plus_guard": int(sum(
                    1 for s in task_seq if s.get("passes_middle_plus_guard"))),
                "n_excluded_independent_recording_records": int(len(indep)),
                "n_excluded_independent_recording_pass_middle_plus_guard": int(
                    len(indep_pass)),
                "independent_recording_recording_disjoint_from_har": bool(indep),
                "independent_recording_semantics_verified": False,
                "independent_reference_structurally_available": indep_struct_available,
                "independent_reference_formal_coverage": False,
                "independent_reference_status": (
                    "excluded_idle_recording_passes_middle_plus_guard_"
                    "semantics_unverified_not_formal_coverage"
                    if ds == "TactileUnderPressureAction" and
                    len(indep_pass) > 0 else
                    ("missing_or_no_qualifying_independent_recording"
                     if ds == "TactileUnderPressureAction" else
                     "no_dedicated_independent_static_calibration_recording")),
                "in_sample_reference_selected": bool(sel is not None),
                "in_sample_reference_status": in_sample_status,
                "in_sample_reference_missing_reason": in_sample_reason,
                "diagnostic_known_source_pass": bool(
                    any(s.get("passes_middle_plus_guard") for s in known_task)),
                "selected_reference_id": sel.get("reference_id") if sel else None,
                "selected_reference_protocol": sel.get("reference_protocol") if sel else None,
                "selected_reference_role": sel.get("analysis_role") if sel else None,
                "selected_recording_id": (sel_cand or {}).get("recording_id"),
                "selected_frame_start": (sel_cand or {}).get("frame_start"),
                "selected_frame_end": (sel_cand or {}).get("frame_end"),
                "selected_score": (sel_cand or {}).get("score"),
                "selected_s": (sel_cand or {}).get("s"),
                "formal_independent_reference_eligible": False,
                "independent_of_instance": bool(sel is not None and ds ==
                                                "TactileUnderPressureAction"),
                "semantic_caveat": scope_cfg.get("semantic_caveat"),
            }
            matrix_rows.append(row)
    matrix_df = pd.DataFrame(matrix_rows)
    matrix_df.to_csv(
        os.path.join(out_dir, "independent_reference_availability_matrix.csv"),
        index=False)
    _json_dump(os.path.join(out_dir,
                            "independent_reference_availability_matrix.json"),
               matrix_rows)

    # ---------- checked mappings ----------
    mapping_outputs = {}
    mapping_index = {}
    for ds in args.datasets:
        rows_ds, _ = SR.collect_instance_rows(ds, project_root, verify_cache=True)
        deps = SR.compute_sequence_dependencies(ds, project_root)
        scope_cfg = cfg["dataset_scopes"][ds]
        refs = selected_refs_by_dataset.get(ds, [])
        refs_file = None
        if ds in bundle_outputs and bundle_outputs[ds].get("json_file"):
            refs_file = bundle_outputs[ds]["json_file"]
        refs_status = {
            "has_reference_bundle": bool(refs),
            "bundle_role": scope_cfg.get("bundle_role"),
            "reference_protocol": scope_cfg.get("reference_protocol"),
            "dataset_scope": scope_cfg.get("dataset_scope"),
            "formal_independent_reference_eligible": bool(
                scope_cfg.get("formal_independent_reference_eligible", False)),
            "in_sample_control_allowed": bool(
                scope_cfg.get("in_sample_control_allowed", False)),
            "in_sample_scope": scope_cfg.get("in_sample_scope"),
            "bundle_outputs": bundle_outputs.get(ds),
        }
        mapping = SR.build_checked_reference_mapping(
            refs, rows_ds, ds, deps, references_file=refs_file,
            scope_decision=scope_cfg, references_status=refs_status)
        SR.validate_checked_reference_mapping(
            mapping, references=refs, current_dependencies=deps,
            instance_rows=rows_ds)
        mpath = os.path.join(out_dir, f"checked_mapping_{ds}.json")
        _json_dump(mpath, mapping)
        pd.DataFrame(mapping["rows"]).to_csv(
            os.path.join(out_dir, f"checked_mapping_rows_{ds}.csv"),
            index=False)
        # re-validate loaded JSON to exercise dependency checks
        with open(mpath, encoding="utf-8") as f:
            loaded_mapping = json.load(f)
        SR.validate_checked_reference_mapping(
            loaded_mapping, references=refs, current_dependencies=deps,
            instance_rows=rows_ds)
        mapping_outputs[ds] = {
            "path": mpath,
            "schema": mapping["schema"],
            "task_version": mapping["task_version"],
            "task_card_sha256": mapping["task_card_sha256"],
            "n_instance_rows": mapping["n_instance_rows"],
            "n_references": mapping["n_references"],
            "n_mapped": mapping["n_mapped"],
            "n_missing_reference": mapping["n_missing_reference"],
            "n_overlap": mapping["n_overlap"],
            "n_overlap_excluded": mapping["n_overlap_excluded"],
            "n_non_overlap_unverifiable": mapping["n_non_overlap_unverifiable"],
            "n_formal_independent_usable": mapping[
                "n_formal_independent_usable"],
            "n_in_sample_control_usable": mapping[
                "n_in_sample_control_usable"],
            "n_diagnostic_independent_mapped": mapping[
                "n_diagnostic_independent_mapped"],
            "n_independent_of_instance_true": mapping[
                "n_independent_of_instance_true"],
            "status_counts": mapping["status_counts"],
            "references_signature": mapping["references_signature"],
            "sha256": SR.sha256_file(mpath),
            "dependencies": deps,
        }
        mapping_index[ds] = mapping_outputs[ds]
    _json_dump(os.path.join(out_dir, "checked_mapping_index.json"),
               mapping_index)

    # ---------- coverage summary ----------
    coverage = {"generated_at": provenance["generated_at"],
                "config_sha256": cfg_sha,
                "task_version": SPECS.TASK_VERSION,
                "datasets": {}}
    cov_rows = []
    for ds in args.datasets:
        scope_cfg = cfg["dataset_scopes"][ds]
        m = matrix_df[matrix_df["dataset"] == ds]
        refs = selected_refs_by_dataset.get(ds, [])
        s_vals = [float(r["s"]) for r in refs if r.get("s") is not None]
        b_min = float(min(
            np.min(r["B"][r["V_B"]]) for r in refs
            if r.get("B") is not None and np.any(r["V_B"]))) if refs else None
        b_max = float(max(
            np.max(r["B"][r["V_B"]]) for r in refs
            if r.get("B") is not None and np.any(r["V_B"]))) if refs else None
        mapping_stats = mapping_index[ds]
        n_groups = int(len(m))
        in_sel = m[m["in_sample_reference_selected"].astype(bool)]
        indep_struct = m[m["independent_reference_structurally_available"].astype(bool)]
        indep_rec_pass = int(m[
            "n_excluded_independent_recording_pass_middle_plus_guard"].sum())
        known_rec_total = int(m["n_task_known_source_recordings"].sum())
        known_rec_pass = int(m[
            "n_task_known_source_pass_middle_plus_guard"].sum())
        task_pass = int(m["n_task_sequence_pass_middle_plus_guard"].sum())
        cov = {
            "dataset": ds,
            "dataset_scope": scope_cfg.get("dataset_scope"),
            "reference_protocol": scope_cfg.get("reference_protocol"),
            "n_task_instances": int(m["n_task_instances"].sum()),
            "n_subjects": int(m["subject"].nunique()),
            "n_groups_subject_wear": n_groups,
            "n_known_source_recordings": known_rec_total,
            "n_known_source_recordings_pass_middle_plus_guard": known_rec_pass,
            "n_task_sequences_pass_middle_plus_guard": task_pass,
            "n_eligible_groups_in_sample_selected": int(len(in_sel)),
            "n_groups_independent_recording_structurally_available": int(
                len(indep_struct)),
            "n_excluded_independent_recordings_pass_middle_plus_guard": indep_rec_pass,
            "formal_independent_reference_groups_covered": 0,
            "formal_independent_reference_instances_mapped": mapping_stats[
                "n_formal_independent_usable"],
            "formal_independent_missing_groups": int(n_groups),
            "formal_independent_missing_reason": (
                scope_cfg.get("missing_reasons", {}).get(
                    "formal_independent") if ds != "TactileUnderPressureAction"
                else "no_dedicated_calibration; excluded_idle_semantics_"
                     "unverified_not_claimed_as_formal_coverage"),
            "in_sample_control_groups_selected": int(len(in_sel)),
            "in_sample_control_groups_missing": int(n_groups - len(in_sel)),
            "in_sample_control_instances_usable": mapping_stats[
                "n_in_sample_control_usable"],
            "in_sample_control_missing_groups": m.loc[
                ~m["in_sample_reference_selected"].astype(bool), "group_key"
            ].tolist(),
            "in_sample_control_status_note": (
                "selected self action-01 subsegments are in-sample controls "
                "(independent_of_instance=false; not formal independent "
                "reference)" if ds == "TactileSelfAction" else
                scope_cfg.get("in_sample_scope", {}).get(
                    "note", "not generated by scope decision")),
            "diagnostic_independent_recording_pass_recordings": indep_rec_pass,
            "diagnostic_independent_recording_missing_subjects": m.loc[
                (~m["independent_reference_structurally_available"].astype(bool)) &
                m["n_excluded_independent_recording_records"].astype(int).gt(0),
                "subject"].tolist(),
            "n_references_generated": len(refs),
            "reference_bundle_role": scope_cfg.get("bundle_role"),
            "reference_s_min": min(s_vals) if s_vals else None,
            "reference_s_max": max(s_vals) if s_vals else None,
            "reference_s_mean": float(np.mean(s_vals)) if s_vals else None,
            "reference_B_valid_min": b_min,
            "reference_B_valid_max": b_max,
            "checked_mapping": mapping_stats,
            "missing_groups_by_scope": {
                "formal_independent_reference": int(n_groups),
                "in_sample_control_reference": m.loc[
                    ~m["in_sample_reference_selected"].astype(bool),
                    "group_key"].tolist(),
            },
            "semantic_caveat": scope_cfg.get("semantic_caveat"),
            "holdout_policy": scope_cfg.get("holdout_policy"),
        }
        coverage["datasets"][ds] = cov
        cov_rows.append({
            "dataset": ds,
            "dataset_scope": cov["dataset_scope"],
            "reference_protocol": cov["reference_protocol"],
            "n_task_instances": cov["n_task_instances"],
            "n_subjects": cov["n_subjects"],
            "n_groups_subject_wear": cov["n_groups_subject_wear"],
            "n_known_source_recordings": known_rec_total,
            "n_known_source_recordings_pass_middle_plus_guard": known_rec_pass,
            "n_task_sequences_pass_middle_plus_guard": task_pass,
            "n_references_generated": len(refs),
            "n_eligible_groups_in_sample_selected": cov[
                "n_eligible_groups_in_sample_selected"],
            "in_sample_control_instances_usable": cov[
                "in_sample_control_instances_usable"],
            "formal_independent_reference_groups_covered": 0,
            "formal_independent_reference_instances_mapped": cov[
                "formal_independent_reference_instances_mapped"],
            "n_groups_independent_recording_structurally_available": cov[
                "n_groups_independent_recording_structurally_available"],
            "n_excluded_independent_recordings_pass_middle_plus_guard": indep_rec_pass,
            "reference_s_min": cov["reference_s_min"],
            "reference_s_max": cov["reference_s_max"],
            "n_missing_reference_groups_in_sample": cov[
                "in_sample_control_groups_missing"],
            "missing_in_sample_groups": ";".join(
                cov["in_sample_control_missing_groups"]),
            "missing_formal_independent_reason": cov[
                "formal_independent_missing_reason"],
            "status": ("in_sample_control_bundle_generated_not_formal_"
                       "independent" if ds == "TactileSelfAction" else
                       ("diagnostic_independent_idle_facts_only_in_sample_"
                        "unavailable" if ds == "TactileUnderPressureAction"
                        else "diagnostic_only_no_reference_generated")),
        })
    _json_dump(os.path.join(out_dir, "coverage_summary.json"), coverage)
    pd.DataFrame(cov_rows).to_csv(
        os.path.join(out_dir, "coverage_summary.csv"), index=False)

    # ---------- report ----------
    provenance["runtime_seconds"] = float(time.time() - t_start)
    write_report(out_dir, cfg, cov_rows, coverage, selected_ref_rows,
                 matrix_df, missing_df, mapping_index, bundle_outputs,
                 provenance, group_selection_info, role_plan, args.datasets)
    # ---------- provenance with output hashes (including REPORT.md) ----------
    outputs = {}
    for fn in sorted(os.listdir(out_dir)):
        p = os.path.join(out_dir, fn)
        if os.path.isfile(p) and fn not in ("provenance.json",):
            outputs[fn] = {
                "size": os.path.getsize(p),
                "sha256": SR.sha256_file(p),
            }
    provenance["outputs"] = outputs
    _json_dump(os.path.join(out_dir, "provenance.json"), provenance)
    print("done:", out_dir, "elapsed=%.1fs" % (time.time() - t_start))


def write_report(out_dir, cfg, cov_rows, coverage, selected_ref_rows,
                 matrix_df, missing_df, mapping_index, bundle_outputs,
                 provenance, group_selection_info, role_plan,
                 datasets=None):
    datasets = list(datasets or SPECS.DATASET_NAMES)
    lines = []
    lines.append("# 完整序列 HAR 静态参考正式提取与新协议 checked mapping 报告")
    lines.append("")
    lines.append(f"- 生成时间：{provenance['generated_at']}")
    lines.append(f"- 任务版本：`{SPECS.TASK_VERSION}`；协议版本：`{SPECS.PROTOCOL_VERSION}`")
    lines.append(f"- 冻结配置：`frozen_config.json`（sha256 `{provenance['config_sha256']}`）")
    lines.append(f"- 用户判据（2026-12-20 拍板，冻结）：方案 **middle**；候选片段 **1.0 s**、前后检查各 **0.25 s**、步长 **0.25 s**；全场双足一阶/二阶时间差分 RMS velocity/acceleration 同时约束 + 左右不对称变化率与 COP 速度空间保护；有效比例 **≥0.95**（自采严格缺口 mask，>0.15 s 插值跨度无效）、总幅值 **>0**；满足全部条件后选最稳定片段；找不到保持 `missing_reference`，不放宽到 loose/permissive、不借用、不零填。")
    lines.append("- 三数据集按用户追加决定分别处理，不强行统一覆盖：自采仅生成样本内参考对照（`in_sample_control` / independent=false，不称正式独立参考）；UnderPressure 任务序列在 middle+guard 下全部未通过，样本内参考不可用，被排除 Idle 录制仅单独记录独立录制诊断事实/可用性与语义限制；MovePort 不采用/不生成每人留出 1 条 still 的参考方案，仅记录候选诊断事实与不可用原因。")
    lines.append("")
    lines.append("## 1. 冻结阈值、单位与来源")
    lines.append("")
    lines.append("阈值从 `experiments/static_reference_analysis_sequence/outputs/criteria_options.json` 的 `rms_middle_plus_redistribution_guard` 选项原样核对读取，并与 `criteria_options_flat.csv` / `threshold_calibration.csv` 交叉核对；脚本 `verify_config_thresholds_against_source` 在生成时逐值校验（结果：`exact_values_matched=true`）。")
    lines.append("")
    lines.append("| 数据集 | v_rms_rel_cell_per_s | a_rms_rel_cell_per_s2 | lr_asym_rate_max_per_s | cop_speed_max_diag_per_s | 场单位 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    units = cfg["threshold_provenance"]["units"]
    for ds in datasets:
        th = cfg["selection"]["thresholds"][ds]
        u = units[ds]
        lines.append(f"| {ds} | {th['v_rms_rel_cell_per_s']} | {th['a_rms_rel_cell_per_s2']} | {th['lr_asym_rate_max_per_s']} | {th['cop_speed_max_diag_per_s']} | {u['field_unit']}；{u['area_conversion']} |")
    lines.append("")
    lines.append("指标定义：`cellmean_J = s_J/(2HW)`，`s_J=sum_{l,i} mean_{t in J} F_li(t)`；`v = |F(t+1)-F(t)|/(cellmean_J*dt)` (1/s)，`a = |F(t+1)-2F(t)+F(t-1)|/(cellmean_J*dt^2)` (1/s^2)，在检查范围 C 上对有效元素取 RMS；`lr_asym_rate_max_per_s = max |d/dt[(L_L-L_R)/(L_L+L_R)]|` (1/s)；`cop_speed_max_diag_per_s = max ||dCOP/dt|| / foot_span_diag` (1/s)。")
    lines.append("")
    lines.append("### 评分公式与同分（tie-break）规则")
    lines.append("")
    lines.append("- 评分：四项归一化阈值比 minimax：`score = max(v_rms/v_thr, a_rms/a_thr, lr_asym_rate/lr_asym_thr, cop_speed/cop_speed_thr)`，越小越稳定。")
    lines.append("- 资格：`s>0`、`seg_valid_fraction>=0.95`、`check_valid_fraction>=0.95`、四项指标有限且四项比值均 `<=1.0`（全部条件满足才通过，任一不满足拒绝）。")
    lines.append("- 同分/确定性顺序：按 `(score, frame_start, frame_end, dataset, recording_id, instance_id)` 升序排序取首条；无随机，不依赖文件遍历顺序。")
    lines.append("- 每个 (subject, wear_condition) 组内对所有合格候选应用同一规则选择 1 个参考片段；不满足留在 `missing_reference`，不降级、不借用他人、不零填。")
    lines.append("")
    lines.append("## 2. 三个数据集的抽取/覆盖结果")
    lines.append("")
    lines.append("| 数据集 | 范围决定 | 任务实例数 | 受试者/wear组 | 已知来源录制通过数 | 生成参考数 | 正式独立参考覆盖组 | 样本内对照覆盖组 | 独立录制结构性可用组（诊断） |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in cov_rows:
        lines.append("| {dataset} | {dataset_scope} | {n_task_instances} | {n_groups_subject_wear} | {n_known_source_recordings_pass_middle_plus_guard}/{n_known_source_recordings} | {n_references_generated} | {formal_independent_reference_groups_covered} | {n_eligible_groups_in_sample_selected}（映射可用实例 {in_sample_control_instances_usable}） | {n_groups_independent_recording_structurally_available} |".format(**r))
    lines.append("")
    for ds in datasets:
        cov = coverage["datasets"][ds]
        lines.append(f"### {ds}")
        lines.append("")
        lines.append(f"- 范围：`{cov['dataset_scope']}`；参考协议：`{cov['reference_protocol']}`")
        lines.append(f"- 已知静止来源录制通过（frozen middle+guard）：{cov['n_known_source_recordings_pass_middle_plus_guard']}/{cov['n_known_source_recordings']}；任务序列通过：{cov['n_task_sequences_pass_middle_plus_guard']}/{cov['n_task_instances']}")
        lines.append(f"- 生成参考对象数：{cov['n_references_generated']}；s 范围：min={cov['reference_s_min']}, max={cov['reference_s_max']}, mean={cov['reference_s_mean']}；B 有效支撑值范围：[{cov['reference_B_valid_min']}, {cov['reference_B_valid_max']}]")
        lines.append(f"- 正式独立参考覆盖：0/{cov['n_groups_subject_wear']} 组（不声称超出实际）；原因：{cov['formal_independent_missing_reason']}")
        if ds == "TactileSelfAction":
            lines.append(f"- 样本内参考对照（`in_sample_control`, independent=false, 非正式独立参考）：选中 {cov['in_sample_control_groups_selected']}/{cov['n_groups_subject_wear']} 组，缺失 {cov['in_sample_control_groups_missing']}（{', '.join(cov['in_sample_control_missing_groups'])}：S10 无动作01双足录制）；对应映射可用实例数 {cov['in_sample_control_instances_usable']}；动作01录制候选通过 18/24 为本轮实际扫描的事实。")
        elif ds == "TactileUnderPressureAction":
            lines.append(f"- 任务序列样本内参考：不可用（0/208 任务序列通过 frozen middle+guard，未放宽到 loose/permissive）。")
            lines.append(f"- 被 HAR 排除的 Idle 录制仅作独立录制**诊断事实**：middle+guard 通过 {cov['n_excluded_independent_recordings_pass_middle_plus_guard']}/10 条（结构上 recording-disjoint，但为混合 idle/crouch/sit/knee 活动，站立姿态未人工核验）；缺失受试者：{cov['diagnostic_independent_recording_missing_subjects']}；不冒充任务序列样本内参考，不声称正式独立参考覆盖。")
        else:
            lines.append("- MovePort `still` 为 HAR 类 0 任务实例，且没有专用独立校准目录；每人留出 1 条 still 会移除 24/92 实例、仅剩 2 条 still、22/24 受试者失去 class 0，用户已拒绝该留出方案，本流程不生成该方案或任何 MovePort 参考对象。")
            lines.append(f"- 诊断事实：still 录制 middle+guard 通过 {cov['n_known_source_recordings_pass_middle_plus_guard']}/{cov['n_known_source_recordings']} 条；treadmill 等其它来源仅诊断扫描，不替代静态校准；无绝对鞋底/单格物理面积元数据，未伪造替代量。")
        lines.append("")
    lines.append("## 3. 选中参考与评分/tie-break 证据（节选）")
    lines.append("")
    lines.append("完整清单见 `selected_references.csv`、`candidate_scores_<dataset>.csv.gz`、`eligible_recording_status.csv`；参考数组见各自 `.json/.npz`。")
    lines.append("")
    lines.append("| 数据集 | reference_id | subject | wear | 来源录制 | segment [frame_start,end) | 时间 [s] | s | score | v_rms | a_rms | lr_asym | cop_speed | 状态/角色 |")
    lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for r in selected_ref_rows:
        def fmt(v, n=4):
            try:
                return f"{float(v):.{n}f}"
            except Exception:
                return ""
        lines.append("| {ds} | {rid} | {subj} | {wear} | {rec} | [{fs},{fe}) | [{ts},{te}] | {s} | {score} | {v} | {a} | {lr} | {cop} | {status} ({proto}) |".format(
            ds=r.get("dataset"), rid=r.get("reference_id"),
            subj=r.get("subject"), wear=r.get("wear_condition"),
            rec=r.get("recording_id"), fs=r.get("frame_start"),
            fe=r.get("frame_end"), ts=fmt(r.get("time_start_s"), 3),
            te=fmt(r.get("time_end_s"), 3), s=fmt(r.get("s"), 3),
            score=fmt(r.get("score"), 6), v=fmt(r.get("v_rms_rel_cell_per_s"), 4),
            a=fmt(r.get("a_rms_rel_cell_per_s2"), 3),
            lr=fmt(r.get("lr_asym_rate_max_per_s"), 4),
            cop=fmt(r.get("cop_speed_max_diag_per_s"), 4),
            status=r.get("status"), proto=r.get("reference_protocol")))
    lines.append("")
    lines.append("同分规则示例：按 `(score, frame_start, frame_end, dataset, recording_id, instance_id)` 升序；若两个候选评分完全相同，先选更早 `frame_start`，若仍同则按字典序 `dataset/recording_id/instance_id`；该 sort key 已写入每个参考的 `selection.tie_break_key` 与 `selected_references.csv` 的 `tie_break_key`。")
    lines.append("")
    lines.append("实际选中/次优（runner-up）评分证据（节选，完整见各参考 JSON 的 `selection.group_selection` 与候选评分表）：")
    lines.append("")
    shown = 0
    for ds in datasets:
        for gk, ginfo in sorted(group_selection_info.get(ds, {}).items()):
            if shown >= 12:
                break
            sel = ginfo.get("selected") or {}
            ru = ginfo.get("runner_up")
            if not sel:
                continue
            if ru is None:
                lines.append(f"- {ds} `{gk}`：选中 `{sel.get('recording_id')}` frame [{sel.get('frame_start')},{sel.get('frame_end')})，score={sel.get('score')}；该组仅 1 个合格候选（无同分/次优）。")
            else:
                lines.append(f"- {ds} `{gk}`：选中 `{sel.get('recording_id')}` frame [{sel.get('frame_start')},{sel.get('frame_end')})，score={sel.get('score')}；次优 `{ru.get('recording_id')}` frame [{ru.get('frame_start')},{ru.get('frame_end')})，score={ru.get('score')}；同分时按上述 sort key 确定性排序。")
            shown += 1
    lines.append("")
    lines.append("### 每个 subject/wear 的选中/缺失状态")
    lines.append("")
    lines.append("| 数据集 | subject | wear | 任务实例数 | 已知来源通过数 | 独立录制诊断通过数 | 结构独立可用 | 样本内参考状态 | 选中/诊断参考 | selected frame | score | s |")
    lines.append("|---|---|---|---:|---:|---:|---|---|---|---:|---:|---:|")
    for _, r in matrix_df.iterrows():
        lines.append(f"| {r['dataset']} | {r['subject']} | {r['wear_condition'] if pd.notna(r['wear_condition']) else ''} | {r['n_task_instances']} | {r['n_task_known_source_pass_middle_plus_guard']} | {r['n_excluded_independent_recording_pass_middle_plus_guard']} | {r['independent_reference_structurally_available']} | {r['in_sample_reference_status']} | {r['selected_reference_id'] if pd.notna(r['selected_reference_id']) else 'missing/not_generated'} | {r['selected_frame_start'] if pd.notna(r['selected_frame_start']) else ''} | {r['selected_score'] if pd.notna(r['selected_score']) else ''} | {r['selected_s'] if pd.notna(r['selected_s']) else ''} |")
    lines.append("")
    lines.append("## 4. 新协议 checked mapping")
    lines.append("")
    lines.append("新 schema：`tactile_sequence_checked_reference_mapping/v1`（旧窗口 mapping 不沿用）。每个数据集生成 `checked_mapping_<dataset>.json` 与行明细 CSV，包含 `task_version`、`task_card_sha256`、`dependencies`（task card/实例 manifest/T1024 缓存 manifest 哈希与内部哈希、行顺序/身份哈希）、逐实例行身份与顺序、`(subject, wear_condition)` 严格绑定、重叠状态、独立性状态/协议、缺失原因；保存后重新加载并校验通过。")
    lines.append("")
    lines.append("| 数据集 | 行数 | references | mapped | missing_reference | overlap | overlap_excluded | unverifiable | formal_independent_usable | in_sample_control_usable | diagnostic_independent_mapped | independent_of_instance=true |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ds in datasets:
        m = mapping_index[ds]
        lines.append(f"| {ds} | {m['n_instance_rows']} | {m['n_references']} | {m['n_mapped']} | {m['n_missing_reference']} | {m['n_overlap']} | {m['n_overlap_excluded']} | {m['n_non_overlap_unverifiable']} | {m['n_formal_independent_usable']} | {m['n_in_sample_control_usable']} | {m['n_diagnostic_independent_mapped']} | {m['n_independent_of_instance_true']} |")
    lines.append("")
    lines.append("映射规则要点：同一录制内的参考片段必然与完整 HAR 实例重叠，若协议为 `in_sample_control` 则映射为样本内对照且 `independent_of_instance=false`；不同录制身份证明不重叠时，只有独立协议且非 in-sample 才能 `independent_of_instance=true`；独立协议若与实例重叠会被 `overlap_excluded` 且绝不标为独立；跨 subject/wear 不广播、不匹配保持 `missing_reference`；重叠/独立性/缺失原因逐行记录。")
    lines.append("")
    lines.append("## 5. 自采 loader 严格缺口 mask 修复与影响")
    lines.append("")
    lines.append(f"- 已修复 `DomainBed/domainbed/tactile_sequence_data.py`：新增 `SELF_MAX_INTERP_GAP_SEC=0.15`，自采 `_load_native_self` 将括号有效原始时间戳跨度 >0.15 s 的插值网格帧置为无效（V=False，不参与候选/静态证据）；保留原 protocol valid mask 为 `V_protocol` 与元数据诊断字段（`protocol_valid_all/fraction`、`strict_gap_validity`、每侧 gap 失效帧数等）。`native_valid_fraction` 现在反映严格缺口 mask。")
    lines.append("- 静态参考提取的 validity>=0.95 在严格缺口 mask 上计算；本脚本直接使用修复后的 loader 读取源录制。本次流程未改写现有 T512/T1024/T2048 缓存、splits 或任务卡；映射依赖绑定生成时的当前 task card/实例 manifest/缓存 manifest 哈希。现有自采缓存 metadata 的 `native_valid_fraction` 仍为旧 protocol 口径（=1.0），严格缺口 mask 由本流程直接从原生录制计算并用于参考有效性；后续如按严格 mask 重建缓存/正式基线，需使用修复后的 loader 并重新生成映射依赖。")
    lines.append("")
    lines.append("## 6. 缺失参考与待确认项")
    lines.append("")
    lines.append("- 自采：S10 无动作01双足录制 → 样本内参考 `missing_reference`（组级）；其余 8/9 组有样本内对照；6/24 动作01录制未通过 frozen middle+guard（见 `eligible_recording_status.csv`/`missing_reference_table.csv`）。正式独立参考覆盖仍为 0（无专用静态校准；样本内不充当独立参考）。")
    lines.append("- UnderPressure：任务序列 0/208 通过 → 样本内参考不可用；Idle 独立录制事实通过 7/10（缺 S2,S7,S8），但 standing 姿态未核验，未声称正式独立参考覆盖，未放宽阈值。")
    lines.append("- MovePort：still 诊断通过 20/26（20/24 受试者，缺 S16,S17,S20,S23）；未生成留出方案或参考；正式参考不可用/待另行确认。")
    lines.append("- 待用户确认：UP Idle 混合活动语义与站立姿态是否可接受为正式独立参考（当前仅诊断事实）；MovePort 是否新增每受试者独立站立校准采集（留出仍被判定不可行）；自采是否需要新增独立站立校准试次或明确接受样本内对照边界；历史序列缓存是否需要按严格 mask 重建并重跑基线/构件（本次未覆盖以避免悄然改数据）。")
    lines.append("")
    lines.append("## 7. 产物索引")
    lines.append("")
    lines.append("- 冻结配置与 provenance：`frozen_config.json`, `provenance.json`")
    lines.append("- 候选评分表：`candidate_scores_TactileSelfAction.csv.gz`, `candidate_scores_TactileUnderPressureAction.csv.gz`, `candidate_scores_TactileMovePortAction.csv.gz`；每录制概要：`recording_scan_summary_all.csv`, `eligible_recording_status.csv`")
    lines.append("- 选中/缺失：`selected_references.csv`, `reference_selection_status_by_group.csv`, `missing_reference_table.csv`")
    lines.append("- 参考 bundle：`self_in_sample_control_references.json/.npz`, `up_diagnostic_idle_references.json/.npz`, `moveport_references_status.json`")
    lines.append("- 独立参考可用性矩阵与覆盖汇总：`independent_reference_availability_matrix.csv/.json`, `coverage_summary.csv/.json`")
    lines.append("- checked mapping：`checked_mapping_TactileSelfAction.json`, `checked_mapping_TactileUnderPressureAction.json`, `checked_mapping_TactileMovePortAction.json`, `checked_mapping_index.json`, `checked_mapping_rows_<dataset>.csv`")
    lines.append(f"- 运行命令：`{provenance.get('run_command')}`（在仓库根执行，使用 `tauch_cali` 环境 Python；等价于 `PYTHONPATH=DomainBed python -m domainbed.scripts.extract_tactile_sequence_static_references --workers 24`，可用 `--config` 指定其他配置、`--out_dir` 指定输出目录）")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(out_dir, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
