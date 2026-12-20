#!/usr/bin/env python3
"""Diagnose / extract quasi-static reference objects from source recordings.

Diagnostic mode (default) reports candidate stability statistics on the whole
dual-foot field and never invents thresholds.  Extraction mode requires all
selection parameters and per-statistic thresholds explicitly.  Outputs a JSON
report and, for valid selections, a reference bundle (.json/.npz) that can be
attached to a component cache schema-safely.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from domainbed import tactile_static_reference as SR


_PROJECT_ROOT_DEFAULT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

def _parse_thresholds(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"--threshold expects name=value, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = float(v)
    return out


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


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


def build_params(args):
    if args.selection_json:
        with open(args.selection_json, encoding="utf-8") as f:
            raw = json.load(f)
        params = raw.get("selection", raw)
    else:
        any_given = any([
            args.candidate_duration_sec is not None,
            args.pre_check_sec is not None,
            args.post_check_sec is not None,
            args.step_sec is not None,
            args.selection_rule is not None,
            args.min_valid_fraction is not None,
            args.require_all_cells_valid is not None,
            args.stability_stats,
            args.threshold,
        ])
        if not any_given:
            return None
        params = {
            "candidate_duration_sec": args.candidate_duration_sec,
            "pre_check_sec": args.pre_check_sec,
            "post_check_sec": args.post_check_sec,
            "step_sec": args.step_sec,
            "selection_rule": args.selection_rule,
            "min_valid_fraction": args.min_valid_fraction,
            "require_positive_s": True,
            "require_all_cells_valid": args.require_all_cells_valid,
            "stability_stats": list(args.stability_stats or []),
            "thresholds": _parse_thresholds(args.threshold),
        }
    if params is not None:
        params.setdefault("require_positive_s", True)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+",
                    default=["TactileSelfAction", "TactileUnderPressureAction",
                             "TactileMovePortAction"])
    ap.add_argument("--mode", choices=["diagnostic", "extract"],
                    default="diagnostic")
    ap.add_argument("--project_root",
                    default=_PROJECT_ROOT_DEFAULT)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out_dir",
                    default=os.path.join(_PROJECT_ROOT_DEFAULT,
                                         "experiments", "static_reference_diagnostics"))
    ap.add_argument("--max_recordings", type=int, default=1)
    ap.add_argument("--max_subjects", type=int, default=None)
    ap.add_argument("--max_trials_per_subject", type=int, default=None)
    ap.add_argument("--subject_filter", nargs="*", default=None)
    ap.add_argument("--self_actions", nargs="*", default=None)
    ap.add_argument("--underpressure_sequences", nargs="*", default=None)
    ap.add_argument("--attach_cache_dir", default=None,
                    help="Optional component cache dir to attach valid "
                         "references to (only in extract mode)")
    ap.add_argument("--sensor_cache_dir", default=None,
                    help="Optional component cache dir supplying sensor "
                         "layout metadata for c_B/K_B geometry in extracted "
                         "reference records")
    ap.add_argument("--protocol_note", default=None)
    # explicit selection parameters (no hidden numeric defaults)
    ap.add_argument("--selection_json", default=None)
    ap.add_argument("--candidate_duration_sec", type=float, default=None)
    ap.add_argument("--pre_check_sec", type=float, default=None)
    ap.add_argument("--post_check_sec", type=float, default=None)
    ap.add_argument("--step_sec", type=float, default=None)
    ap.add_argument("--selection_rule", choices=["first_qualifying",
                                                 "most_stable"],
                    default=None)
    ap.add_argument("--min_valid_fraction", type=float, default=None)
    ap.add_argument("--require_all_cells_valid", type=lambda x: str(
        x).lower() in ("1", "true", "yes"), default=None)
    ap.add_argument("--stability_stats", nargs="*", default=None)
    ap.add_argument("--threshold", action="append", default=None,
                    help="name=value stability threshold (repeatable)")
    args = ap.parse_args()

    cfg = SR.load_reference_config(args.config) if args.config else \
        SR.load_reference_config()
    params = build_params(args)
    require_thr = args.mode == "extract"
    if require_thr and params is None:
        raise SystemExit(
            "extract mode requires explicit selection parameters and "
            "whole-field d1+d2 thresholds (--selection_json or explicit "
            "arguments); diagnostic_only_no_thresholds cannot produce a "
            "formal reference bundle")
    if params is not None:
        SR.validate_selection_params(params, require_thresholds=require_thr)
    os.makedirs(args.out_dir, exist_ok=True)
    for dataset in args.datasets:
        loader_kw = {}
        if dataset == "TactileSelfAction" and args.self_actions is not None:
            loader_kw["candidate_actions"] = args.self_actions
        if dataset == "TactileUnderPressureAction" and \
                args.underpressure_sequences is not None:
            loader_kw["candidate_sequences"] = args.underpressure_sequences
        if args.subject_filter is not None:
            loader_kw["subject_filter"] = args.subject_filter
        if args.sensor_cache_dir:
            from domainbed import tactile_components as TC
            loader_kw["sensor"] = TC.ComponentCache(
                args.sensor_cache_dir).sensor
        if args.max_trials_per_subject is not None and \
                dataset == "TactileMovePortAction":
            loader_kw["max_trials_per_subject"] = args.max_trials_per_subject
        report = SR.diagnose_reference_sources(
            dataset, project_root=args.project_root, config=cfg,
            params=params, require_thresholds=require_thr,
            max_recordings=args.max_recordings,
            max_subjects=args.max_subjects, **loader_kw)
        _save_json(os.path.join(args.out_dir,
                                f"{dataset}_reference_report.json"), report)
        n_valid = sum(1 for r in report["records"] if r.get("valid"))
        n_missing = len(report["records"]) - n_valid
        if dataset == "TactileSelfAction":
            status = SR.SETTING_DIRECT_LOSO
        else:
            status = SR.SETTING_DIRECT_LOSO
        print(f"{dataset}: mode={report['mode']} checked="
              f"{report['n_recordings_checked']} valid={n_valid} "
              f"missing/other={n_missing} -> "
              f"{os.path.join(args.out_dir, dataset + '_reference_report.json')}")
        if args.mode == "extract":
            valid_refs = []
            for i, r in enumerate(report["records"]):
                if r.get("valid"):
                    rr = dict(r)
                    rr["reference_id"] = rr.get("recording_id") or f"ref{i}"
                    rr["protocol_setting"] = status
                    valid_refs.append(rr)
            bundle_prefix = os.path.join(args.out_dir,
                                         f"{dataset}_references")
            jp, npzp = SR.save_reference_bundle(bundle_prefix, valid_refs,
                                                schema_extra={
                                                    "mode": "explicit_extract",
                                                    "n_references": len(valid_refs),
                                                })
            print(f"  saved {len(valid_refs)} reference objects -> {jp}")
            if args.attach_cache_dir:
                att = SR.attach_references_to_component_cache(
                    args.attach_cache_dir, valid_refs,
                    reference_files={"json": jp, "npz": npzp},
                    protocol_note=args.protocol_note)
                print(f"  attached references to {args.attach_cache_dir}: "
                      f"mapped={att['mapping']['n_mapped'] if att['mapping'] else 0} "
                      f"overlap_excluded="
                      f"{att['mapping']['n_overlap_excluded'] if att['mapping'] else 0}")


if __name__ == "__main__":
    main()
