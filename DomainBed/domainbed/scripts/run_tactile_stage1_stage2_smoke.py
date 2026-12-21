#!/usr/bin/env python3
"""Minimal smoke for new stage-1 axis objects and stage-2 decoupling pairings.

Runs on a small fold-0 source-domain-train subset of the available real data
(default one instance per dataset) plus a fast synthetic protocol/readout
smoke.  It checks all stage-1 representative objects, all stage-2 pairings
native build/recovery metadata, registry validation, native identity checks,
and task/identity protocol construction.  No full training is started and no
scientific result is claimed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import traceback
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_stage1_axis_objects as S1
from domainbed import tactile_stage2_decoupling as S2
from domainbed import tactile_stage2_evaluation as EV


def _safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_"
                   for ch in str(s))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return {"shape": list(o.shape), "dtype": str(o.dtype)}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _select_instances(ds, recs, split_dir, fold, max_n):
    split_file = os.path.join(split_dir, f"{ds}_split.json")
    train_ids = None
    split_info = None
    if os.path.exists(split_file):
        with open(split_file, encoding="utf-8") as f:
            spec = json.load(f)
        f0 = next((x for x in spec.get("folds", [])
                   if int(x.get("fold", -1)) == int(fold)), None)
        if f0 is not None:
            train_ids = [str(x) for x in f0.get("train_instance_ids", [])]
            split_info = {
                "split_file": split_file,
                "split_hash": spec.get("split_hash"),
                "fold": int(fold),
                "held_out_identity": f0.get("held_out_identity"),
                "split_instances": spec.get("instances", []),
                "split_spec": spec,
            }
    by_id = {r["instance_id"]: r for r in recs}
    picked = []
    selection_source = "split_fold0_train_diverse_by_class"
    if train_ids:
        seen_class = set()
        for iid in train_ids:
            r = by_id.get(iid)
            if r is None:
                continue
            c = r.get("class_name")
            if c not in seen_class:
                picked.append(r)
                seen_class.add(c)
                if len(picked) >= max_n:
                    break
        if len(picked) < max_n:
            chosen = {r["instance_id"] for r in picked}
            for iid in train_ids:
                r = by_id.get(iid)
                if r is not None and r["instance_id"] not in chosen:
                    picked.append(r)
                    chosen.add(r["instance_id"])
                    if len(picked) >= max_n:
                        break
    if not picked:
        selection_source = "first_sorted_records_no_split_found"
        picked = sorted(recs, key=lambda r: (
            int(r.get("class_index", 999)), str(r.get("subject")),
            str(r.get("instance_id"))))[:max_n]
    return picked, split_info, selection_source


def _stage1_row(ds, iid, entry, obj_res):
    meta = dict(obj_res.meta or {})
    extra = {}
    if obj_res.object_id == "event.contact_intervals":
        extra = {
            "n_intervals": meta.get("n_intervals"),
            "n_truncated_intervals": meta.get("n_truncated_intervals"),
            "per_foot": json.dumps(meta.get("per_foot"),
                                   ensure_ascii=False, default=str),
        }
    if obj_res.object_id == "event.foot_contact_state":
        extra = {"per_foot": json.dumps(meta.get("per_foot"),
                                        ensure_ascii=False, default=str)}
    if obj_res.object_id in ("spatial.grad_grid_row",
                             "spatial.grad_grid_col"):
        extra = {
            "layout_exception": meta.get("layout_exception"),
            "exception_reason": meta.get("exception_reason"),
            "computed": meta.get("computed", True),
        }
    return {
        "dataset": ds,
        "instance_id": iid,
        "object_id": obj_res.object_id,
        "representative": entry.get("representative"),
        "status": obj_res.status,
        "reason": obj_res.reason,
        "unit": obj_res.unit,
        "shape": "" if obj_res.shape is None else "x".join(
            str(x) for x in obj_res.shape),
        "n_valid": obj_res.n_valid(),
        "n_total": obj_res.n_total(),
        "coverage": obj_res.coverage(),
        "layout_exception_registry": json.dumps(
            entry.get("layout_exception") or {}, ensure_ascii=False,
            default=str),
        **extra,
    }


def _pairing_row(ds, iid, pr):
    st = pr.states or {}
    sup = pr.support or {}
    rec = pr.recovery or {}
    std = pr.standardization or {}
    return {
        "dataset": ds,
        "instance_id": iid,
        "pairing_id": pr.pairing_id,
        "name": pr.name,
        "status": pr.status,
        "executed": bool(pr.executed),
        "reason": pr.reason,
        "mother_id": getattr(pr.mother, "object_id", None),
        "factor_ids": ",".join(getattr(f, "object_id", str(f))
                               for f in pr.factors),
        "factor_subterm_keys": ",".join(sorted(
            (pr.factor_subterms or {}).keys())),
        "remainder_id": pr.remainder.object_id,
        "remainder_unit": pr.remainder_unit,
        "remainder_dimensions": pr.remainder_dimensions,
        "recovery_status": rec.get("status"),
        "recovery_passed": rec.get("passed"),
        "recovery_n_checked": rec.get("n_checked"),
        "recovery_max_abs_error": rec.get("max_abs_error"),
        "recovery_max_rel_error": rec.get("max_rel_error"),
        "recovery_tol_rtol": (rec.get("tolerance") or {}).get("rtol"),
        "recovery_tol_atol": (rec.get("tolerance") or {}).get("atol"),
        "n_mother_valid_elements": st.get("n_mother_valid_elements"),
        "n_valid_remainder_elements": st.get("n_valid_remainder_elements"),
        "n_zero_denominator_elements": st.get(
            "n_zero_denominator_elements"),
        "n_missing_factor_elements": st.get("n_missing_factor_elements"),
        "n_constant_group_cells": st.get("n_constant_group_cells"),
        "n_epsilon_floor_applied_cells": st.get(
            "n_epsilon_floor_applied_cells"),
        "epsilon": std.get("epsilon"),
        "raw_std_shape": (list(pr.raw_std.shape)
                          if pr.raw_std is not None else None),
        "actual_divisor_shape": (list(pr.actual_divisor.shape)
                                 if pr.actual_divisor is not None else None),
        "coverage_fraction_of_mother_valid": sup.get(
            "coverage_fraction_of_mother_valid"),
        "cop_support_only": sup.get("cop_support_only"),
        "interpolation_used": sup.get("interpolation_used"),
        "common_uniform_time_support": sup.get(
            "common_uniform_time_support"),
        "pairing_skipped": sup.get("pairing_skipped"),
        "S3_support_restricted": sup.get(
            "S3_support_restricted_to_common_complete_frames"),
    }


def _protocol_summary(ds, recs, split_info, fold):
    if split_info and split_info.get("split_spec") is not None:
        task = EV.build_task_protocol_from_split_spec(
            split_info["split_spec"], fold=fold)
        task_source = "existing_split_spec_fold0"
    else:
        task = EV.build_task_loso_protocol(recs, fold=fold, seed=0,
                                           val_fraction=0.2)
        task_source = "built_loso_from_records"
    held = task.get("held_out_subject")
    ident = EV.build_identity_protocol(
        recs, held_out_subject=held, per_action=True, seed=0)
    val = EV.validate_protocol_isolation(task, ident)
    def _split_summary(p):
        out = {}
        for side in ("train", "val", "test"):
            s = p["splits"][side]
            out[side] = {
                "n_instances": s["n_instances"],
                "n_unique_subjects": s["n_unique_subjects"],
                "n_unique_recordings": s["n_unique_recordings"],
                "subjects": sorted(set(s["subjects"])),
                "class_counts": dict(Counter(
                    str(x) for x in s.get("labels", []))),
            }
        return out
    insufficient = ident["support"].get("insufficient_rows", [])
    return {
        "dataset": ds,
        "task_protocol_source": task_source,
        "task_protocol": {
            "protocol": task["protocol"],
            "status": task["status"],
            "insufficient_reasons": task.get("insufficient_reasons"),
            "held_out_subject": task.get("held_out_subject"),
            "split_unit": task["split_unit"],
            "splits": _split_summary(task),
            "isolation": task.get("protocol_isolation"),
        },
        "identity_protocol": {
            "protocol": ident["protocol"],
            "status": ident["status"],
            "insufficient_reasons": ident.get("insufficient_reasons"),
            "held_out_subject": ident.get("held_out_subject"),
            "outer_source_subjects": ident.get("outer_source_subjects"),
            "evaluated_identities": ident.get("evaluated_identities"),
            "per_action": ident.get("per_action"),
            "min_recordings_per_split": ident.get(
                "min_recordings_per_split"),
            "splits": _split_summary(ident),
            "support_summary": {
                "n_strata_total": ident["support"]["n_strata_total"],
                "n_strata_sufficient": ident["support"][
                    "n_strata_sufficient"],
                "n_strata_insufficient": ident["support"][
                    "n_strata_insufficient"],
                "insufficient_rows": insufficient[:50],
                "n_insufficient_rows_total": len(insufficient),
                "no_same_recording_train_test_split": ident["support"][
                    "no_same_recording_train_test_split"],
            },
        },
        "isolation_validation": val,
    }


def _synthetic_evaluation_smoke(out_dir):
    recs = []
    for subj in ("S1", "S2", "S3"):
        for ai, act in enumerate(("walk", "run")):
            for rep in range(4):
                recs.append({
                    "instance_id": f"{subj}_{act}_{rep}",
                    "subject": subj,
                    "class_name": act,
                    "label": ai,
                    "recording_id": f"{subj}_{act}_rec{rep}",
                    "split_group": f"{subj}_{act}_rec{rep}",
                })
    task = EV.build_task_loso_protocol(
        recs, held_out_subject="S3", val_fraction=0.25, seed=0)
    ident = EV.build_identity_protocol(
        recs, held_out_subject="S3", per_action=True, val_fraction=0.25,
        seed=0, min_recordings_per_split=1)
    val = EV.validate_protocol_isolation(task, ident)
    rng = np.random.RandomState(0)
    bi = {b: {} for b in ("X", "theta", "R", "joint")}
    for r in recs:
        lbl = 0.0 if r["class_name"] == "walk" else 1.0
        subj = 0.0 if r["subject"] == "S1" else 1.0
        noise = 0.05 * rng.randn(3)
        # distinct synthetic branches: theta carries class-like scale, R
        # carries residual structure, X mixes, joint combines summaries
        bi["theta"][r["instance_id"]] = np.array(
            [2.0 * lbl - 1.0, 0.5 * lbl, 0.1 * lbl]) + noise
        bi["R"][r["instance_id"]] = np.array(
            [0.2 * subj, -0.1 * subj, 0.3 * subj]) + noise
        bi["X"][r["instance_id"]] = np.array(
            [0.8 * lbl + 0.2 * subj, 0.4 * lbl - 0.2 * subj,
             0.2 * lbl + 0.1 * subj]) + noise
        bi["joint"][r["instance_id"]] = bi["X"][r["instance_id"]] + \
            0.25 * bi["theta"][r["instance_id"]]
    specs = {b: {"template": "LowDimEncoder"}
             for b in ("X", "theta", "R", "joint")}
    ro_cfg = {"steps": 30, "mlp_steps": 20, "mlp_hidden": 4,
              "eval_every": 10, "nonlinear_readout": True}
    res = EV.evaluate_pairing_protocol(
        task, bi, target_kind="classification", class_names=task["classes"],
        labels_by_id=task["label_by_instance_id"], branch_specs=specs,
        readout_config=ro_cfg, encoder_config={"max_epochs": 1},
        subterm_branch_names=[], device="cpu", seed=0)
    # identity branch evaluation
    items_id = {}
    for r in recs:
        subj_val = 0.0 if r["subject"] == "S1" else 1.0
        items_id[r["instance_id"]] = np.array(
            [2.0 * subj_val - 1.0 + 0.05 * rng.randn(),
             0.5 * subj_val + 0.05 * rng.randn()])
    ev_id = EV.evaluate_branch_on_protocol(
        ident, items_id, target_kind="classification",
        class_names=ident["classes"],
        labels_by_id=ident["label_by_instance_id"],
        branch_spec={"template": "LowDimEncoder"},
        readout_config={"steps": 30, "eval_every": 10,
                        "nonlinear_readout": False},
        encoder_config={"max_epochs": 1}, device="cpu", seed=0)
    payload = {
        "note": "tiny synthetic interface smoke only; not a scientific result",
        "isolation_validation": val,
        "task_pairing_evaluation": {
            "status": res["status"],
            "evaluated": res["evaluated"],
            "common_support": res["common_support"],
            "losses_R_Q": res["losses_R_Q"],
            "deltas": res["deltas"],
            "U_Q": res["U_Q"],
            "labels_isolated_from_encoders": res[
                "labels_isolated_from_encoders"],
            "branches": {
                b: {
                    "status": br["status"],
                    "evaluated": br["evaluated"],
                    "n_train": br["n_train"],
                    "n_val": br["n_val"],
                    "n_test": br["n_test"],
                    "metrics_test": br["metrics"]["test"],
                    "U_Q": br["U_Q"],
                    "labels_used_for_encoder_fit": br[
                        "labels_used_for_encoder_fit"],
                    "encoder_template": br["template_info"]["template"],
                    "mlp_test_ce": br["metrics"].get("mlp_test_ce"),
                } for b, br in res["branches"].items()},
        },
        "identity_branch_evaluation": {
            "status": ev_id["status"],
            "evaluated": ev_id["evaluated"],
            "metrics_test": ev_id["metrics"]["test"],
            "U_Q": ev_id["U_Q"],
            "labels_used_for_encoder_fit": ev_id[
                "labels_used_for_encoder_fit"],
            "coverage": ev_id["coverage"],
        },
    }
    _write_json(os.path.join(out_dir, "evaluation_smoke.json"), payload)
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--max_instances_per_dataset", type=int, default=1)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--skip_evaluation_smoke", action="store_true")
    args = ap.parse_args()
    project_root = os.path.abspath(args.project_root)
    out_dir = os.path.abspath(
        args.out_dir or os.path.join(
            project_root, "experiments", "full_sequence_har",
            "stage1_axis_stage2_decoupling_smoke"))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(
            project_root, "experiments", "full_sequence_har", "splits"))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    reg1 = S1.validate_stage1_registry()
    reg2 = S2.validate_stage2_registry()
    if not reg1["valid"] or not reg2["valid"]:
        raise RuntimeError(f"registry validation failed: {reg1['errors']} "
                           f"{reg2['errors']}")

    stage1_rows = []
    pairing_rows = []
    instance_records = []
    protocol_rows = []
    native_check_summary = []
    dataset_rows = []
    eval_smoke = None
    for ds in args.datasets:
        rec_info = SD.build_instance_records(
            ds, project_root, include_excluded=False)
        recs = rec_info["included"]
        picked, split_info, sel_source = _select_instances(
            ds, recs, split_dir, args.fold, args.max_instances_per_dataset)
        ds_summary = {
            "dataset": ds,
            "n_included_records": len(recs),
            "selection_source": sel_source,
            "fold": int(args.fold),
            "max_instances_per_dataset": int(args.max_instances_per_dataset),
            "selected_instance_ids": [r["instance_id"] for r in picked],
            "source_domain_train_only": bool(
                sel_source.startswith("split_fold0_train")),
            "split_file": (split_info or {}).get("split_file"),
            "split_hash": (split_info or {}).get("split_hash"),
            "held_out_identity": (split_info or {}).get(
                "held_out_identity"),
        }
        dataset_rows.append(ds_summary)
        if not args.skip_evaluation_smoke:
            try:
                protocol_rows.append(_protocol_summary(
                    ds, recs, split_info, args.fold))
            except Exception as e:
                protocol_rows.append({
                    "dataset": ds, "error": str(e),
                    "traceback": traceback.format_exc()})
        for rec in picked:
            iid = rec["instance_id"]
            t_inst = time.time()
            loaded = SD.load_native_sequence(rec, project_root)
            ctx = OPS.AxisFieldContext.from_native_loaded(
                loaded, dataset=ds, project_root=project_root)
            objs = S1.compute_stage1_objects(ctx)
            checks = S1.check_stage1_native_identities(ctx, objs)
            pairs = S2.build_all_pairings(ctx)
            for oid, entry in S1.STAGE1_OBJECT_REGISTRY.items():
                res = objs[oid]
                stage1_rows.append(_stage1_row(ds, iid, entry, res))
            for pid, pr in pairs.items():
                pairing_rows.append(_pairing_row(ds, iid, pr))
            inst_summary = {
                "dataset": ds,
                "instance_id": iid,
                "subject": rec.get("subject"),
                "class_name": rec.get("class_name"),
                "label": rec.get("label"),
                "recording_id": rec.get("recording_id"),
                "native_shape": list(loaded["X"].shape),
                "native_hz": loaded["meta"].get("native_hz"),
                "duration_support_sec": loaded["meta"].get(
                    "duration_support_sec"),
                "valid_fraction": float(np.asarray(loaded["V"]).mean()),
                "contact_fraction": float(ctx.M.mean())
                if ctx.M is not None else None,
                "layout_shape": [ctx.H, ctx.W],
                "load_unit": ctx.load_unit,
                "raw_unit": ctx.raw_unit,
                "grid_gradient_applicable": ctx.grid_gradient_applicable,
                "grid_gradient_exception_reason":
                    ctx.grid_gradient_exception_reason,
                "grid_axis_coord_interpretation":
                    ctx.grid_axis_coord_interpretation,
                "contact_rule": ctx.contact_meta,
                "stage1_object_status_counts": dict(Counter(
                    v.status for v in objs.values())),
                "stage1_native_checks": {
                    "all_checked_passed": checks["all_checked_passed"],
                    "failed_relations": checks["failed_relations"],
                    "checked_relations": checks["checked_relations"],
                    "condition_not_met_relations": checks[
                        "condition_not_met_relations"],
                    "relations": {
                        k: {
                            "status": v.get("status"),
                            "condition_met": v.get("condition_met"),
                            "passed": v.get("passed"),
                            "max_abs_error": v.get("max_abs_error"),
                            "n_checked": v.get("n_checked"),
                            "reason": v.get("reason"),
                        } for k, v in checks["relations"].items()},
                },
                "stage2_pairing_status_counts": dict(Counter(
                    p.status for p in pairs.values())),
                "stage2_recovery_passed": {
                    p.pairing_id: p.recovery.get("passed")
                    for p in pairs.values()},
                "stage2_objects_summary": {
                    p.pairing_id: p.summary() for p in pairs.values()},
                "stage1_objects_summary": {
                    oid: objs[oid].summary() for oid in objs},
                "elapsed_sec": round(time.time() - t_inst, 3),
            }
            inst_path = os.path.join(
                out_dir, "instances", f"{_safe_id(ds)}__{_safe_id(iid)}.json")
            _write_json(inst_path, inst_summary)
            instance_records.append({
                "dataset": ds, "instance_id": iid,
                "summary_file": inst_path,
                "elapsed_sec": inst_summary["elapsed_sec"],
                "stage1_native_all_checked_passed":
                    checks["all_checked_passed"],
                "stage1_failed_relations": checks["failed_relations"],
                "stage2_status_counts": inst_summary[
                    "stage2_pairing_status_counts"],
                "stage2_recovery_passed": inst_summary[
                    "stage2_recovery_passed"],
                "grid_gradient_applicable": ctx.grid_gradient_applicable,
            })
            native_check_summary.append({
                "dataset": ds, "instance_id": iid,
                "all_checked_passed": checks["all_checked_passed"],
                "failed_relations": checks["failed_relations"],
                "checked": checks["checked_relations"],
                "skipped_condition_not_met": checks[
                    "condition_not_met_relations"],
                "relations": {k: {
                    "status": v.get("status"),
                    "condition_met": v.get("condition_met"),
                    "passed": v.get("passed"),
                    "max_abs_error": v.get("max_abs_error"),
                    "n_checked": v.get("n_checked"),
                } for k, v in checks["relations"].items()},
            })
            del pairs, objs, ctx, loaded

    # CSV artifacts
    def _write_csv(path, rows):
        if not rows:
            return
        fields = []
        for r in rows:
            for k in r.keys():
                if k not in fields:
                    fields.append(k)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
    _write_csv(os.path.join(out_dir, "stage1_objects.csv"), stage1_rows)
    _write_csv(os.path.join(out_dir, "stage2_pairings.csv"), pairing_rows)
    _write_json(os.path.join(out_dir, "stage1_native_checks.json"), {
        "tolerance": {"rtol": OPS.DEFAULT_NATIVE_RTOL,
                      "atol": OPS.DEFAULT_NATIVE_ATOL},
        "instances": native_check_summary,
        "all_instances_checked_passed": bool(all(
            x["all_checked_passed"] for x in native_check_summary)),
    })
    _write_json(os.path.join(out_dir, "protocols_smoke.json"), {
        "note": "metadata-only protocol construction/support summary; "
                "no label-based training performed",
        "datasets": protocol_rows,
    })

    if not args.skip_evaluation_smoke:
        eval_smoke = _synthetic_evaluation_smoke(out_dir)

    object_status_counts = Counter(r["status"] for r in stage1_rows)
    pairing_status_counts = Counter(r["status"] for r in pairing_rows)
    pairing_recovery_counts = Counter(
        str(r["recovery_status"]) for r in pairing_rows)
    manifest = {
        "schema": "tactile_stage1_stage2_smoke/v1",
        "generated_at_unix": time.time(),
        "project_root": project_root,
        "out_dir": out_dir,
        "datasets_requested": list(args.datasets),
        "fold": int(args.fold),
        "max_instances_per_dataset": int(args.max_instances_per_dataset),
        "script": os.path.abspath(__file__),
        "modules": {
            "tactile_axis_operators": os.path.abspath(
                OPS.__file__),
            "tactile_stage1_axis_objects": os.path.abspath(
                S1.__file__),
            "tactile_stage2_decoupling": os.path.abspath(
                S2.__file__),
            "tactile_stage2_evaluation": os.path.abspath(
                EV.__file__),
        },
        "registry_validation": {"stage1": reg1, "stage2": reg2},
        "dataset_selections": dataset_rows,
        "n_instances_run": len(instance_records),
        "instances": instance_records,
        "n_stage1_rows": len(stage1_rows),
        "n_stage2_rows": len(pairing_rows),
        "stage1_status_counts": dict(object_status_counts),
        "stage2_status_counts": dict(pairing_status_counts),
        "stage2_recovery_status_counts": dict(pairing_recovery_counts),
        "stage1_native_checks_all_passed": bool(all(
            x["all_checked_passed"] for x in native_check_summary)),
        "evaluation_smoke_run": bool(eval_smoke is not None),
        "artifacts": [
            "manifest.json",
            "smoke_summary.json",
            "stage1_objects.csv",
            "stage2_pairings.csv",
            "stage1_native_checks.json",
            "protocols_smoke.json",
            "evaluation_smoke.json" if eval_smoke is not None else None,
            "instances/",
        ],
        "note": "small representative smoke subset (fold source-domain "
                "train only when split found) + tiny synthetic evaluation "
                "interface smoke; not a scientific result; no full 43-fold "
                "training started",
    }
    manifest["artifacts"] = [x for x in manifest["artifacts"] if x]
    _write_json(os.path.join(out_dir, "manifest.json"), manifest)

    summary = {
        "schema": "tactile_stage1_stage2_smoke_summary/v1",
        "n_instances": len(instance_records),
        "datasets": [x["dataset"] for x in dataset_rows],
        "n_stage1_objects_registered": len(S1.STAGE1_OBJECT_REGISTRY),
        "n_stage1_representative_implemented":
            len(S1.STAGE1_REPRESENTATIVE_OBJECT_IDS),
        "n_stage1_rows": len(stage1_rows),
        "n_stage2_pairings": len(S2.PAIRING_IDS),
        "n_stage2_rows": len(pairing_rows),
        "stage1_status_counts": dict(object_status_counts),
        "stage2_status_counts": dict(pairing_status_counts),
        "stage2_recovery_status_counts": dict(pairing_recovery_counts),
        "stage1_native_checks_all_passed": manifest[
            "stage1_native_checks_all_passed"],
        "stage2_all_recoveries_passed_or_unavailable":
            all(r["recovery_passed"] in (True, None)
                for r in pairing_rows),
        "layout_not_applicable_objects": [
            {"dataset": r["dataset"], "instance_id": r["instance_id"],
             "object_id": r["object_id"], "status": r["status"],
             "reason": r["reason"]}
            for r in stage1_rows
            if r["status"] == "layout_not_applicable"],
        "datasets_stage1_object_coverage": {
            ds: {
                "objects_defined": sorted({r["object_id"] for r in stage1_rows
                                           if r["dataset"] == ds and
                                           r["status"] == "defined"}),
                "objects_not_defined": sorted({
                    (r["object_id"], r["status"], r["reason"])
                    for r in stage1_rows
                    if r["dataset"] == ds and
                    r["status"] != "defined"}),
            } for ds in args.datasets},
        "datasets_stage2_pairing_status": {
            ds: dict(Counter(r["status"] for r in pairing_rows
                             if r["dataset"] == ds))
            for ds in args.datasets},
        "protocols_smoke_file": os.path.join(out_dir, "protocols_smoke.json"),
        "evaluation_smoke_file": (
            os.path.join(out_dir, "evaluation_smoke.json")
            if eval_smoke is not None else None),
        "elapsed_sec": round(time.time() - t0, 3),
    }
    _write_json(os.path.join(out_dir, "smoke_summary.json"), summary)
    print(json.dumps({
        "out_dir": out_dir,
        "n_instances": len(instance_records),
        "n_stage1_rows": len(stage1_rows),
        "n_stage2_rows": len(pairing_rows),
        "stage1_native_all_passed": summary[
            "stage1_native_checks_all_passed"],
        "stage2_recovery_passed_or_unavailable": summary[
            "stage2_all_recoveries_passed_or_unavailable"],
        "evaluation_smoke_run": eval_smoke is not None,
        "elapsed_sec": summary["elapsed_sec"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
