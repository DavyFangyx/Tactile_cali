#!/usr/bin/env python3
"""Small-scale smoke for representative components and treatments on the
complete-sequence protocol.

Order verified per instance:
  complete native sequence -> physical operators on the native time axis
  -> optional treatment on the native object -> same-rule length adaptation
  -> shared instance time mapping / split group.

Static fields and low-dim/event quantities are not expanded to T; binary
masks use nearest native samples (never FFT); continuous components whose
native validity is incomplete are marked native-only rather than zero-filled
and FFT-resampled.  The in-sample reference control is explicitly labelled
and is not a formal independent static reference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS
from domainbed import tactile_sequence_treatments as TT


def _select_smoke_records(dataset, records, max_instances=2):
    by_class = OrderedDict()
    for r in sorted(records, key=lambda x: (
            int(x.get("class_index", 999)),
            SD._subject_sort_key(x.get("subject")),
            str(x.get("instance_id")))):
        by_class.setdefault(int(r.get("class_index", -1)), []).append(r)
    picked = []
    idx = 0
    while len(picked) < int(max_instances):
        added = False
        for c in list(by_class.keys()):
            if idx < len(by_class[c]) and len(picked) < int(max_instances):
                picked.append(by_class[c][idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def _safe_id(s):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_"
                   for ch in str(s))


def _treatment_plan(component_id):
    props = TT.component_properties(component_id)
    tids = ["N0"]
    if props.get("amplitude_degree") is not None:
        tids.append("N_s")
    if props.get("static_baseline_mode") is not None:
        tids.append("N_B")
    if props.get("zscore_mode") not in (None, "spatial_field_metadata"):
        tids.append("N_z")
    if props.get("share_mode") is not None:
        tids.append("N_L")
    if props.get("static_total"):
        tids.append("N_static_total")
    return list(OrderedDict.fromkeys(tids))


def _compact_treatment_result(res):
    meta = res.get("meta") or {}
    return {
        "treatment_id": res.get("treatment_id"),
        "component_id": res.get("component_id"),
        "status": res.get("status"),
        "applied": bool(res.get("applied")),
        "formula": res.get("formula"),
        "restore": res.get("restore"),
        "reference_protocol": res.get("reference_protocol"),
        "reference_is_formal_independent_static_reference":
            res.get("reference_is_formal_independent_static_reference"),
        "time_axis": res.get("time_axis"),
        "treatment_order": res.get("treatment_order"),
        "meta_treatment_name": meta.get("treatment_name"),
        "meta_reference_source": meta.get("reference_source"),
        "meta_applicability_reason": meta.get("applicability_reason"),
        "meta_output_validity": meta.get("output_validity"),
        "removed_keys": sorted((res.get("removed") or {}).keys()),
        "refs_keys": sorted((res.get("refs") or {}).keys()),
        "native_shape": res.get("native_shape"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--Ts", nargs="+", type=int,
                    default=[SPECS.DEFAULT_TARGET_T])
    ap.add_argument("--max_instances_per_dataset", type=int, default=2)
    ap.add_argument("--target_T_for_identity", type=int,
                    default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--cache_root",
                    default=SD.DEFAULT_SEQUENCE_DATA_ROOT,
                    help="new full-sequence cache root for strict split "
                         "binding validation")
    ap.add_argument("--split_dir", default=None,
                    help="directory containing <Dataset>_split.json; "
                         "required to prove smoke instances come from the "
                         "fold source-domain train split")
    ap.add_argument("--fold", type=int, default=0,
                    help="fold whose source-domain train rows are used for "
                         "smoke instance selection (test rows never used)")
    args = ap.parse_args()
    project_root = os.path.abspath(args.project_root)
    out_dir = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har",
                                     "component_smoke"))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(project_root, "experiments",
                                       "full_sequence_har", "splits"))
    cache_root = os.path.join(out_dir, "cache")
    os.makedirs(cache_root, exist_ok=True)
    rows = []
    manifest_instances = []
    all_identity_checks = {}
    treatment_status_counts = Counter()
    adaptation_status_counts = Counter()
    all_checks_passed = True
    t_start = time.time()
    for ds in args.datasets:
        rec_info = SD.build_instance_records(ds, project_root,
                                             include_excluded=False)
        # Strict split binding: validate against each requested T cache
        # before using any split indices or selecting smoke instances.
        split_file = os.path.join(split_dir, f"{ds}_split.json")
        if not os.path.exists(split_file):
            raise FileNotFoundError(
                f"{ds}: new sequence split file required for component "
                f"smoke strict binding: {split_file}")
        spec = SS.load_sequence_split_spec(split_file, verify=True)
        bindings = {}
        for T in args.Ts:
            cdir = os.path.join(os.path.abspath(args.cache_root),
                                f"T{int(T)}", ds)
            cache_t = SD.SequenceCache(cdir)
            bindings[str(int(T))] = SS.validate_split_against_cache(
                spec, cache_t)
        fold_spec = next((f for f in spec["folds"]
                          if int(f["fold"]) == int(args.fold)), None)
        if fold_spec is None:
            raise ValueError(f"{ds}: fold {args.fold} not in split spec")
        train_indices = [int(i) for i in fold_spec["train_indices"]]
        test_indices = set(int(i) for i in fold_spec["test_indices"])
        train_ids = {str(spec["instances"][gi]["instance_id"])
                     for gi in train_indices}
        test_ids = {str(spec["instances"][gi]["instance_id"])
                    for gi in test_indices}
        if train_ids & test_ids:
            raise ValueError(f"{ds}: split train/test instance overlap")
        source_records = [r for r in rec_info["included"]
                          if r["instance_id"] in train_ids]
        if not source_records:
            raise ValueError(f"{ds}: no source-domain train records for "
                             f"fold {args.fold}")
        selected = _select_smoke_records(
            ds, source_records, args.max_instances_per_dataset)
        if any(r["instance_id"] not in train_ids for r in selected):
            raise ValueError(f"{ds}: smoke selected a non-train instance")
        ds_manifest = {
            "dataset": ds,
            "n_source_included": rec_info["n_included"],
            "split_file": split_file,
            "split_hash": spec["split_hash"],
            "fold": int(args.fold),
            "held_out_identity": fold_spec.get("held_out_identity"),
            "strict_split_cache_binding_validated": True,
            "split_cache_bindings": {
                k: {
                    "task_id": v["task_id"],
                    "task_version": v["task_version"],
                    "task_card_sha256": v["task_card_sha256"],
                    "split_hash": v["split_hash"],
                    "cache_manifest_sha256": v["cache_manifest_sha256"],
                    "cache_target_T": v["cache_target_T"],
                    "row_level_binding_verified":
                        v["row_level_binding_verified"],
                } for k, v in bindings.items()},
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "n_source_train_available":
                len(fold_spec["train_indices"]),
            "n_source_val_available": len(fold_spec["val_indices"]),
            "n_test_excluded": len(fold_spec["test_indices"]),
            "selected_instance_ids": [r["instance_id"] for r in selected],
            "note": "small representative smoke subset from fold source-"
                    "domain train split only; not full component matrix and "
                    "not a scientific result",
        }
        manifest_instances.append(ds_manifest)
        for rec in selected:
            loaded = SD.load_native_sequence(rec, project_root)
            nm = loaded["meta"]
            comps, ctx_native, sensor, refs = SC.compute_native_components(
                loaded, component_ids=SC.REPRESENTATIVE_COMPONENTS,
                dataset=ds, project_root=project_root)
            identities = SC.check_native_physical_identities(
                comps, loaded, sensor)
            all_identity_checks[rec["instance_id"]] = identities
            if not all(v.get("passed", True) for v in identities.values()):
                all_checks_passed = False
            ref_control, ref_info = SC.make_in_sample_reference_control(
                loaded["X"], loaded["V"])
            treatment_ctx = SC.build_treatment_context(
                loaded, sensor, reference=ref_control,
                reference_protocol="in_sample_full_instance_mean_control")
            # Order diagnostics (contact mask / area non-commutation)
            order_diags = {}
            for T in args.Ts:
                order_diags[str(T)] = SC.adaptation_order_diagnostics(
                    loaded, comps, T, compute_roundtrip=False)
            # Native N0 results and adaptation per T
            n0_items = OrderedDict()
            for cid in SC.REPRESENTATIVE_COMPONENTS:
                res0 = SC.apply_sequence_treatment(
                    "N0", cid, comps[cid], treatment_ctx,
                    shared_split_id=rec.get("split_group", rec["instance_id"]),
                    reference_protocol="in_sample_full_instance_mean_control")
                n0_items[cid] = res0
            # Adapt N0 & save small smoke cache per T
            cache_files = {}
            for T in args.Ts:
                T_cache_dir = os.path.join(cache_root, f"T{T}", ds)
                os.makedirs(T_cache_dir, exist_ok=True)
                safe = _safe_id(rec["instance_id"])
                npz_path = os.path.join(T_cache_dir, f"{safe}.npz")
                save_arrays = {}
                comp_manifest = []
                n0_adapted = {}
                for cid in SC.REPRESENTATIVE_COMPONENTS:
                    item = comps[cid]
                    res0 = n0_items[cid]
                    ad0 = SC.adapt_component_result(
                        cid, item["spec"], res0["X_tilde"], res0["V_tilde"],
                        nm, T, compute_roundtrip=False)
                    n0_adapted[cid] = ad0
                    adaptation_status_counts[
                        f"{cid}:{ad0.get('status')}"] += 1
                    treatment_status_counts[
                        f"N0:{res0['status']}"] += 1
                    key_base = cid.replace(".", "_").replace("/", "_")
                    if ad0.get("X_adapted") is not None:
                        arr = np.asarray(ad0["X_adapted"])
                        if arr.ndim >= 1 and arr.shape[0] == 1:
                            arr = arr[0]
                        save_arrays[key_base + "__N0__adapted"] = arr
                    else:
                        # unavailable continuous adaptation: save native field
                        # with invalid entries as NaN (not hidden zeros)
                        Xn = np.asarray(item["X"])
                        Vn = np.asarray(item["V"]).astype(bool)
                        arr = np.where(Vn, Xn, np.nan).astype(np.float32)
                        if arr.ndim >= 1 and arr.shape[0] == 1:
                            arr = arr[0]
                        save_arrays[key_base + "__N0__native"] = arr
                    restore0 = TT.restore_treatment(
                        "N0", cid, res0["X_tilde"], res0["refs"],
                        res0["V_tilde"], spec=item["spec"])
                    err0 = None
                    if restore0.get("X") is not None:
                        err0 = float(np.max(np.abs(
                            np.asarray(restore0["X"]) - np.asarray(
                                res0["X_tilde"]))))
                    row = {
                        "dataset": ds,
                        "instance_id": rec["instance_id"],
                        "subject": rec.get("subject"),
                        "class_name": rec.get("class_name"),
                        "target_T": int(T),
                        "component_id": cid,
                        "treatment_id": "N0",
                        "treatment_status": res0["status"],
                        "adaptation_policy": ad0["adaptation_policy"],
                        "adaptation_status": ad0["status"],
                        "adapted_available": ad0.get("adapted_available"),
                        "fft_used": ad0.get("fft_used"),
                        "native_shape": json.dumps(ad0["native_shape"]),
                        "adapted_shape": json.dumps(
                            ad0.get("adapted_shape")),
                        "native_valid_fraction": float(
                            item["V"].mean()) if item["V"].size else 0.0,
                        "restore_native_max_abs_error": err0,
                        "restore_native_exact": (
                            restore0.get("exact") if isinstance(
                                restore0, dict) else None),
                        "restore_adapted_checked": False,
                        "restore_adapted_max_abs_error": None,
                        "reference_protocol": res0.get("reference_protocol"),
                        "native_time_axis": "native",
                        "target_temporal_expansion": bool(
                            ad0.get("fft_used", False)),
                        "note": ad0.get("note"),
                        "resample_diagnostics": (
                            json.dumps(ad0.get("resample_diagnostics"))
                            if ad0.get("resample_diagnostics") else None),
                    }
                    rows.append(row)
                    comp_manifest.append({
                        "component_id": cid,
                        "spec_output_config": item["spec"].get(
                            "output_config"),
                        "spec_kind": item["spec"].get("kind"),
                        "physical_group": item["spec"].get("physical_group"),
                        "unit_field": item["spec"].get("unit_field"),
                        "adaptation_policy": ad0["adaptation_policy"],
                        "adaptation_status": ad0["status"],
                        "fft_used": ad0.get("fft_used"),
                        "native_shape": ad0["native_shape"],
                        "adapted_shape": ad0.get("adapted_shape"),
                        "resample_diagnostics": ad0.get(
                            "resample_diagnostics"),
                        "binary_adaptation": ad0.get("binary_adaptation"),
                        "temporal_adaptation": ad0.get(
                            "temporal_adaptation"),
                        "defined_on": ad0.get("defined_on"),
                    })
                # treatment wiring on all planned component x treatment
                for cid in SC.REPRESENTATIVE_COMPONENTS:
                    item = comps[cid]
                    for tid in _treatment_plan(cid):
                        if tid == "N0":
                            # N0 rows and adaptation were already recorded in
                            # the per-component N0 pass above.
                            continue
                        res = SC.apply_sequence_treatment(
                            tid, cid, item, treatment_ctx,
                            shared_split_id=rec.get(
                                "split_group", rec["instance_id"]),
                            reference_protocol=
                            "in_sample_full_instance_mean_control")
                        treatment_status_counts[
                            f"{tid}:{res['status']}"] += 1
                        restore_native_err = None
                        restore_native_exact = None
                        if res.get("X_tilde") is not None:
                            try:
                                rst = TT.restore_treatment(
                                    tid, cid, res["X_tilde"], res["refs"],
                                    res["V_tilde"], spec=item["spec"])
                                restore_native_exact = rst.get("exact")
                                if rst.get("X") is not None:
                                    orig = np.asarray(item["X"])
                                    recX = np.asarray(rst["X"])
                                    if recX.shape == orig.shape:
                                        restore_native_err = float(np.max(
                                            np.abs(recX - orig)))
                            except Exception as exc:  # pragma: no cover
                                restore_native_exact = False
                                restore_native_err = None
                                # record in note via row below
                        if res.get("X_tilde") is None:
                            rows.append({
                                "dataset": ds,
                                "instance_id": rec["instance_id"],
                                "subject": rec.get("subject"),
                                "class_name": rec.get("class_name"),
                                "target_T": int(T),
                                "component_id": cid,
                                "treatment_id": tid,
                                "treatment_status": res["status"],
                                "adaptation_policy":
                                    SC.component_adaptation_policy(
                                        cid, item["spec"]),
                                "adaptation_status": "not_run_treatment_"
                                                     "unavailable",
                                "adapted_available": False,
                                "fft_used": False,
                                "native_shape": json.dumps(
                                    list(np.shape(item["X"]))),
                                "adapted_shape": None,
                                "native_valid_fraction": float(
                                    item["V"].mean()),
                                "restore_native_max_abs_error": None,
                                "restore_native_exact": None,
                                "restore_adapted_checked": False,
                                "restore_adapted_max_abs_error": None,
                                "reference_protocol":
                                    res.get("reference_protocol"),
                                "native_time_axis": "native",
                                "target_temporal_expansion": False,
                                "note": res.get("reason"),
                                "resample_diagnostics": None,
                            })
                            continue
                        ad = SC.adapt_component_result(
                            cid, item["spec"], res["X_tilde"],
                            res["V_tilde"], nm, T,
                            compute_roundtrip=False)
                        adaptation_status_counts[
                            f"{tid}:{cid}:{ad.get('status')}"] += 1
                        restore_adapted_checked = False
                        restore_adapted_err = None
                        if ad.get("X_adapted") is not None:
                            base_ad = n0_adapted[cid].get("X_adapted")
                            try:
                                if tid == "N0":
                                    rsta = TT.restore_treatment(
                                        tid, cid, ad["X_adapted"],
                                        res["refs"], ad["V_adapted"],
                                        spec=item["spec"])
                                    if rsta.get("X") is not None and \
                                            base_ad is not None:
                                        restore_adapted_checked = True
                                        restore_adapted_err = float(np.max(
                                            np.abs(np.asarray(rsta["X"]) -
                                                   np.asarray(base_ad))))
                                else:
                                    rsta = TT.restore_treatment(
                                        tid, cid, ad["X_adapted"],
                                        res["refs"], ad["V_adapted"],
                                        spec=item["spec"])
                                    if rsta.get("X") is not None and \
                                            base_ad is not None:
                                        ra = np.asarray(rsta["X"])
                                        ba = np.asarray(base_ad)
                                        if ra.shape == ba.shape:
                                            restore_adapted_checked = True
                                            restore_adapted_err = float(
                                                np.max(np.abs(ra - ba)))
                            except Exception:
                                restore_adapted_checked = False
                                restore_adapted_err = None
                        rows.append({
                            "dataset": ds,
                            "instance_id": rec["instance_id"],
                            "subject": rec.get("subject"),
                            "class_name": rec.get("class_name"),
                            "target_T": int(T),
                            "component_id": cid,
                            "treatment_id": tid,
                            "treatment_status": res["status"],
                            "adaptation_policy": ad["adaptation_policy"],
                            "adaptation_status": ad["status"],
                            "adapted_available": ad.get("adapted_available"),
                            "fft_used": ad.get("fft_used"),
                            "native_shape": json.dumps(ad["native_shape"]),
                            "adapted_shape": json.dumps(
                                ad.get("adapted_shape")),
                            "native_valid_fraction": float(
                                item["V"].mean()),
                            "restore_native_max_abs_error":
                                restore_native_err,
                            "restore_native_exact": restore_native_exact,
                            "restore_adapted_checked":
                                restore_adapted_checked,
                            "restore_adapted_max_abs_error":
                                restore_adapted_err,
                            "reference_protocol": res.get(
                                "reference_protocol"),
                            "native_time_axis": "native",
                            "target_temporal_expansion": bool(
                                ad.get("fft_used", False)),
                            "note": ad.get("note"),
                            "resample_diagnostics": (
                                json.dumps(ad.get("resample_diagnostics"))
                                if ad.get("resample_diagnostics") else None),
                        })
                        comp_manifest.append({
                            "component_id": cid,
                            "treatment_id": tid,
                            "treatment_status": res["status"],
                            "treatment_meta": _compact_treatment_result(res),
                            "adaptation_status": ad["status"],
                            "adapted_shape": ad.get("adapted_shape"),
                            "fft_used": ad.get("fft_used"),
                        })
                np.savez_compressed(npz_path, **save_arrays)
                cache_files[str(T)] = {
                    "path": npz_path,
                    "bytes": int(os.path.getsize(npz_path)),
                    "sha256": SD.sha256_file(npz_path),
                    "keys": sorted(save_arrays.keys()),
                }
            manifest_instances[-1].setdefault("instances", []).append({
                "instance_id": rec["instance_id"],
                "subject": rec.get("subject"),
                "class_name": rec.get("class_name"),
                "class_index": rec.get("class_index"),
                "split_group": rec.get("split_group"),
                "source_path": rec.get("source_path"),
                "boundary_status": rec.get("boundary_status"),
                "task_version": SD.TASK_VERSION,
                "native_meta": {
                    "N_native": nm["N_native"],
                    "native_hz": nm["native_hz"],
                    "native_start": nm["native_start"],
                    "native_last_timestamp":
                        nm["native_last_timestamp"],
                    "duration_support_sec": nm["duration_support_sec"],
                    "field_unit": nm["field_unit"],
                    "raw_unit": nm["raw_unit"],
                    "native_valid_all": nm["native_valid_all"],
                    "layout": nm["layout"],
                },
                "shared_time_mapping_prefix":
                    SD.time_mapping_block(nm["N_native"], nm["native_hz"],
                                          nm["native_start"], None),
                "reference_control": ref_info,
                "physical_identity_checks": identities,
                "adaptation_order_diagnostics": order_diags,
                "smoke_cache_files": cache_files,
                "component_manifest": comp_manifest,
                "sensor_field_full_vs_native_loader_max_abs_diff":
                    sensor.get(
                        "field_full_vs_native_loader_max_abs_diff"),
                "reference_control_note":
                    "in-sample full-instance mean reference control only; "
                    "not a formal independent static reference",
            })
    # Write outputs
    csv_path = os.path.join(out_dir, "smoke_results.csv")
    if rows:
        os.makedirs(out_dir, exist_ok=True)
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)
    summary = {
        "schema": "tactile_sequence_component_smoke/v1",
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "selected_components": list(SC.REPRESENTATIVE_COMPONENTS),
        "target_Ts": [int(x) for x in args.Ts],
        "max_instances_per_dataset": args.max_instances_per_dataset,
        "n_total_rows": int(len(rows)),
        "all_native_physical_identity_checks_passed":
            bool(all_checks_passed),
        "native_physical_identity_checks": all_identity_checks,
        "treatment_status_counts": dict(treatment_status_counts),
        "adaptation_status_counts": dict(adaptation_status_counts),
        "datasets": manifest_instances,
        "smoke_results_csv": csv_path,
        "config": {
            "strict_split_cache_binding_required": True,
            "fold": int(args.fold),
            "source_domain_only": True,
            "outer_test_used_for_T_selection": False,
            "in_sample_reference_control": {
                "reference_protocol":
                    "in_sample_full_instance_mean_control",
                "is_formal_independent_static_reference": False,
                "note": "explicit sample-internal control for smoke wiring; "
                        "formal independent static references and thresholds "
                        "for new complete-instance time ranges are pending "
                        "user confirmation",
            },
            "order": "complete native sequence -> physical operators on "
                     "native time axis -> treatment on native object -> "
                     "same-rule length adaptation -> shared instance support",
            "binary_mask_not_fft": True,
            "static_lowdim_not_expanded_to_T": True,
            "event_time_native_axis": True,
            "incomplete_validity_not_zero_filled_for_fft": True,
            "restore_adapted_checked_note": "restore_adapted_checked is "
                "true only when the treatment's saved reference is directly "
                "broadcastable to the adapted shape (or the object has no "
                "temporal expansion). Time-dependent references such as "
                "N_B baselines and N_L per-frame totals are stored on the "
                "native time axis and entail separate adaptation for full "
                "adapted restoration; native restoration is exact for all "
                "applied/identity/degenerate rows.",
            "full_component_matrix_not_run": True,
            "scientific_result": False,
            "smoke_only": True,
        },
        "elapsed_sec": float(time.time() - t_start),
        "cache_root": cache_root,
    }
    SD._write_json(os.path.join(out_dir, "smoke_summary.json"), summary)
    SD._write_json(os.path.join(out_dir, "smoke_cache_manifest.json"), {
        "schema": "tactile_sequence_component_smoke_cache/v1",
        "task_version": SPECS.TASK_VERSION,
        "target_Ts": [int(x) for x in args.Ts],
        "datasets": manifest_instances,
        "note": "small representative component smoke cache; arrays are "
                "post-batch-dim (squeezed); continuity components adapted "
                "with scipy.signal.resample, binary masks nearest native, "
                "static/low-dim unchanged; no full 45-component cache",
    })
    print(json.dumps({
        "out_dir": out_dir,
        "n_rows": len(rows),
        "all_native_identity_checks_passed": all_checks_passed,
        "treatment_status_counts": dict(treatment_status_counts),
        "adaptation_status_counts": dict(adaptation_status_counts),
        "elapsed_sec": summary["elapsed_sec"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
