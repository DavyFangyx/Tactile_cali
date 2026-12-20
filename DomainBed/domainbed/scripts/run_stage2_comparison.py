#!/usr/bin/env python3
"""Stage-2 component x treatment before/after comparison entry point.

Generates treated component data for one fixed component/treatment with
explicit reference/region configuration, then per outer fold retrains the
same encoder template (source-domain only, no test-subject leakage) for both
before and after branches and writes comparison/tracking outputs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

from domainbed import tactile_components as TC
from domainbed import tactile_static_reference as SR
from domainbed import tactile_treatments as TT
from domainbed import tactile_stage2_pipeline as S2
from domainbed.lib import splits


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _parse_coord(vals):
    if vals is None:
        return None
    return [float(v) for v in vals]


def _reference_inputs_from_file(path, cache, mapping_path=None):
    refs, meta = SR.load_reference_bundle(path)
    refs_by_sample, report = SR.prepare_entry_reference_bindings(
        cache, refs, mapping_path=mapping_path)
    # Never return a single reference for global broadcasting: all binding is
    # per sample via the checked strict (subject, wear_condition) mapping.
    return None, refs_by_sample, None, refs, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", default=None)
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--component", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--reference_file", default=None,
                    help="Reference bundle .json/.npz produced by "
                         "extract_static_references.py; defaults to cache "
                         "manifest static_references reference_file if present")
    ap.add_argument("--reference_mapping_file", default=None,
                    help="Checked non-overlap reference mapping JSON "
                         "(defaults to cache static_reference_mapping.json; "
                         "required when references are supplied)")
    ap.add_argument("--region_name", default=None)
    ap.add_argument("--region_mask_file", default=None,
                    help="npz with key 'region_mask' or 'mask'")
    ap.add_argument("--coord_origin", nargs=2, default=None)
    ap.add_argument("--coord_scale", nargs=2, default=None)
    ap.add_argument("--treatment_params_json", default=None)
    ap.add_argument("--reference_features_file", default=None)
    ap.add_argument("--combo_partners", nargs="*", default=None)
    ap.add_argument("--physical_targets", nargs="*", default=None)
    ap.add_argument("--probe_families", nargs="+", default=["linear"],
                    choices=["linear", "mlp"])
    ap.add_argument("--probe_steps", type=int, default=100)
    ap.add_argument("--probe_lr", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--lowdim_encoder", choices=["mlp", "identity"],
                    default="mlp")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--continuous_loss", choices=["huber", "mse", "l1"],
                    default="huber")
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--max_physical_features", type=int, default=4096)
    ap.add_argument("--skip_physical", action="store_true")
    ap.add_argument("--no_encoded_recovery", action="store_true")
    ap.add_argument("--recovery_steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.components_dir is None:
        if not (args.data_dir and args.dataset):
            raise SystemExit("Specify --components_dir or --data_dir+--dataset")
        args.components_dir = os.path.join(args.data_dir,
                                           f"{args.dataset}_components")
    cache = TC.ComponentCache(args.components_dir)
    dataset = cache.dataset
    os.makedirs(args.out_dir, exist_ok=True)
    tid = TT.normalize_treatment_id(args.treatment)
    if args.component not in cache.component_ids:
        raise KeyError(f"Component {args.component} not in cache")
    if args.split_file:
        split_spec = splits.load_split_spec(args.split_file)
        split_file = os.path.abspath(args.split_file)
    else:
        env_candidates = cache.manifest.get("source_cache", {}).get(
            "environments")
        env_names = splits.infer_env_names(dataset, cache.meta, env_candidates)
        split_spec = splits.build_shared_split_spec(
            dataset, cache.meta, env_names=env_names,
            holdout_fraction=cache.manifest.get("config", {}).get(
                "holdout_fraction", 0.2), trial_seed=args.seed)
        split_file = os.path.join(args.out_dir, "split_spec.json")
        splits.save_split_spec(split_file, split_spec)
    splits.validate_no_group_leakage(split_spec, cache.meta)

    ref_file = args.reference_file
    if ref_file is None:
        sr = cache.manifest.get("static_references") or {}
        rf = sr.get("reference_file")
        if rf:
            cand = os.path.join(cache.cache_dir, rf)
            if os.path.exists(cand):
                ref_file = cand
    reference = refs_by_sample = ref_by_subject = None
    reference_meta = None
    binding_report = None
    if ref_file:
        if not os.path.exists(ref_file):
            raise FileNotFoundError(f"Reference file not found: {ref_file}")
        reference, refs_by_sample, ref_by_subject, refs, binding_report = \
            _reference_inputs_from_file(
                ref_file, cache, mapping_path=args.reference_mapping_file)
        reference_meta = {
            "file": os.path.abspath(ref_file),
            "n_references": len(refs),
            "subjects": sorted(set(str(r.get("subject")) for r in refs)),
            "valid_references": int(sum(1 for r in refs if r.get("valid"))),
            "protocol_setting": SR.SETTING_WITH_TARGET_REFERENCE if len(refs) > 0
            else SR.SETTING_DIRECT_LOSO,
            "checked_mapping": {
                k: binding_report.get(k) for k in (
                    "mapping_version", "mapping_status",
                    "checked_non_overlap", "mapping_valid", "error",
                    "mapping_path", "n_samples", "n_mapped",
                    "n_missing_reference", "n_overlap_excluded",
                    "n_unverifiable")
                if k in binding_report},
            "binding_report": binding_report,
            "note": "source-subject references are strictly bound per sample "
                    "by exact (subject, wear_condition) via the checked "
                    "non-overlap mapping; no single-reference broadcast; "
                    "target-subject reference (if present) is used only as "
                    "prescribed input treatment parameter for those target "
                    "rows and never for training/encoder/selection",
        }
        if not binding_report.get("mapping_valid", False):
            print("WARNING: reference checked mapping unusable; all samples "
                  f"marked missing_reference: {binding_report.get('error')}")
    region_mask = None
    region_name = args.region_name
    if args.region_mask_file:
        z = np.load(args.region_mask_file, allow_pickle=True)
        key = "region_mask" if "region_mask" in z.files else "mask"
        region_mask = np.asarray(z[key], dtype=bool)
    elif region_name is not None:
        rnames = list(cache.sensor.get("region_names", []))
        if region_name not in rnames:
            raise SystemExit(f"Unknown region_name {region_name}; available "
                             f"{rnames}")
        region_mask = np.asarray(cache.sensor["region_masks"])[
            rnames.index(region_name)]
    coord_params = {}
    if args.coord_origin is not None or args.coord_scale is not None:
        coord_params = {
            "origin": _parse_coord(args.coord_origin) or [0.0, 0.0],
            "scale": _parse_coord(args.coord_scale) or [1.0, 1.0],
        }
    tparams = _load_json(args.treatment_params_json) \
        if args.treatment_params_json else {}
    reference_features = np.load(args.reference_features_file) \
        if args.reference_features_file else None
    # Reference protocol summary relative to fold test subjects
    test_subjects = [split_spec["envs"][int(splits.get_fold(split_spec,
                    int(f))["test_env"])]["env_name"]
                     for f in args.folds if str(f) != "all"]
    protocol = {
        "setting": (SR.SETTING_WITH_TARGET_REFERENCE
                    if ref_file and reference_meta and reference_meta[
                        "subjects"] else SR.SETTING_DIRECT_LOSO),
        "test_subjects_folds": test_subjects,
        "reference_subjects": (reference_meta or {}).get("subjects"),
        "test_subject_reference_supplied": bool(
            reference_meta and set(reference_meta.get("subjects", [])) &
            set(test_subjects)),
        "reference_binding": {
            k: binding_report.get(k) for k in (
                "mapping_version", "mapping_status", "checked_non_overlap",
                "mapping_valid", "error", "n_samples", "n_mapped",
                "n_missing_reference", "n_overlap_excluded",
                "n_unverifiable")
            if k in (binding_report or {})} if binding_report else None,
        "note": "references bind strictly by (subject, wear_condition) through "
                "the checked non-overlap mapping; samples without a matching "
                "verified reference are missing_reference (never borrowed "
                "from another subject and never zero-filled); if a "
                "target-subject static fragment is supplied it is a separate "
                "'with static reference' cross-subject setting and is usable "
                "only as prescribed input treatment parameter; never leaks "
                "into training/encoder/selection",
    }

    treated_dir = os.path.join(args.out_dir, "treated_cache")
    gen = S2.generate_treated_component_cache(
        cache, args.component, tid, treated_dir, reference=reference,
        references_by_sample=refs_by_sample,
        reference_by_subject=ref_by_subject, region_mask=region_mask,
        region_name=region_name, coordinate_params=coord_params or None,
        treatment_params=tparams or None, weight_by_sample=(
            cache.sensor.get("reference_weight_by_sample")),
        weight_unit=(cache.sensor.get("load_unit")
                     if cache.sensor.get("reference_weight_by_sample")
                     is not None else None),
        reference_features=reference_features,
        shared_split_id=split_spec["hash"], reference_protocol=protocol)
    print(f"treatment {tid} on {args.component}: status={gen['status']} "
          f"written={gen['written']} reason={gen['result']['reason']}")
    if not gen["written"]:
        manifest = S2._write_skipped_outputs(
            args.out_dir, dataset, args.component, tid, gen["status"],
            gen.get("skipped_reason"), split_spec,
            os.path.abspath(cache.cache_dir), None,
            tracking_extra={
                "treatment_generation": {
                    "status": gen["status"],
                    "reason": gen["result"]["reason"],
                    "reference_meta": reference_meta,
                    "protocol": protocol,
                }})
        print(f"skipped comparison -> {args.out_dir}")
        return
    treated_cache = TC.ComponentCache(treated_dir)
    fold_ids = args.folds
    if fold_ids != ["all"]:
        fold_ids = [int(x) for x in fold_ids]
    out = S2.compare_components_before_after(
        cache, treated_cache, args.component, tid, split_spec, args.out_dir,
        split_file=split_file, fold_ids=fold_ids,
        probe_families=args.probe_families, probe_steps=args.probe_steps,
        probe_lr=args.probe_lr, hidden=args.hidden, seed=args.seed,
        device=args.device, latent_dim=args.latent_dim,
        lowdim_encoder=args.lowdim_encoder, epochs=args.epochs,
        max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
        continuous_loss=args.continuous_loss, max_train=args.max_train,
        max_val=args.max_val, max_test=args.max_test,
        combo_partner_ids=args.combo_partners,
        physical_analysis=not args.skip_physical,
        max_physical_features=args.max_physical_features,
        run_encoded_recovery=not args.no_encoded_recovery,
        recovery_steps=args.recovery_steps, reference_features=reference_features,
        physical_targets=args.physical_targets,
        config_extra={
            "reference_meta": reference_meta,
            "protocol": protocol,
            "region_name": region_name,
            "coord_params": coord_params,
            "treatment_params": tparams,
            "out_dir_arg": args.out_dir,
        })
    # merge generation tracking/protocol into manifest
    mp = os.path.join(args.out_dir, "manifest.json")
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    man["treatment_generation"] = {
        "status": gen["status"],
        "cache_dir": os.path.abspath(treated_dir),
        "reference_meta": reference_meta,
        "protocol": protocol,
        "region_name": region_name,
        "coord_params": coord_params,
        "treatment_params": tparams,
    }
    man["reference_protocol"] = protocol
    if reference_meta:
        man.setdefault("reference", {})["file_meta"] = reference_meta
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2,
                  default=S2._json_default)
    print(f"Stage-2 comparison outputs -> {args.out_dir}: "
          f"results={man['counts']['results']} "
          f"restoration={man['counts']['restoration']} "
          f"physical={man['counts']['physical_readout']} "
          f"recovery={man['counts']['recovery_before_after']} "
          f"combo={man['counts']['combination_changes']} "
          f"refctrl={man['counts']['reference_control']}")


if __name__ == "__main__":
    main()
