#!/usr/bin/env python3
"""Stage-1 entry for original / static-reference / residual / region objects.

Runs physical recovery identities plus (optionally) encoded readout,
combination increments and encoded recovery over present objects.  Missing
references are recorded explicitly; when static references have not been
generated, analysis runs on the available subset and marks absent objects.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from domainbed import tactile_components as TC
from domainbed import tactile_static_reference as SR
from domainbed import tactile_reference_analysis as RA
from domainbed.lib import splits


def _reference_inputs(path, cache, mapping_path=None):
    refs, meta = SR.load_reference_bundle(path)
    refs_by_sample, report = SR.prepare_entry_reference_bindings(
        cache, refs, mapping_path=mapping_path)
    # Shared strict entry binding logic with run_stage2_comparison: no
    # single-reference broadcast; per-sample checked non-overlap mapping only.
    return None, refs_by_sample, None, refs, report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", required=True)
    ap.add_argument("--component", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--reference_file", default=None)
    ap.add_argument("--reference_mapping_file", default=None,
                    help="Checked non-overlap reference mapping JSON "
                         "(defaults to cache static_reference_mapping.json)")
    ap.add_argument("--region_name", default=None)
    ap.add_argument("--region_mask_file", default=None)
    ap.add_argument("--no_encoder_analysis", action="store_true")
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
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cache = TC.ComponentCache(args.components_dir)
    if args.component not in cache.component_ids:
        raise KeyError(f"Component {args.component} not in cache")
    if args.split_file:
        split_spec = splits.load_split_spec(args.split_file)
        split_file = os.path.abspath(args.split_file)
    else:
        env_candidates = cache.manifest.get("source_cache", {}).get(
            "environments")
        env_names = splits.infer_env_names(cache.dataset, cache.meta,
                                           env_candidates)
        split_spec = splits.build_shared_split_spec(
            cache.dataset, cache.meta, env_names=env_names,
            holdout_fraction=cache.manifest.get("config", {}).get(
                "holdout_fraction", 0.2), trial_seed=args.seed)
        split_file = os.path.join(args.out_dir, "split_spec.json")
        splits.save_split_spec(split_file, split_spec)
    ref_file = args.reference_file
    if ref_file is None:
        sr = cache.manifest.get("static_references") or {}
        rf = sr.get("reference_file")
        if rf:
            cand = os.path.join(cache.cache_dir, rf)
            if os.path.exists(cand):
                ref_file = cand
    reference = refs_by_sample = ref_by_subject = None
    refs_meta = None
    binding_report = None
    if ref_file:
        reference, refs_by_sample, ref_by_subject, refs, binding_report = \
            _reference_inputs(ref_file, cache,
                              mapping_path=args.reference_mapping_file)
        refs_meta = {
            "file": os.path.abspath(ref_file),
            "n_references": len(refs),
            "subjects": sorted(set(str(r.get("subject")) for r in refs)),
            "valid_references": int(sum(1 for r in refs if r.get("valid"))),
            "checked_mapping": {
                k: binding_report.get(k) for k in (
                    "mapping_version", "mapping_status",
                    "checked_non_overlap", "mapping_valid", "error",
                    "mapping_path", "n_samples", "n_mapped",
                    "n_missing_reference", "n_overlap_excluded",
                    "n_unverifiable")
                if k in binding_report},
            "binding_report": binding_report,
        }
        if not binding_report.get("mapping_valid", False):
            print("WARNING: reference checked mapping unusable; all samples "
                  f"marked missing_reference: {binding_report.get('error')}")
    region_mask = None
    if args.region_mask_file:
        z = np.load(args.region_mask_file, allow_pickle=True)
        key = "region_mask" if "region_mask" in z.files else "mask"
        region_mask = np.asarray(z[key], dtype=bool)
    elif args.region_name is not None:
        rnames = list(cache.sensor.get("region_names", []))
        if args.region_name not in rnames:
            raise SystemExit(f"Unknown region_name {args.region_name}; "
                             f"available {rnames}")
        region_mask = np.asarray(cache.sensor["region_masks"])[
            rnames.index(args.region_name)]
    protocol = {
        "reference_file": ref_file,
        "reference_meta": refs_meta,
        "setting": SR.SETTING_WITH_TARGET_REFERENCE if refs_meta and
        refs_meta.get("subjects") else SR.SETTING_DIRECT_LOSO,
        "reference_binding": {
            k: binding_report.get(k) for k in (
                "mapping_version", "mapping_status", "checked_non_overlap",
                "mapping_valid", "error", "n_samples", "n_mapped",
                "n_missing_reference", "n_overlap_excluded",
                "n_unverifiable")
            if k in (binding_report or {})} if binding_report else None,
        "note": "references bind strictly by (subject, wear_condition) through "
                "the checked non-overlap mapping; missing_reference/"
                "not_applicable objects are recorded, not zero-filled; "
                "source-domain LOSO excludes target reference except "
                "separately flagged with-static-reference setting",
    }
    fold_ids = args.folds
    if fold_ids != ["all"]:
        fold_ids = [int(x) for x in fold_ids]
    res = RA.run_reference_object_analysis(
        cache, args.component, args.out_dir, split_spec,
        split_file=split_file, reference=reference,
        references_by_sample=refs_by_sample,
        reference_by_subject=ref_by_subject, region_mask=region_mask,
        region_name=args.region_name, fold_ids=fold_ids,
        reference_records=(refs if ref_file else None),
        probe_families=args.probe_families, probe_steps=args.probe_steps,
        probe_lr=args.probe_lr, hidden=args.hidden, seed=args.seed,
        device=args.device, latent_dim=args.latent_dim,
        lowdim_encoder=args.lowdim_encoder, epochs=args.epochs,
        max_steps=args.max_steps, batch_size=args.batch_size, lr=args.lr,
        max_train=args.max_train, max_val=args.max_val,
        max_test=args.max_test,
        run_encoder_analysis=not args.no_encoder_analysis,
        shared_split_id=split_spec["hash"], reference_protocol=protocol)
    mp = os.path.join(args.out_dir, "manifest.json")
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    man["reference_protocol"] = protocol
    man["region_name"] = args.region_name
    with open(mp, "w", encoding="utf-8") as f:
        json.dump(man, f, ensure_ascii=False, indent=2,
                  default=SR._json_default)
    print(f"Stage-1 reference-object analysis -> {args.out_dir}: "
          f"physical={man['counts']['physical_recovery']} "
          f"readout={man['counts']['readout']} "
          f"combo={man['counts']['combination_increments']} "
          f"recovery={man['counts']['recovery']}")
    absent = [k for k, v in man["object_status"].items() if not v["present"]]
    if absent:
        print(f"  explicitly marked absent/missing objects: {absent}")


if __name__ == "__main__":
    main()
