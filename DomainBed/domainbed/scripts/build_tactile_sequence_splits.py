#!/usr/bin/env python3
"""Build new instance-level LOSO split specs for complete-sequence caches."""
from __future__ import annotations

import argparse
import json
import os

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS


def _records_from_cache(cache: SD.SequenceCache):
    recs = []
    for i in range(len(cache)):
        m = cache.metadata(i)
        if not m:
            m = {}
        rec = {
            "instance_id": m.get("instance_id",
                                  str(cache.meta["instance_id"][i])),
            "split_group": m.get("split_group",
                                 str(cache.meta["split_group"][i])),
            "subject": m.get("subject", str(cache.meta["subject"][i])),
            "label": int(m.get("label", cache.meta["y"][i])),
            "class_name": m.get("class_name",
                                str(cache.meta["class_name"][i])),
            "class_key": m.get("class_key", str(cache.meta["class_key"][i])),
        }
        for f in ("registration_schema", "recording_id", "wear_condition",
                  "session", "trial", "wear_condition_separately_recorded",
                  "wear_condition_convention", "wear_condition_basis",
                  "recording_id_basis", "session_basis", "trial_basis"):
            if f in m:
                rec[f] = m[f]
            elif f in cache.meta:
                rec[f] = str(cache.meta[f][i])
        rec.setdefault("registration_schema", SPECS.REGISTRATION_SCHEMA)
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--cache_root", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--cache_T", type=int, default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--task_cards_dir", default=None)
    ap.add_argument("--include_self_session_folds", action="store_true",
                    default=True)
    args = ap.parse_args()
    out_dir = args.out_dir or os.path.join(args.project_root, "experiments",
                                           "full_sequence_har", "splits")
    os.makedirs(out_dir, exist_ok=True)
    outputs = {}
    for ds in args.datasets:
        cache_dir = os.path.join(args.cache_root, f"T{args.cache_T}", ds)
        cache = SD.SequenceCache(cache_dir)
        records = _records_from_cache(cache)
        card_path = SPECS.task_card_path(
            ds, args.project_root, args.task_cards_dir)
        spec = SS.build_sequence_split_spec(
            ds, records, task_card_path=card_path,
            project_root=args.project_root, seed=args.seed,
            val_fraction=args.val_fraction,
            protocol="leave_one_subject_out")
        spec["cache_dir"] = cache_dir
        spec["cache_manifest_sha256"] = cache.manifest.get("manifest_sha256")
        spec["instance_metadata_file"] = cache.instance_manifest_path
        spec = SS.save_sequence_split_spec(
            os.path.join(out_dir, f"{ds}_split.json"), spec)
        val = SS.validate_sequence_split_spec(spec, records=records)
        binding = SS.validate_split_against_cache(spec, cache)
        outputs[ds] = {
            "split_file": os.path.join(out_dir, f"{ds}_split.json"),
            "split_hash": spec["split_hash"],
            "valid": val["valid"],
            "strict_binding_valid": binding["valid"],
            "cache_manifest_sha256": binding["cache_manifest_sha256"],
            "n_folds": len(spec["folds"]),
            "task_version": spec["task_version"],
            "task_card_sha256": spec["task_card_sha256"],
            "summary": val["folds"],
        }
        if ds == "TactileSelfAction" and args.include_self_session_folds:
            sspec = SS.build_sequence_split_spec(
                ds, records, task_card_path=card_path,
                project_root=args.project_root, seed=args.seed,
                val_fraction=args.val_fraction, protocol="session_fold")
            sspec["cache_dir"] = cache_dir
            sspec["cache_manifest_sha256"] = cache.manifest.get(
                "manifest_sha256")
            sspec["instance_metadata_file"] = cache.instance_manifest_path
            sspec = SS.save_sequence_split_spec(
                os.path.join(out_dir, f"{ds}_session_folds_split.json"),
                sspec)
            sval = SS.validate_sequence_split_spec(sspec, records=records)
            sbinding = SS.validate_split_against_cache(sspec, cache)
            outputs[ds]["session_folds_split_file"] = os.path.join(
                out_dir, f"{ds}_session_folds_split.json")
            outputs[ds]["session_folds_split_hash"] = sspec["split_hash"]
            outputs[ds]["session_folds_valid"] = sval["valid"]
            outputs[ds]["session_folds_strict_binding_valid"] = \
                sbinding["valid"]
        print(json.dumps({k: v for k, v in outputs[ds].items()
                          if k != "summary"}, ensure_ascii=False, indent=2),
              flush=True)
    SS.write_split_summary_csv(
        os.path.join(out_dir, "split_summary.csv"),
        [SS.load_sequence_split_spec(
            os.path.join(out_dir, f"{ds}_split.json"), verify=True)
         for ds in args.datasets])
    SD._write_json(os.path.join(out_dir, "split_index.json"), {
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "split_schema": SS.SPLIT_SCHEMA,
        "split_version": SS.SPLIT_VERSION,
        "cache_root": args.cache_root,
        "cache_T": args.cache_T,
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "datasets": outputs,
    })
    print("done")


if __name__ == "__main__":
    main()
