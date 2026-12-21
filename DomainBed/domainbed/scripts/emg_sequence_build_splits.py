#!/usr/bin/env python3
"""Build and validate instance-level EMG complete-trial splits.

Creates:
  * EMGMovePortAction_split.json       (S1-S24, 24-fold LOSO primary)
  * EMGMovePortAction_s1_s17_split.json (S1-S17, 17-fold complete-four-class
                                         sensitivity)
Both are bound row-by-row to the complete-trial cache metadata and validated
for split-group leak-freedom, held-out-subject isolation, class coverage,
hash integrity, and label/tactile-label mapping.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_DOMAINBED = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _DOMAINBED not in sys.path:
    sys.path.insert(0, _DOMAINBED)

from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_specs as SPECS
from domainbed import emg_sequence_splits as SS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(
        SD.PROJECT_ROOT, "experiments", "emg_full_sequence_har_20261220"))
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_fraction", type=float, default=0.2)
    ap.add_argument("--task_card", default=None)
    args = ap.parse_args()
    out_dir = os.path.abspath(args.out_dir)
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(
        out_dir, "cache", f"{SPECS.DATASET}_T{SPECS.DEFAULT_TARGET_T}"))
    cache = SD.EmgSequenceCache(cache_dir)
    task_card_path = args.task_card or os.path.join(
        out_dir, "task_cards", f"{SPECS.DATASET}_task_card.json")
    with open(task_card_path, encoding="utf-8") as f:
        card = json.load(f)
    card_sha = SPECS.task_card_hash_of(card)
    split_dir = os.path.join(out_dir, "splits")
    os.makedirs(split_dir, exist_ok=True)
    specs = {}
    reports = {}
    for scope, fname in (("s1_s24", f"{SPECS.DATASET}_split.json"),
                         ("s1_s17",
                          f"{SPECS.DATASET}_s1_s17_split.json")):
        spec = SS.build_emg_split_spec(
            cache.instances, scope=scope, task_card=card,
            task_card_path=task_card_path, task_card_sha256=card_sha,
            seed=args.seed, val_fraction=args.val_fraction,
            group_key="split_group", cache_dir=cache_dir,
            cache_manifest_sha256=cache.manifest.get("manifest_sha256"),
            instance_metadata_file=cache.instance_manifest_path)
        path = os.path.join(split_dir, fname)
        SS.save_emg_split_spec(path, spec)
        # reload to verify hash serialization
        spec2 = SS.load_emg_split(path)
        rep = SS.validate_emg_split_spec(spec2, records=cache.instances,
                                         verify_hash=True)
        binding = SS.validate_split_against_cache(spec2, cache, verify_hash=True)
        if not rep["valid"]:
            raise ValueError(f"{scope} split validation failed: "
                             f"{rep['errors'][:10]}")
        specs[scope] = spec2
        reports[scope] = {
            "split_file": path,
            "split_hash": spec2["split_hash"],
            "n_folds": len(spec2["folds"]),
            "scope_subjects": spec2["scope_subjects"],
            "n_scope_instances": spec2["n_scope_instances"],
            "validation": rep,
            "cache_binding": binding,
        }
    SS.write_split_summary_csv(
        os.path.join(split_dir, "split_summary.csv"), specs)
    SD.write_json(os.path.join(split_dir, "split_validation_report.json"), {
        "schema": "emg_full_sequence_split_validation/v1",
        "dataset": SPECS.DATASET,
        "task_version": SPECS.TASK_VERSION,
        "task_card_sha256": card_sha,
        "cache_dir": cache_dir,
        "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
        "seed": int(args.seed),
        "val_fraction": float(args.val_fraction),
        "identity_readout_scope": "source_val",
        "identity_readout_scope_note": (
            "身份 S 读出/动作条件身份/身份条件动作在源验证集评价；跨人动作 "
            "Y 在外层测试受试者评价；测试受试者不参与编码器/探针/PCA/聚类/"
            "分箱/适配参数选择"),
        "scopes": reports,
    })
    SD.write_json(os.path.join(out_dir, "status",
                               "split_build_status.json"), {
        "status": "completed",
        "split_dir": split_dir,
        "splits": {k: {kk: vv for kk, vv in v.items()
                       if kk in ("split_file", "split_hash", "n_folds",
                                 "n_scope_instances")}
                   for k, v in reports.items()},
    })
    print(json.dumps({k: {
        "split_file": v["split_file"],
        "split_hash": v["split_hash"],
        "n_folds": v["n_folds"],
        "n_scope_instances": v["n_scope_instances"],
        "valid": v["validation"]["valid"],
    } for k, v in reports.items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
