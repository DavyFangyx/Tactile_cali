#!/usr/bin/env python3
"""Build complete-sequence fixed-T caches and instance metadata manifests.

New output root defaults to ``data/domainbed_tactile_full_sequence``; old
0.5 s window caches are never read or overwritten.
"""
from __future__ import annotations

import argparse
import json
import os

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--out_dir", default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--Ts", nargs="+", type=int,
                    default=[SPECS.DEFAULT_TARGET_T],
                    help="fixed target lengths, e.g. 512 1024 2048")
    ap.add_argument("--max_instances", type=int, default=None,
                    help="optional deterministic class-round-robin subset")
    ap.add_argument("--instance_ids", nargs="+", default=None)
    ap.add_argument("--task_cards_dir", default=None)
    ap.add_argument("--task_card_path", default=None)
    ap.add_argument("--no_roundtrip", action="store_true",
                    help="skip optional roundtrip resample diagnostic")
    ap.add_argument("--no_source_sha256", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    all_outputs = {}
    for ds in args.datasets:
        out = SD.write_sequence_caches(
            ds, out_dir=args.out_dir, target_Ts=args.Ts,
            project_root=args.project_root,
            task_cards_dir=args.task_cards_dir,
            task_card_path=args.task_card_path,
            max_instances=args.max_instances,
            instance_ids=args.instance_ids,
            compute_roundtrip=not args.no_roundtrip,
            compute_source_sha256=not args.no_source_sha256,
            overwrite=args.overwrite, verbose=args.verbose)
        all_outputs[ds] = {
            "instances_manifest": out["instances_manifest"],
            "caches": {
                str(T): {
                    "dir": v["dir"],
                    "manifest_path": v["manifest_path"],
                    "manifest_sha256": v["manifest"]["manifest_sha256"],
                    "n_instances": v["manifest"]["n_instances"],
                    "input_shape": v["manifest"]["input_shape"],
                } for T, v in out["caches"].items()
            },
        }
        print(json.dumps(all_outputs[ds], ensure_ascii=False, indent=2),
              flush=True)
    print("done:", json.dumps(
        {ds: sorted(v["caches"].keys()) for ds, v in all_outputs.items()}))


if __name__ == "__main__":
    main()
