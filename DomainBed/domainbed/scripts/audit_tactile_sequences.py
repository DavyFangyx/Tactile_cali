#!/usr/bin/env python3
"""Generate machine-readable task cards and Chinese complete-instance audit."""
from __future__ import annotations

import argparse
import json
import os
import sys

from domainbed import tactile_sequence_audit as AUD
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--no_native_load", action="store_true",
                    help="skip loading native arrays (records/index stats only)")
    ap.add_argument("--target_T", type=int, default=SPECS.DEFAULT_TARGET_T)
    args = ap.parse_args()
    audits = AUD.run_audit(
        project_root=args.project_root, out_dir=args.out_dir,
        datasets=args.datasets, load_native=not args.no_native_load,
        write=True, target_T=args.target_T)
    for ds, a in audits.items():
        nat = a.get("native") or {}
        dur = nat.get("durations_sec") or {}
        nn = nat.get("N_native") or {}
        print(json.dumps({
            "dataset": ds,
            "n_included": a["n_instances"],
            "n_subjects": a["n_subjects"],
            "n_excluded": a["excluded_total"],
            "pending_audit_instances": a["pending_audit_instance_count"],
            "duration_median_sec": dur.get("median"),
            "N_native_median": nn.get("median"),
            "task_card": a["task_card_path"],
        }, ensure_ascii=False))


if __name__ == "__main__":
    main()
