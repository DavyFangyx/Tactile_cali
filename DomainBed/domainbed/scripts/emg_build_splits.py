#!/usr/bin/env python3
"""Build EMG shared split specs (six registered protocols) and validate leakage.

Outputs JSON split specs compatible with domainbed.lib.splits plus a
validation report.  Uses window_index_main.csv row order (cache row index).
"""
from __future__ import annotations

import argparse
import json
import os

from domainbed import emg_components as EC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window_index", default=str(EC.WINDOW_INDEX_MAIN))
    ap.add_argument("--splits_dir", default=str(EC.EMG_SPLITS_DIR))
    ap.add_argument("--out_dir", default=str(EC.RUN_DIR / "splits"))
    ap.add_argument("--report", default=str(
        EC.RUN_DIR / "splits" / "split_validation_report.json"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    specs = EC.build_emg_split_specs(
        window_index_path=args.window_index, splits_dir=args.splits_dir,
        out_dir=args.out_dir)
    rows = EC.load_window_index(args.window_index)
    arr = EC.window_index_arrays(rows)
    report = {
        "window_index": os.path.abspath(args.window_index),
        "n_windows": len(rows),
        "protocols": {},
        "files": {},
    }
    for name, spec in specs.items():
        rep = EC.validate_emg_split_spec(spec, arr)
        report["protocols"][name] = rep
        report["files"][name] = {
            "path": os.path.abspath(os.path.join(args.out_dir,
                                                 f"{name}.json")),
            "hash": spec["hash"],
            "n_folds": len(spec["folds"]),
            "protocol": spec["protocol"],
            "scope": spec.get("scope"),
        }
    with open(args.report, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("built splits:", ", ".join(
        f"{k}(folds={len(v['folds'])},hash={v['hash'][:10]})"
        for k, v in specs.items()))
    print("validation report ->", args.report)


if __name__ == "__main__":
    main()
