#!/usr/bin/env python3
"""Backfill per-protocol native recovery metadata for Stage-2 formal results.

For every Stage-2 protocol result JSON, recomputes
``native_recovery_protocol_support`` and ``native_recovery_common_support``
from the frozen adapted cache's native pairing index and the protocol/common
instance ids recorded in the result.  This is a deterministic re-derivation
from existing files (no model refitting, no fabricated values) and is
idempotent.  It exists because an early runner revision wrote an empty
``native_pairing_index.json`` (all ``missing_record``); the cache index and
runner are fixed and newly written results are already correct.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_DOMAINBED_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if _DOMAINBED_ROOT not in sys.path:
    sys.path.insert(0, _DOMAINBED_ROOT)

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_stage1_stage2_formal as F


def _unique(ids):
    out = []
    for x in ids:
        s = str(x)
        if s not in out:
            out.append(s)
    return out


def backfill_file(path, cache):
    res = F._read_json(path)
    if res.get("stage") != "stage2":
        return {"file": path, "skipped": "not_stage2", "n_changed": 0}
    psum = res.get("protocol_summary") or {}
    splits = psum.get("splits") or {}
    protocol_ids = _unique(
        iid for side in ("train", "val", "test")
        for iid in (splits.get(side) or {}).get("instance_ids", []))
    n_changed = 0
    details = {}
    for pid, pr in (res.get("pairings") or {}).items():
        if not isinstance(pr, dict) or "branches" not in pr:
            continue
        old_proto = pr.get("native_recovery_protocol_support") or {}
        new_proto = cache.native_recovery_for_protocol(pid, protocol_ids)
        old_counts = old_proto.get("status_counts") or {}
        needs = ("native_recovery_protocol_support" not in pr) or (
            bool(old_counts) and
            set(old_counts.keys()) == {"missing_record"})
        if needs:
            pr["native_recovery_protocol_support"] = new_proto
            n_changed += 1
        cs = (pr.get("protocol_common_support") or {}).get(
            "common_instance_ids_by_side") or {}
        common = _unique(
            iid for side in ("train", "val", "test")
            for iid in cs.get(side, []))
        new_common = (cache.native_recovery_for_protocol(pid, common)
                      if common else None)
        old_common = pr.get("native_recovery_common_support") or {}
        old_c_counts = old_common.get("status_counts") or {}
        needs_c = ("native_recovery_common_support" not in pr) or (
            bool(old_c_counts) and
            set(old_c_counts.keys()) == {"missing_record"})
        if needs_c:
            pr["native_recovery_common_support"] = new_common
            if not needs:
                n_changed += 1
        details[pid] = {
            "protocol_status_counts": new_proto.get("status_counts"),
            "protocol_recovery_passed_counts": new_proto.get(
                "recovery_passed_counts"),
            "common_status_counts": (None if new_common is None else
                                     new_common.get("status_counts")),
            "common_recovery_passed_counts": (
                None if new_common is None else
                new_common.get("recovery_passed_counts")),
        }
    if n_changed:
        F._write_json(path, res)
    return {"file": path, "skipped": None, "n_changed": n_changed,
            "pairings": details}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project_root", default=None)
    ap.add_argument("--stage2_root", default=None)
    ap.add_argument("--cache_root", default=None)
    ap.add_argument("--datasets", nargs="+", default=[
        "TactileSelfAction", "TactileUnderPressureAction",
        "TactileMovePortAction"])
    args = ap.parse_args()
    root = os.path.abspath(args.project_root or SD.DEFAULT_PROJECT_ROOT)
    stage2_root = args.stage2_root or os.path.join(
        root, "experiments", "full_sequence_har",
        "stage2_decoupling_formal")
    if not os.path.isabs(stage2_root):
        stage2_root = os.path.join(root, stage2_root)
    cache_root = args.cache_root or os.path.join(
        root, "experiments", "full_sequence_har", "stage1_axis_formal",
        "adapted_cache")
    if not os.path.isabs(cache_root):
        cache_root = os.path.join(root, cache_root)
    summary = {"n_files": 0, "n_changed_files": 0, "n_changed_pairings": 0,
               "errors": [], "files": []}
    for ds in args.datasets:
        cache_dir = os.path.join(cache_root, ds)
        cache = F.AdaptedCache(cache_dir, load_arrays=False)
        for dp, dn, fn in os.walk(os.path.join(stage2_root, ds)):
            if os.path.basename(dp) != "protocols":
                continue
            for name in sorted(fn):
                if not name.endswith(".json"):
                    continue
                path = os.path.join(dp, name)
                summary["n_files"] += 1
                try:
                    rec = backfill_file(path, cache)
                    if rec.get("n_changed"):
                        summary["n_changed_files"] += 1
                        summary["n_changed_pairings"] += rec["n_changed"]
                    summary["files"].append({
                        "file": path, "n_changed": rec.get("n_changed"),
                        "skipped": rec.get("skipped")})
                except Exception as exc:
                    summary["errors"].append(
                        f"{path}: {type(exc).__name__}: {exc}")
    summary["files"] = summary["files"][:200]
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
