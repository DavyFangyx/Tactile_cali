#!/usr/bin/env python3
"""EMG Stage-2 component x treatment before/after comparison entry point."""
from __future__ import annotations

import argparse
import os

from domainbed import emg_components as EC
from domainbed import emg_stage2 as S2
from domainbed import emg_treatments as ET
from domainbed.lib import splits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components_dir", required=True)
    ap.add_argument("--component", required=True)
    ap.add_argument("--treatment", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--folds", nargs="+", default=["0"])
    ap.add_argument("--probe_families", nargs="+", default=["linear"],
                    choices=["linear", "mlp"])
    ap.add_argument("--probe_steps", type=int, default=100)
    ap.add_argument("--probe_lr", type=float, default=1e-2)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--latent_dim", type=int, default=32)
    ap.add_argument("--lowdim_encoder", choices=["mlp", "identity"],
                    default="mlp")
    ap.add_argument("--lowdim_hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--continuous_loss", choices=["huber", "mse", "l1"],
                    default="huber")
    ap.add_argument("--huber_delta", type=float, default=1.0)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--max_test", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cache = EC.EMGComponentCache(args.components_dir)
    dataset = cache.dataset
    os.makedirs(args.out_dir, exist_ok=True)
    tid = ET.normalize_treatment_id(args.treatment)
    if args.component not in cache.component_ids:
        raise KeyError(f"Component {args.component} not in cache")
    split_spec = splits.load_split_spec(args.split_file)
    split_file = os.path.abspath(args.split_file)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    if args.folds == ["all"]:
        fold_ids = [f["fold"] for f in split_spec["folds"]]
    else:
        fold_ids = [int(x) for x in args.folds]
    spec = cache.spec(args.component)
    st, reason = ET.applicability(args.component, tid)
    print(f"EMG stage2 {args.component} x {tid}: precheck status={st} "
          f"reason={reason}", flush=True)
    if st in ("not_applicable", "missing_reference"):
        manifest = S2._write_skipped_outputs(
            args.out_dir, dataset, args.component, tid, st, reason,
            split_spec, split_file, cache.cache_dir, fold_ids, spec)
        print(f"skipped EMG stage2 -> {args.out_dir} status={st}", flush=True)
        return
    treated_dir = os.path.join(args.out_dir, "treated_cache")
    gen = S2.generate_emg_treated_cache(
        cache, args.component, tid, treated_dir,
        shared_split_id=split_spec["hash"],
        reference_protocol={"setting": "direct_loso_no_target_reference",
                            "reference_subjects": None,
                            "note": "no external rest/MVC/fixed reference; "
                                    "reference treatments missing_reference"})
    print(f"treatment {tid} on {args.component}: status={gen['status']} "
          f"written={gen['written']} reason={gen['reason']}", flush=True)
    if not gen["written"]:
        S2._write_skipped_outputs(
            args.out_dir, dataset, args.component, tid, gen["status"],
            gen.get("reason"), split_spec, split_file, cache.cache_dir,
            fold_ids, spec)
        return
    treated_cache = EC.EMGComponentCache(treated_dir)
    manifest = S2.compare_before_after(
        cache, treated_cache, args.component, tid, split_spec, args.out_dir,
        split_file, args, fold_ids=fold_ids)
    print(f"Stage-2 comparison outputs -> {args.out_dir}: "
          f"results={manifest['counts']['results']} "
          f"restoration={manifest['counts']['restoration']} "
          f"status={manifest['status']}", flush=True)


if __name__ == "__main__":
    main()
