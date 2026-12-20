#!/usr/bin/env python3
"""CLI for the information-space display and field-relation analysis layer.

Examples (see z_notes/实验文档/03_信息空间分析与实验评价.md):

  cd DomainBed
  PY=${PYTHON:-python}
  PYTHONPATH=. "$PY" -m domainbed.scripts.analyze_information_structure \
    --components_dir ../data/domainbed_tactile_components_full/\
TactileUnderPressureAction_components \
    --encoder_dir path/to/pretrained_encoders \
    --split_file path/to/shared_split.json \
    --folds 0 \
    --components field.full load.total load.region dist.relative dist.cop \
                 time.contact_duration_foot \
    --reference_component field.full --task_target action \
    --attributes subject weight_kg static_scale_s window_mean_total_load \
    --scopes source_val cross_test \
    --cluster_k 5 --sensitivity_k 3 10 --pca_variance 0.95 \
    --n_init 50 --max_iter 300 --tol 1e-4 --seed 0 \
    --out_dir ../experiments/information_structure/underpressure/fold0
"""
from __future__ import annotations

import argparse
import os
import sys

from domainbed import information_structure as IS


def build_parser():
    ap = argparse.ArgumentParser(
        description="Information-space PCA display and bidirectional "
                    "information-proportion relation analysis (read-only "
                    "analysis layer over frozen tactile component encoders).")
    ap.add_argument("--components_dir", required=True,
                    help="Prepared component cache dir")
    ap.add_argument("--data_dir", default=None,
                    help="Parent dir with <Dataset>_components (alternative "
                         "to --components_dir)")
    ap.add_argument("--dataset", default=None,
                    help="Dataset name when using --data_dir")
    ap.add_argument("--encoder_dir", default=None,
                    help="Per-fold pretrained encoder root "
                         "(default <components_dir>/pretrained_encoders); "
                         "valid per-fold checkpoints required, no random "
                         "fallback")
    ap.add_argument("--split_file", default=None,
                    help="Shared split spec JSON; otherwise generated from "
                         "cache meta and saved in out_dir")
    ap.add_argument("--folds", nargs="+", default=["0"],
                    help="Outer fold ids or 'all'")
    ap.add_argument("--components", nargs="+", default=None,
                    help="Component ids to encode/quantize")
    ap.add_argument("--reference_component", default="field.full",
                    help="Component whose frozen encoder output Z_full is "
                         "the common coordinate basis of the overall PCA "
                         "display (default field.full)")
    ap.add_argument("--task_target", default="action",
                    help="Fixed task target alias; first version supports "
                         "action -> task.action")
    ap.add_argument("--attributes", nargs="*", default=[
        "subject", "weight_kg", "static_scale_s",
        "window_mean_total_load"],
        help="Optional attributes (missing static attributes are skipped "
             "with explicit reason; subject/identity is required and added "
             "if omitted)")
    ap.add_argument("--scopes", nargs="+",
                    default=["source_val", "cross_test"],
                    help="Evaluation scopes (source_val primary, cross_test "
                         "listed separately)")
    ap.add_argument("--cluster_k", type=int, default=5,
                    help="Main KMeans cluster count")
    ap.add_argument("--sensitivity_k", nargs="*", type=int, default=[3, 10],
                    help="Sensitivity KMeans cluster counts (complete "
                         "separate outputs; never used to pick best by "
                         "attribute association)")
    ap.add_argument("--pca_variance", type=float, default=0.95,
                    help="Cumulative variance threshold for d95 (>=)")
    ap.add_argument("--n_init", type=int, default=50)
    ap.add_argument("--max_iter", type=int, default=300)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--latent_dim", type=int, default=32,
                    help="Latent dim expected by frozen encoders")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_display_points", type=int, default=5000,
                    help="Display-only deterministic subsample cap "
                         "(random_state=seed)")
    ap.add_argument("--reference_file", default=None,
                    help="Optional static reference bundle JSON/NPZ prefix")
    ap.add_argument("--reference_mapping_file", default=None,
                    help="Optional checked non-overlap reference mapping "
                         "JSON (defaults to cache static_reference_mapping)"
                    )
    ap.add_argument("--existing_analysis_dir", default=None,
                    help="Optional existing Stage-1 analyze_components or "
                         "reference-object output directory to link "
                         "readout/recovery/combination artifacts")
    ap.add_argument("--stage2_dir", default=None,
                    help="Optional existing Stage-2 before/after comparison "
                         "output directory (with manifest.json, treated_cache"
                         " and per-fold encoders_before/encoders_after); "
                         "when omitted before_after_relations.csv is marked "
                         "not_supplied")
    ap.add_argument("--max_edges_per_target", type=int, default=3,
                    help="Minimal relation graph drawing crop: at most this "
                         "many positive-C statistical source edges per "
                         "target (full CSV always retained)")
    ap.add_argument("--pca_label_regions", choices=["on", "off"],
                    default="on",
                    help="Draw PCA base-label region backgrounds with "
                         "dashed boundaries and overlays (default "
                         "on); regions are fitted on source-train "
                         "display-plane PC1/PC2 points only and are "
                         "descriptive display only")
    ap.add_argument("--disable_pca_label_regions", "--no_pca_label_regions",
                    dest="disable_pca_label_regions", action="store_true",
                    help="Explicit switch to disable PCA label-region "
                         "figures/consistency outputs (same as "
                         "--pca_label_regions off)")
    ap.add_argument("--pca_region_base_labels", nargs="+",
                    default=["task.action", "attribute.subject"],
                    help="Base label nodes for PCA region backgrounds; "
                         "task.action is always included/required, "
                         "attribute.subject is optional")
    ap.add_argument("--pca_region_overlays", nargs="*", default=None,
                    help="Optional derived node ids overlaid on the common "
                         "full-field PCA label-region background; default "
                         "auto = resolved attributes plus primary latent "
                         "component cluster nodes")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    components_dir = args.components_dir
    if not components_dir and args.data_dir and args.dataset:
        components_dir = os.path.join(
            args.data_dir, f"{args.dataset}_components")
    if not components_dir:
        ap.error("--components_dir (or --data_dir with --dataset) is required")
    res = IS.analyze_information_structure(
        components_dir=components_dir,
        encoder_dir=args.encoder_dir,
        split_file=args.split_file,
        folds=args.folds,
        components=args.components,
        reference_component=args.reference_component,
        task_target=args.task_target,
        attributes=args.attributes,
        scopes=args.scopes,
        cluster_k=args.cluster_k,
        sensitivity_k=args.sensitivity_k,
        pca_variance=args.pca_variance,
        n_init=args.n_init,
        max_iter=args.max_iter,
        tol=args.tol,
        seed=args.seed,
        out_dir=args.out_dir,
        latent_dim=args.latent_dim,
        device=args.device,
        max_display_points=args.max_display_points,
        reference_file=args.reference_file,
        reference_mapping_file=args.reference_mapping_file,
        existing_analysis_dir=args.existing_analysis_dir,
        stage2_dir=args.stage2_dir,
        max_edges_per_target=args.max_edges_per_target,
        pca_label_regions=(args.pca_label_regions != "off" and
                           not args.disable_pca_label_regions),
        pca_region_base_labels=args.pca_region_base_labels,
        pca_region_overlays=args.pca_region_overlays,
    )
    c = res["counts"]
    print(f"Information-structure analysis -> {res['out_dir']}: "
          f"nodes={c['nodes']} pair_relations={c['pair_relations']} "
          f"task_anchor={c['task_anchor_relations']} "
          f"state_relations={c['state_relations']} "
          f"composition={c['cluster_task_composition']} "
          f"figures={c['figures']} skipped_figures="
          f"{c['figures_skipped']} before_after="
          f"{c['before_after_relations']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
