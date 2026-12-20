#!/usr/bin/env python3
"""Run one of seven explicit pipeline steps with two output directories.

Example (run each step separately after reviewing the preceding outputs)::

    python RGB_Process/run_pipeline.py S14 inspect --artifacts-dir 3_Result/processed/dataset_builds/example
    python RGB_Process/run_pipeline.py S14 prepare --artifacts-dir 3_Result/processed/dataset_builds/example --frame-count 24 --gpu-ids 1,4
    python RGB_Process/run_pipeline.py S14 alignment --artifacts-dir 3_Result/processed/dataset_builds/example

Continue with process, validate, preflight and publish. The default clean dataset
is the sibling example_dataset; --dataset-dir can override it for the last two
steps. prepare writes candidates_evidence/AUTO_SELECTION.json without binding a
run. alignment binds that default, or an explicit --choice override. Underlying
entry points retain their source, selection, resume and no-overwrite checks.
prepare defaults to 24 preview frames at stride 4; processing steps default to
the complete reviewed interval at stride 1. An already bound run keeps its choice
when alignment is resumed without an explicit override.
"""

from __future__ import annotations

import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import argparse
from importlib import import_module
import math
from pathlib import Path


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parent.parent
STEPS = ("inspect", "prepare", "alignment", "process", "validate", "preflight", "publish")
PROCESSING = {"alignment", "process", "validate"}
PUBLISHING = {"preflight", "publish"}
SAMPLING = {"prepare", *PROCESSING}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", help="session/group/+/all")
    parser.add_argument("step", choices=STEPS, help="Execute exactly this step, then stop")
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--artifacts-dir", type=Path, required=True,
                        help="Task root below 3_Result/processed/dataset_builds")
    parser.add_argument("--dataset-dir", type=Path,
                        help="preflight/publish: fresh clean snapshot; default sibling <artifacts-name>_dataset")
    parser.add_argument("--choice", help="alignment: override automatic DATE=candidate[,DATE=candidate] selection")
    parser.add_argument("--representative", action="append", metavar="DATE=SESSION")
    parser.add_argument("--date-config", action="append", metavar="DATE=JSON")
    parser.add_argument("--visual-frame", type=int)
    parser.add_argument("--frame-count", type=int, help="prepare default 24; processing default full interval")
    parser.add_argument("--stride", type=int, help="prepare default 4; processing default 1")
    parser.add_argument("--fps", type=float)
    shifts = parser.add_mutually_exclusive_group()
    shifts.add_argument("--time-shift", "--mocap-time-shift", dest="time_shift", type=float,
                        help="prepare: candidate shift; alignment/process/validate: assert the bound shift")
    shifts.add_argument("--time-shifts", type=float, nargs="+", help="prepare: compare multiple time shifts")
    parser.add_argument("--gpu-ids", help="prepare/process: physical GPU IDs or auto")
    parser.add_argument("--max-gpus", type=int)
    parser.add_argument("--batch-size", type=int, help="process: marker repair ROI batch size")
    parser.add_argument("--auto-sample-count", type=int, help="prepare: independent scoring frames per date; backend default 8")
    parser.add_argument("--sam-model-dir", help="prepare/process: SAM model input directory")
    parser.add_argument("--sam-checkpoint", help="prepare/process: SAM checkpoint input")
    parser.add_argument("--resume", action="store_true", help="alignment/process/validate: resume the same run")
    parser.add_argument("--rgb", choices=("raw", "repaired"), help="preflight/publish: default repaired")
    parser.add_argument("--modalities", choices=("full", "rgb"), default="full",
                        help="full requires vision and pressure; rgb is an explicit limited build")
    parser.add_argument("--quality-root", type=Path, help="Frozen historical quality input; default local tactile_pipeline/data/quality_rows")
    parser.add_argument("--anchors-path", type=Path, help="Default migrated frozen pressure anchors")
    parser.add_argument("--raw-manifest", type=Path, help="Optional historical source/advisory evidence; default local tactile_pipeline/inputs/raw_manifest.csv")
    return parser


def validate_options(args: argparse.Namespace) -> None:
    allowed = {
        "dataset_dir": PUBLISHING, "rgb": PUBLISHING,
        **{key: {"inspect", "prepare"} for key in ("quality_root", "anchors_path", "raw_manifest")},
        "choice": {"alignment"}, "representative": {"inspect", "prepare"},
        "date_config": {"prepare"}, "time_shifts": {"prepare"},
        "gpu_ids": {"prepare", "process"}, "max_gpus": {"prepare", "process"},
        "batch_size": {"process"}, "auto_sample_count": {"prepare"},
        "sam_model_dir": {"prepare", "process"}, "sam_checkpoint": {"prepare", "process"},
        "resume": {*PROCESSING, "prepare"},
        **{key: SAMPLING for key in ("visual_frame", "frame_count", "stride", "fps", "time_shift")},
    }
    for name, steps in allowed.items():
        value = getattr(args, name, None)
        if value is not None and value is not False and args.step not in steps:
            raise ValueError(f"--{name.replace('_', '-')} is only valid for {', '.join(sorted(steps))}")
    for name in ("frame_count", "stride", "fps", "batch_size"):
        value = getattr(args, name)
        if value is not None and (value <= 0 or not math.isfinite(value)):
            raise ValueError(f"--{name.replace('_', '-')} must be positive and finite")
    if args.visual_frame is not None and args.visual_frame < 0:
        raise ValueError("--visual-frame must be non-negative")
    if args.max_gpus is not None and not 1 <= args.max_gpus <= 4:
        raise ValueError("--max-gpus must be in [1, 4]")
    if args.auto_sample_count is not None and args.auto_sample_count < 4:
        raise ValueError("--auto-sample-count must be at least 4")
    if any(not math.isfinite(value) for value in (args.time_shifts or []) +
           ([] if args.time_shift is None else [args.time_shift])):
        raise ValueError("Time shifts must be finite")
    if args.choice is not None and not args.choice.strip():
        raise ValueError("--choice must not be empty")


def overlaps(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    """Validate output locations before importing or invoking any backend."""
    root = args.project_root.resolve()
    if not root.is_dir():
        raise ValueError(f"--project-root does not exist: {root}")
    builds = (root / "3_Result/processed/dataset_builds").resolve()
    artifacts_entry = root / args.artifacts_dir
    artifacts = artifacts_entry.resolve()
    from Data_Process.common.storage import validate_output_path
    validate_output_path(artifacts_entry, root, explicit=True)
    if artifacts == builds:
        raise ValueError("Artifact root must be a new named build, not dataset_builds itself")
    dataset_entry = root / args.dataset_dir if args.dataset_dir is not None else artifacts.with_name(artifacts.name + "_dataset")
    dataset = validate_output_path(dataset_entry, root, explicit=args.dataset_dir is not None)
    if overlaps(artifacts, dataset):
        raise ValueError("Artifact and dataset directories must not overlap")
    if (artifacts_entry.is_symlink() and not artifacts_entry.exists()) or (artifacts.exists() and not artifacts.is_dir()):
        raise ValueError(f"Artifact directory is not a usable directory: {artifacts_entry}")
    paths = {"root": root, "artifacts": artifacts, "dataset": dataset}
    for name in ("inputs", "candidates", "candidates_fit", "candidates_evidence", "run", "publish_dryrun", "publish_final"):
        entry = artifacts / name
        path = entry.resolve()
        if entry.is_symlink() or not path.is_relative_to(artifacts):
            raise ValueError(f"Fixed artifact subdirectory must not be redirected: {entry}")
        if path.exists() and not path.is_dir():
            raise ValueError(f"Artifact subdirectory is not a directory: {path}")
        paths[name] = path
    fresh = {"inspect": ("inputs",), "prepare": ("candidates", "candidates_fit", "candidates_evidence"),
             "preflight": ("publish_dryrun",), "publish": ("publish_final",)}
    for name in (() if args.step == "prepare" and args.resume else fresh.get(args.step, ())):
        if paths[name].exists():
            raise ValueError(f"Output already exists; use a new --artifacts-dir: {paths[name]}")
    if args.step in PUBLISHING and (dataset_entry.exists() or dataset_entry.is_symlink()):
        raise ValueError(f"Dataset already exists: {dataset_entry}")
    if args.step == "prepare" and args.resume and not (paths["candidates_evidence"] / "REVIEW_MANIFEST.json").is_file():
        raise ValueError("prepare --resume requires completed candidate previews; partial raw fitting needs a new artifacts root")
    return paths


def command(args: argparse.Namespace, paths: dict[str, Path]) -> tuple[str, list[str]]:
    """Map one top-level step to exactly one existing CLI call."""
    common = ["--project-root", str(paths["root"])]
    if args.step in {"inspect", "prepare"}:
        output = "inputs" if args.step == "inspect" else "candidates"
        module = "Data_Process.vision.alignment_review"
        argv = [args.target, "--step", args.step, *common, "--review-dir", str(paths[output])]
        if args.step == "prepare":
            argv.append("--auto-select")
    elif args.step in PROCESSING:
        module = "Data_Process.pipeline.runner"
        argv = [args.target, "all" if args.step == "process" else args.step,
                *common, "--run-dir", str(paths["run"])]
        if args.step == "alignment" and (args.choice is not None or not (paths["run"] / "alignment_selection.json").is_file()):
            argv += ["--alignment-review", str(paths["candidates_evidence"])]
            if args.choice is not None:
                argv += ["--alignment-choice", args.choice]
        argv += ["--modalities", getattr(args, "modalities", "full")]
        if args.resume:
            argv.append("--resume")
    else:
        module = "Data_Process.pipeline.publish"
        evidence = "publish_dryrun" if args.step == "preflight" else "publish_final"
        argv = ["--target", args.target, *common, "--run-dir", str(paths["run"]),
                "--snapshot-dir", str(paths["dataset"]), "--evidence-dir", str(paths[evidence]),
                "--rgb", args.rgb or "repaired"]
        argv += ["--modalities", getattr(args, "modalities", "full")]
        if args.step == "preflight":
            argv.append("--dry-run")
    for name in ("representative", "date_config", "visual_frame", "frame_count", "stride", "fps",
                 "gpu_ids", "max_gpus", "batch_size", "auto_sample_count", "sam_model_dir", "sam_checkpoint"):
        value = getattr(args, name)
        if value is None and args.step == "prepare":
            value = {"frame_count": 24, "stride": 4}.get(name)
        if value is not None:
            for item in value if isinstance(value, list) else [value]:
                argv += ["--" + name.replace("_", "-"), str(item)]
    if args.time_shift is not None:
        argv += ["--time-shifts" if args.step == "prepare" else "--mocap-time-shift", str(args.time_shift)]
    elif args.time_shifts is not None:
        argv += ["--time-shifts", *map(str, args.time_shifts)]
    return module, argv


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_options(args)
        paths = resolve_paths(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    module, forwarded = command(args, paths)
    print(f"[pipeline] step={args.step} artifacts={paths['artifacts']} dataset={paths['dataset']}", flush=True)
    from Data_Process.common.storage import output_scope, write_json_atomic, mark_artifact_root
    from Data_Process.pipeline.prepare import source_inventory, freeze_pressure_inputs, verify_frozen_inputs
    from Data_Process.pressure.processing import CONFIG_ROOT
    with output_scope(paths["root"], (paths["artifacts"], paths["dataset"])):
        mark_artifact_root(paths["artifacts"], paths["root"])
        if args.step in {"inspect", "prepare"}:
            quality = args.quality_root or paths["root"] / "tactile_pipeline/data/quality_rows"
            anchors = args.anchors_path or CONFIG_ROOT / "calibration_anchors.json"
            historical_manifest = paths["root"] / "tactile_pipeline/inputs/raw_manifest.csv"
            raw_manifest = args.raw_manifest or (historical_manifest if historical_manifest.is_file() else None)
            inventory = source_inventory(paths["root"], args.target, quality_root=quality,
                                         anchors_path=anchors, raw_manifest_path=raw_manifest)
            if args.step == "prepare":
                freeze_pressure_inputs(paths["artifacts"], inventory, requested_modalities=args.modalities)
        elif args.modalities == "full":
            frozen = verify_frozen_inputs(paths["artifacts"] / "pressure_inputs")
            if frozen["requested_modalities"] != args.modalities:
                raise ValueError("Requested modalities differ from frozen inputs")
        if args.step == "prepare" and args.resume:
            from Data_Process.vision.alignment_auto import infer_selection
            infer_selection(paths["root"], paths["candidates_evidence"], gpu_ids=args.gpu_ids or "auto",
                            sample_count=args.auto_sample_count or 8,
                            model_dir=args.sam_model_dir, checkpoint=args.sam_checkpoint)
            return 0
        try:
            result = import_module(module).main(forwarded)
        finally:
            if args.step == "inspect":
                import json
                report_path = paths["inputs"] / "INPUT_REPORT.json"
                if report_path.is_file():
                    combined = json.loads(report_path.read_text())
                    pressure_by_session = {p["session_id"]:p for p in inventory["sessions"]}
                    for entry in combined["sessions"]:
                        entry["pressure"] = pressure_by_session.get(entry["session"])
                    combined["pressure_counts"] = inventory["counts"]
                    combined["requested_modalities"] = args.modalities
                    write_json_atomic(report_path, combined)
        return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
