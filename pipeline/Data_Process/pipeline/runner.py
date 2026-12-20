"""Unified entry point for the four existing preprocessing pipelines."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from Data_Process.pipeline.validation import validate_stage_outputs
from Data_Process.vision.alignment_review import bind_selection, load_selection
from Data_Process.common.sources import file_sha256

from Data_Process.vision.human_segmentation.cli import main as human_main
from Data_Process.vision.marker_removal.cli import main as removal_main
from Data_Process.vision.marker_removal.config import DEFAULT_METHOD_ID, INPAINTING_BACKEND, METHOD_IDS
from Data_Process.vision.mocap_camera_alignment.sync import load_sync_marks, build_camera_image_timelines
from Data_Process.vision.mocap_camera_alignment.calibration import load_fixed_alignment_cameras
from Data_Process.vision.mocap_camera_alignment.cli import main as bvh_main
from Data_Process.vision.mocap_camera_alignment.marker_cli import main as marker_main
from Data_Process.vision.mocap_camera_alignment.spatial_transform import load_fixed_spatial_transform
from Data_Process.common.sources import (
    DEFAULT_PROJECT_ROOT,
    SessionIdentity,
    SessionSource,
    resolve_session_identity,
    resolve_session_source,
    resolve_target_sessions,
)


STAGES = ("check", "bvh", "markers", "masks", "removal", "alignment", "validate", "all", "pressure_native", "pressure_aligned")


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    project_root = Path(args.project_root).resolve()
    sources, blocked = preflight_sources(project_root, args.target, args.stage)
    print_preflight(sources, blocked)
    if blocked and not args.skip_incomplete:
        details = "; ".join(f"{session}: {reason}" for session, reason in blocked.items())
        raise SystemExit(f"Preflight failed for {len(blocked)} session(s): {details}")
    if not sources:
        raise SystemExit("No complete sessions remained after preflight")

    if args.stage == "check" or args.dry_run:
        if args.mocap_time_shift is None:
            args.mocap_time_shift = 0.40
        print("[check] inputs PASS; calibration fitting and human alignment review are separate prerequisites")
        return

    run_dir = resolve_output_run_dir(project_root, args)
    configure_alignment(args, project_root, run_dir, sources)
    manifest_path = run_dir / "RUN_MANIFEST.json"
    manifest = load_or_create_manifest(manifest_path, args, sources, blocked)
    archive_previous_error(manifest)
    requested = execution_stages(args.stage, args.with_validation)
    if args.modalities == "full" and args.stage == "all":
        requested = ["bvh", "masks", "removal", "pressure_native", "pressure_aligned"]
        if args.with_validation:
            requested.append("validate")
    target = "+".join(source.session_id for source in sources)

    try:
        if args.stage != "masks":
            preflight_calibration(project_root, sources, args.calibration_root)
        for stage in requested:
            previous_payload = manifest["stages"].get(stage, {})
            previous = previous_payload.get("status")
            parameters = stage_parameters(stage, args)
            if previous == "COMPLETE" and args.resume:
                previous_parameters = previous_payload.get("parameters")
                if previous_parameters != parameters:
                    raise RuntimeError(
                        f"stage={stage} resume parameters differ; use a new run id instead of mixing outputs"
                    )
                previous_payload["status"] = "RUNNING"
                validate_stage_outputs(stage, sources, run_dir, project_root=project_root,
                                       marker_removal_method=args.marker_removal_method)
                previous_payload["status"] = "COMPLETE"
                print(f"[runner] verified completed stage={stage}")
                continue
            if previous == "COMPLETE":
                raise RuntimeError(f"stage={stage} is already COMPLETE; use --resume to reuse it")
            if previous in {"RUNNING", "FAILED"}:
                if not args.resume:
                    raise RuntimeError(f"stage={stage} is {previous}; use --resume to retry it")
                previous_parameters = previous_payload.get("parameters")
                if previous_parameters is not None and previous_parameters != parameters:
                    raise RuntimeError(
                        f"stage={stage} resume parameters differ; use a new run id instead of mixing outputs"
                    )
            manifest["status"] = "RUNNING"
            manifest["stages"][stage] = {
                "status": "RUNNING",
                "started_at": utc_now(),
                "parameters": parameters,
            }
            write_json_atomic(manifest_path, manifest)
            invoke_stage(stage, target, project_root, run_dir, args)
            output_summary = validate_stage_outputs(
                stage,
                sources,
                run_dir,
                project_root=project_root,
                marker_removal_method=args.marker_removal_method,
            )
            manifest["stages"][stage] = {
                "status": "COMPLETE",
                "started_at": manifest["stages"][stage]["started_at"],
                "finished_at": utc_now(),
                "parameters": parameters,
                "outputs": output_summary,
            }
            write_json_atomic(manifest_path, manifest)
        failed_stages = [
            name for name, payload in manifest["stages"].items() if payload.get("status") == "FAILED"
        ]
        manifest["coverage_complete"] = not manifest.get("blocked_sessions") and all(
            manifest["stages"].get(name, {}).get("status") == "COMPLETE"
            for name in (("bvh", "masks", "removal", "pressure_native", "pressure_aligned")
                         if args.modalities == "full" else ("bvh", "masks", "removal"))
        )
        manifest["status"] = "FAILED" if failed_stages else ("COMPLETE" if manifest["coverage_complete"] else "PARTIAL")
        manifest["finished_at"] = utc_now()
        write_json_atomic(manifest_path, manifest)
        if failed_stages:
            print(f"[runner] requested stages COMPLETE; run remains FAILED stages={','.join(failed_stages)}")
        else:
            print(
                f"[runner] COMPLETE coverage_complete={manifest['coverage_complete']} run_dir={run_dir}"
            )
    except BaseException as exc:
        manifest["status"] = "FAILED"
        manifest["coverage_complete"] = False
        manifest["finished_at"] = utc_now()
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        for stage in requested:
            if manifest["stages"].get(stage, {}).get("status") == "RUNNING":
                manifest["stages"][stage]["status"] = "FAILED"
                manifest["stages"][stage]["finished_at"] = utc_now()
                manifest["stages"][stage]["error"] = {
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                append_failure_rows(
                    run_dir,
                    [{"stage": stage, "session": "", "error_type": type(exc).__name__, "message": str(exc)}],
                )
        write_json_atomic(manifest_path, manifest)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the existing BVH, marker, human-mask and marker-removal preprocessing with one isolated run. "
            "Calibration and reviewed synchronization must be accepted before running these stages."
        )
    )
    parser.add_argument("target", help="Group, session, all, or a + joined list")
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--project-root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--run-id", default=None, help="Name below 3_Result/processed/preprocessing_runs")
    parser.add_argument("--run-dir", default=None, help="Explicit isolated output root instead of --run-id")
    parser.add_argument("--skip-incomplete", action="store_true", help="Explicitly skip blocked sessions and record reasons")
    parser.add_argument("--dry-run", action="store_true", help="Run preflight only")
    parser.add_argument("--resume", action="store_true", help="Reuse completed stages/files in the same run")
    parser.add_argument("--with-validation", action="store_true", help="After all, render sampled validation outputs")
    parser.add_argument("--visual-frame", type=int, default=None)
    parser.add_argument("--frame-count", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--mocap-time-shift", type=float, default=None, help="Selected review shift; explicit conflicts rejected")
    parser.add_argument("--alignment-review", help="Completed CPU candidate review directory")
    parser.add_argument("--alignment-choice", help="Candidate ID explicitly selected after watching its BVH/marker overlays")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--gpu-ids", default="auto")
    parser.add_argument("--max-gpus", type=int, default=4)
    parser.add_argument("--gpu-min-free-gb", type=float, default=12.0)
    parser.add_argument("--gpu-max-util", type=float, default=20.0)
    parser.add_argument("--sam-model-dir", default=None)
    parser.add_argument("--sam-checkpoint", default=None)
    parser.add_argument("--marker-removal-method", choices=METHOD_IDS, default=DEFAULT_METHOD_ID)
    parser.add_argument("--modalities", choices=("full", "rgb"), default="full")
    parser.add_argument("--batch-size", type=int, default=8)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    if not project_root.is_dir():
        raise SystemExit(f"--project-root does not exist: {project_root}")
    if args.stage != "check" and not args.dry_run and bool(args.run_id) == bool(args.run_dir):
        raise SystemExit("Write stages require exactly one of --run-id or --run-dir")
    if args.run_id and (Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}):
        raise SystemExit("--run-id must be one safe path component")
    if args.frame_count is not None and args.frame_count <= 0:
        raise SystemExit("--frame-count must be positive")
    if args.visual_frame is not None and args.visual_frame < 0:
        raise SystemExit("--visual-frame must be non-negative")
    if args.mocap_time_shift is not None and not math.isfinite(args.mocap_time_shift):
        raise SystemExit("--mocap-time-shift must be finite")
    if args.alignment_choice and not args.alignment_review:
        raise SystemExit("--alignment-choice requires --alignment-review")
    if args.stride <= 0 or args.fps <= 0:
        raise SystemExit("--stride and --fps must be positive")
    if not 1 <= args.max_gpus <= 4:
        raise SystemExit("--max-gpus must be in [1, 4]")


def preflight_sources(
    project_root: Path,
    target: str,
    stage: str,
) -> tuple[list[SessionIdentity], dict[str, str]]:
    sessions = resolve_target_sessions(project_root, target, require_alignment=False)
    sources: list[SessionIdentity] = []
    blocked: dict[str, str] = {}
    resolver = resolve_session_identity if stage == "masks" else resolve_session_source
    for session in sessions:
        try:
            source = resolver(project_root, session)
            sync = load_sync_marks(project_root, session, expected_date=source.date)
            if (not all(math.isfinite(v) for v in (sync.offset_s, sync.visual_start_time_s, sync.visual_end_time_s))
                    or sync.visual_end_frame < sync.visual_start_frame
                    or sync.visual_end_time_s < sync.visual_start_time_s):
                raise ValueError("Invalid reviewed synchronization interval")
            timelines = build_camera_image_timelines(source.session_dir, (1, 2, 3, 4))
            for camera, timeline in timelines.items():
                if sync.visual_start_time_s < -0.05 or sync.visual_end_time_s > timeline.relative_times_s[-1] + 0.05:
                    raise ValueError(f"Reviewed interval exceeds camera {camera} image timeline")
            sources.append(source)
        except Exception as exc:
            blocked[session] = f"{type(exc).__name__}: {exc}"
    return sources, blocked


def configure_alignment(args, project_root, run_dir, sources):
    sessions = [source.session_id for source in sources]
    if args.alignment_review:
        # Refuse a conflicting explicit shift before binding anything to the run.
        from Data_Process.vision.alignment_review import read, resolve
        review = read(resolve(project_root, args.alignment_review) / "REVIEW_MANIFEST.json")
        from Data_Process.vision.alignment_dates import candidate_for_choice
        choice = args.alignment_choice
        if choice is None:
            from Data_Process.vision.alignment_auto import default_choice
            choice, _ = default_choice(project_root, resolve(project_root, args.alignment_review))
        candidate = candidate_for_choice(review, choice)
        if args.mocap_time_shift is not None and args.mocap_time_shift != candidate["mocap_time_shift"]:
            raise ValueError("Explicit time shift conflicts with selected alignment")
        selected = bind_selection(project_root, run_dir, args.alignment_review, args.alignment_choice, sessions)
    else:
        selected = load_selection(project_root, run_dir, sessions,
                                  required=args.stage != "check")
    args.calibration_root = None
    args.alignment_identity = None
    if selected:
        if args.mocap_time_shift is not None and args.mocap_time_shift != selected["mocap_time_shift"]:
            raise ValueError("Explicit time shift conflicts with selected alignment")
        args.mocap_time_shift = selected["mocap_time_shift"]
        args.calibration_root = selected["calibration_root"]
        args.alignment_identity = {"choice": selected["choice"], "review_sha256": selected["review_sha256"],
                                   "calibration_hashes": selected["calibration_hashes"]}
    elif args.mocap_time_shift is None:
        args.mocap_time_shift = 0.40


def source_payload(source, args):
    from Data_Process.vision.alignment_review import source_proof
    payload = source_proof(source) if isinstance(source, SessionSource) else {
        "session_id": source.session_id, "group_id": source.group_id, "date": source.date,
        "align_path": str(source.align_path), "align_sha256": file_sha256(source.align_path),
        "session_dir": str(source.session_dir)}
    if getattr(args, "calibration_root", None):
        path = Path(args.calibration_root) / source.date / f"{source.date}.json"
        payload["calibration_sha256"] = file_sha256(path)
    return payload


def preflight_calibration(project_root: Path, sources: list[SessionIdentity], calibration_root=None) -> None:
    for date in sorted({source.date for source in sources}):
        explicit = Path(calibration_root) / date / f"{date}.json" if calibration_root else None
        load_fixed_spatial_transform(project_root, date, calibration_json=explicit)
        load_fixed_alignment_cameras(project_root, date, calibration_json=explicit)
        print(f"[check] calibration date={date} PASS")


def print_preflight(sources: list[SessionIdentity], blocked: dict[str, str]) -> None:
    for source in sources:
        skeleton = f" Skeleton{source.skeleton_id}" if isinstance(source, SessionSource) else ""
        print(f"[check] session={source.session_id} group={source.group_id} date={source.date}{skeleton}")
    for session, reason in blocked.items():
        print(f"[check] BLOCKED session={session} reason={reason}", file=sys.stderr)
    print(f"[check] complete={len(sources)} blocked={len(blocked)}")


def resolve_output_run_dir(project_root: Path, args: argparse.Namespace) -> Path:
    run_dir = Path(args.run_dir) if args.run_dir else project_root / "3_Result" / "processed" / "preprocessing_runs" / args.run_id
    if not run_dir.is_absolute():
        run_dir = project_root / run_dir
    from Data_Process.common.storage import validate_output_path
    run_dir = validate_output_path(run_dir, project_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def load_or_create_manifest(
    path: Path,
    args: argparse.Namespace,
    sources: list[SessionIdentity],
    blocked: dict[str, str],
) -> dict[str, object]:
    from Data_Process.pipeline.pressure_stages import bind_plan, frozen, code_identity
    modalities = getattr(args, "modalities", "rgb")
    identity = {}
    if modalities == "full":
        identity = {"sampling_plan_sha256": bind_plan(Path(args.project_root), path.parent, sources, args),
                    "pressure_input_identity": frozen(path.parent)["identity_sha256"],
                    "code_identity": code_identity()}
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("requested_modalities", "rgb") != modalities:
            raise ValueError("Requested modalities differ from existing run")
        for key, value in identity.items():
            if payload.get(key) != value:
                raise ValueError(f"Run source identity changed: {key}; use a new run")
        expected = [source.session_id for source in sources]
        same_sessions = payload.get("sessions") == expected
        validation_subset = args.stage == "validate" and set(expected).issubset(set(payload.get("sessions", [])))
        if not same_sessions and not validation_subset:
            raise SystemExit(f"Existing run target differs: {payload.get('sessions')} != {expected}")
        if payload.get("coverage_complete") and args.stage != "validate" and not args.resume:
            raise SystemExit("Existing run is coverage-complete; use a new run id or --resume for read/reuse")
        payload["sources"] = merge_source_payloads(
            payload.get("sources"),
            [source_payload(source, args) for source in sources],
        )
        merged_blocked = dict(payload.get("blocked_sessions", {}))
        merged_blocked.update(blocked)
        payload["blocked_sessions"] = merged_blocked
        if "invocations" not in payload:
            initial = payload.get("requested_args")
            payload["invocations"] = [initial] if isinstance(initial, dict) else []
        payload["invocations"].append(invocation_payload(args))
        return payload
    payload: dict[str, object] = {
        "pipeline": "tactile_multimodal",
        "requested_modalities": modalities,
        **identity,
        "status": "PENDING",
        "coverage_complete": False,
        "created_at": utc_now(),
        "target": args.target,
        "sessions": [source.session_id for source in sources],
        "sources": [source_payload(source, args) for source in sources],
        "blocked_sessions": blocked,
        "requested_args": json_safe(vars(args)),
        "invocations": [invocation_payload(args)],
        "stages": {},
    }
    write_json_atomic(path, payload)
    append_failure_rows(
        path.parent,
        [
            {"stage": "preflight", "session": session, "error_type": "incomplete", "message": reason}
            for session, reason in blocked.items()
        ],
    )
    return payload


def invocation_payload(args: argparse.Namespace) -> dict[str, object]:
    return {"at": utc_now(), "args": json_safe(vars(args))}


def merge_source_payloads(existing, current: list[dict[str, str]]) -> list[dict[str, str]]:
    if not isinstance(existing, list):
        raise SystemExit("Existing run has an invalid or incompatible sources manifest")
    merged = []
    by_session: dict[str, dict[str, str]] = {}
    for old in existing:
        if not isinstance(old, dict) or not isinstance(old.get("session_id"), str):
            raise SystemExit("Existing run has a malformed source entry")
        if old["session_id"] in by_session:
            raise SystemExit(f"Existing run has duplicate source entry: {old['session_id']}")
        copied = dict(old)
        merged.append(copied)
        by_session[old["session_id"]] = copied
    for new in current:
        old = by_session.get(new.get("session_id"))
        if old is None:
            raise SystemExit(f"Existing run has no source entry for {new.get('session_id')}")
        shared = set(old).intersection(new)
        mismatches = {key: (old[key], new[key]) for key in shared if old[key] != new[key]}
        if mismatches:
            raise SystemExit(
                f"Existing run source provenance differs for {new.get('session_id')}: {mismatches}"
            )
        old.update(new)
    return merged


def archive_previous_error(manifest: dict[str, object]) -> None:
    previous = manifest.pop("error", None)
    if previous is None:
        return
    history = manifest.setdefault("error_history", [])
    if not isinstance(history, list):
        raise SystemExit("Existing run has malformed error_history")
    history.append({"archived_at": utc_now(), "error": previous})


def execution_stages(stage: str, with_validation: bool) -> list[str]:
    stages = ["bvh", "masks", "removal"] if stage == "all" else [stage]
    if stage == "all" and with_validation:
        stages.append("validate")
    return stages


def invoke_stage(
    stage: str,
    target: str,
    project_root: Path,
    run_dir: Path,
    args: argparse.Namespace,
) -> None:
    common = [target, "--project-root", str(project_root), "--run-dir", str(run_dir)]
    frame_args = optional_frame_args(args)
    if stage in {"pressure_native", "pressure_aligned"}:
        from Data_Process.pipeline.pressure_stages import process_native, process_aligned
        from Data_Process.common.sources import resolve_target_sources
        operation = process_native if stage == "pressure_native" else process_aligned
        operation(project_root, run_dir, resolve_target_sources(project_root, target))
    elif stage == "bvh":
        call_cli(bvh_main, [target, "train-data", *common[1:], *frame_args, "--mocap-time-shift", str(args.mocap_time_shift)])
    elif stage == "markers":
        call_cli(marker_main, [target, "train-data", *common[1:], *frame_args, "--mocap-time-shift", str(args.mocap_time_shift)])
    elif stage == "masks":
        mask_args = [target, "masks", *common[1:], *frame_args, *gpu_args(args)]
        if args.sam_model_dir:
            mask_args.extend(["--model-dir", args.sam_model_dir])
        if args.sam_checkpoint:
            mask_args.extend(["--checkpoint", args.sam_checkpoint])
        if args.resume:
            mask_args.append("--resume")
        call_cli(human_main, mask_args)
    elif stage == "removal":
        removal_args = [
            target,
            "remove",
            *common[1:],
            *frame_args,
            *gpu_args(args),
            "--method",
            args.marker_removal_method,
            "--human-mask-source", "run",
            "--batch-size",
            str(args.batch_size),
            "--mocap-time-shift", str(args.mocap_time_shift),
        ]
        if args.resume:
            removal_args.append("--resume")
        call_cli(removal_main, removal_args)
    elif stage in {"alignment", "validate"}:
        validation_calls = (
            (bvh_main, [target, "validation", *common[1:], *frame_args, "--fps", str(args.fps), "--mocap-time-shift", str(args.mocap_time_shift)]),
            (marker_main, [target, "validation", *common[1:], *frame_args, "--fps", str(args.fps), "--mocap-time-shift", str(args.mocap_time_shift)]),
            (human_main, [target, "validation", *common[1:], *frame_args, "--fps", str(args.fps)]),
            (
                removal_main,
                [
                    target,
                    "validation",
                    *common[1:],
                    *frame_args,
                    "--fps",
                    str(args.fps),
                    "--method",
                    args.marker_removal_method,
                    "--human-mask-source", "run",
                    "--mocap-time-shift", str(args.mocap_time_shift),
                ],
            ),
        )
        if stage == "alignment":
            validation_calls = validation_calls[:2]
        for entry, argv in validation_calls:
            call_cli(entry, argv)
    else:
        raise ValueError(f"Unsupported stage: {stage}")


def optional_frame_args(args: argparse.Namespace) -> list[str]:
    values = ["--stride", str(args.stride)]
    if args.visual_frame is not None:
        values.extend(["--visual-frame", str(args.visual_frame)])
    if args.frame_count is not None:
        values.extend(["--frame-count", str(args.frame_count)])
    return values


def stage_parameters(stage: str, args: argparse.Namespace) -> dict[str, object]:
    common = {
        "visual_frame": args.visual_frame,
        "frame_count": args.frame_count,
        "stride": args.stride,
        "mocap_time_shift": args.mocap_time_shift,
    }
    if getattr(args, "alignment_identity", None):
        common["alignment_identity"] = args.alignment_identity
    if stage in {"masks", "removal"}:
        common.update(
            {
                "device": args.device,
                "gpu_ids": args.gpu_ids,
                "max_gpus": args.max_gpus,
                "gpu_min_free_gb": args.gpu_min_free_gb,
                "gpu_max_util": args.gpu_max_util,
            }
        )
    if stage == "masks":
        common.update({"sam_model_dir": args.sam_model_dir, "sam_checkpoint": args.sam_checkpoint})
        if getattr(args, "modalities", "rgb") == "full":
            from Data_Process.vision.human_segmentation.sam31 import find_sam31_checkpoint
            model_dir = Path(args.sam_model_dir) if args.sam_model_dir else Path(args.project_root)/"models/sam3.1"
            checkpoint = Path(args.sam_checkpoint) if args.sam_checkpoint else find_sam31_checkpoint(model_dir)
            model_inputs = [checkpoint]
            cached = checkpoint.with_suffix(".pt")
            if checkpoint.suffix == ".safetensors" and cached.is_file():
                model_inputs.append(cached)
            common["model_hashes"] = {str(p.resolve()):file_sha256(p) for p in model_inputs}
    if stage == "removal":
        common.update({"marker_removal_method": args.marker_removal_method, "batch_size": args.batch_size})
    if stage in {"alignment", "validate"}:
        common.update({"fps": args.fps, "marker_removal_method": args.marker_removal_method})
    return common


def gpu_args(args: argparse.Namespace) -> list[str]:
    return [
        "--device",
        args.device,
        "--gpu-ids",
        args.gpu_ids,
        "--max-gpus",
        str(args.max_gpus),
        "--gpu-min-free-gb",
        str(args.gpu_min_free_gb),
        "--gpu-max-util",
        str(args.gpu_max_util),
    ]


def call_cli(entry: Callable[[list[str] | None], None], argv: list[str]) -> None:
    try:
        entry(argv)
    except SystemExit as exc:
        if exc.code not in (None, 0):
            raise RuntimeError(f"Child CLI failed with exit code {exc.code}: {argv[:2]}") from exc


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def append_failure_rows(run_dir: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    path = run_dir / "failures.csv"
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "session", "error_type", "message"])
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    main()
