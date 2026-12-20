"""Command-line interface for the fixed flipped180 alignment pipeline."""

from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))
    __package__ = "Data_Process.vision.mocap_camera_alignment"

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from Data_Process.vision.alignment_review import load_selection
from Data_Process.common.sources import (
    SessionSource,
    resolve_run_dir,
    resolve_target_sources,
    stage_output_root,
    DEFAULT_PROJECT_ROOT,
)

from .calibration import Camera, CameraCalibration, load_fixed_alignment_cameras
from .camera_world_diagnostics import write_camera_world_diagnostics
from .dataset import write_training_data
from .diagnostics import write_alignment_diagnostics
from .bvh_motion import load_bvh_motion
from .spatial_transform import SpatialTransform, load_fixed_spatial_transform, save_spatial_calibration
from .sync import load_sync_marks, selected_visual_frames as _selected_visual_frames, frame_pairs as _frame_pairs
from .visualize import render_dynamic_video, render_static_frame


DEFAULT_MVA_MOCAP_TIME_SHIFT_S = 0.40
PIPELINE_NAME = "flipped180_alignment_pnp"
PURPOSES = {
    "validation",
    "validate",
    "train-data",
    "training",
    "diagnostics",
    "diagnostic",
    "check",
    "camera-diagnostics",
    "camera-diagnostic",
    "camera-check",
}


def main(argv: list[str] | None = None):
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["-h"], ["--help"], []):
        print_top_level_help()
        return
    if argv[0] == "self-test":
        synthetic_self_test()
        return
    return quick_command(argv)


def print_top_level_help() -> None:
    print(
        """usage:
  run_mocap_camera_alignment.py <target> <purpose> [options]
  run_mocap_camera_alignment.py self-test

Fixed pipeline:
  raw session SkeletonN.bvh axes
    -> published date JSON mocap-to-world bridge
    -> published date JSON world-to-camera extrinsics
    -> four-camera RGB projection

target:
  S1/S2/...            process all aligned sessions in one group
  S1011               process one session
  S1011+S3011         process an explicit list
  20260419/20260422    process one date for camera-diagnostics
  all                  process all configured dates for camera-diagnostics

purpose:
  validation           render static PNG and dynamic MP4 overlays
  train-data           export synchronized 3D joints and 2D projections
  diagnostics          render coordinate/marker diagnostics and exact error CSVs
  camera-diagnostics   quantify checkerboard world->camera reprojection errors

Common options:
  active SkeletonN     automatically read from the session's single BVH file
  --visual-frame N     validation/diagnostics start visual frame; default: reviewed alignment start
  --frame-count N      validation frame count; default: full valid range
  --stride N           validation/training stride; default: 1
  --fps FPS            validation video fps; default: 10
  --limit N            process at most N sessions for group targets
  --mocap-time-shift S selected compensation for overlay/export; otherwise default 0.40
  --calibration-json P explicit candidate date JSON for review
  --date YYYYMMDD      must match the resolved raw date
  --run-dir PATH       required isolated output root

Output root:
  /data/lizhe/projects/Tactile/3_Result/processed/mocap_camera_alignment/<session>/from_bvh/
"""
    )


def quick_command(argv: list[str]):
    parser = argparse.ArgumentParser(description="Fixed MOCAP/RGB validation or training export")
    parser.add_argument("target", help="Group, session, all, or a + joined list")
    parser.add_argument("purpose", choices=sorted(PURPOSES), help="validation, train-data, diagnostics, or camera-diagnostics")
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--date", default=None, help="Optional override; otherwise inferred from session")
    parser.add_argument("--run-dir", required=True, help="Explicit isolated run output root")
    parser.add_argument("--visual-frame", type=int, default=None, help="Validation/diagnostics start visual frame")
    parser.add_argument("--frame-count", type=int, default=None, help="Validation video frame count")
    parser.add_argument("--stride", type=int, default=1, help="Validation/training frame stride")
    parser.add_argument("--fps", type=float, default=10.0, help="Validation video output fps")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N sessions when target is a group")
    parser.add_argument("--mocap-time-shift", type=float, default=None)
    parser.add_argument("--calibration-json", type=Path, help="Explicit candidate date JSON for human overlay review")
    parser.add_argument("--date-config", type=Path, help="Explicit Body_0 config for new-date coordinate diagnostics")
    parser.add_argument("--media-only", action="store_true", help="Validation preview: write only static PNG and dynamic MP4; return frame evidence to caller")
    args = parser.parse_args(argv)

    if args.purpose in {"train-data", "training"}:
        purpose = "train-data"
    elif args.purpose in {"camera-diagnostics", "camera-diagnostic", "camera-check"}:
        purpose = "camera-diagnostics"
    elif args.purpose in {"diagnostics", "diagnostic", "check"}:
        purpose = "diagnostics"
    else:
        purpose = "validation"
    if args.media_only and purpose != "validation":
        raise ValueError("--media-only is only valid for validation previews")

    project_root = Path(args.project_root)
    args.run_dir = resolve_run_dir(project_root, args.run_dir)
    if purpose == "camera-diagnostics":
        dates = resolve_camera_diagnostic_dates(project_root, args.target, args.date)
        print(f"[pipeline] {PIPELINE_NAME}")
        print(f"[camera-diagnostics] target={args.target} dates={','.join(dates)}")
        for date in dates:
            camera_calibration = load_fixed_alignment_cameras(project_root, date, calibration_json=args.calibration_json)
            output_dir = write_camera_world_diagnostics(
                stage_output_root(project_root, args.run_dir, "mocap_camera_alignment", "camera_world_diagnostics"),
                project_root,
                date,
                camera_calibration,
                source_dir=args.calibration_json.parent if args.calibration_json else None,
            )
            print(f"[camera-diagnostics] {date}: output={output_dir}")
        return

    sources = resolve_target_sources(project_root, args.target, limit=args.limit)
    if not sources:
        raise SystemExit(f"No sessions found for target {args.target!r}")
    selection = load_selection(project_root, args.run_dir, sessions=[source.session_id for source in sources])
    selected_calibrations = {}
    if selection is not None:
        if args.mocap_time_shift is not None and args.mocap_time_shift != selection["mocap_time_shift"]:
            raise ValueError("--mocap-time-shift conflicts with the alignment selection")
        args.mocap_time_shift = selection["mocap_time_shift"]
        for source in sources:
            selected = Path(selection["calibration_root"]) / source.date / f"{source.date}.json"
            if args.calibration_json is not None and args.calibration_json.resolve() != selected.resolve():
                raise ValueError("--calibration-json conflicts with the alignment selection")
            selected_calibrations[source.date] = selected
    if args.mocap_time_shift is None:
        args.mocap_time_shift = DEFAULT_MVA_MOCAP_TIME_SHIFT_S
    if not math.isfinite(args.mocap_time_shift):
        raise ValueError("--mocap-time-shift must be finite")
    calibration_cache: dict[str, tuple[SpatialTransform, CameraCalibration]] = {}
    print(f"[pipeline] {PIPELINE_NAME}")
    print(f"[quick] target={args.target} purpose={purpose} sessions={len(sources)}")
    failures, previews = [], []
    for source in sources:
        session = source.session_id
        try:
            date = args.date or source.date
            if date != source.date:
                raise ValueError(f"Requested date {date} differs from resolved raw source date {source.date}")
            if date not in calibration_cache:
                calibration_json = selected_calibrations[date] if selection is not None else args.calibration_json
                calibration_cache[date] = (
                    load_fixed_spatial_transform(project_root, date, calibration_json=calibration_json, for_qc=(purpose == "diagnostics"), date_config=args.date_config),
                    load_fixed_alignment_cameras(project_root, date, calibration_json=calibration_json),
                )
            spatial_transform, camera_calibration = calibration_cache[date]
            if purpose == "validation":
                previews.append(run_validation(project_root, args, source, date, spatial_transform, camera_calibration))
            elif purpose == "train-data":
                run_training_data(project_root, args, source, date, spatial_transform, camera_calibration)
            else:
                run_diagnostics(project_root, args, source, date, spatial_transform, camera_calibration)
        except Exception as exc:  # keep group runs useful while reporting exact failures
            failures.append((session, exc))
            print(f"[ERROR] {session}: {exc}")
            if len(sources) == 1:
                raise
    if failures:
        details = "; ".join(f"{session}: {exc}" for session, exc in failures)
        raise SystemExit(f"{len(failures)} session(s) failed: {details}")
    return previews


def resolve_camera_diagnostic_dates(project_root: Path, target: str, date_override: str | None) -> list[str]:
    if date_override:
        return [date_override]
    if target in {"all", "dates", "camera", "camera-world"}:
        root = project_root / "4_Dataset"
        dates = sorted(path.name for path in root.glob("[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]") if path.is_dir())
        if not dates:
            raise SystemExit(f"No cached camera-world calibration dates found under {root}")
        return dates
    if len(target) == 8 and target.isdigit():
        return [target]
    return sorted({source.date for source in resolve_target_sources(project_root, target)})


def run_validation(
    project_root: Path,
    args: argparse.Namespace,
    source: SessionSource,
    date: str,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> dict:
    session = source.session_id
    sync, mocap, out_dir = load_session_context(project_root, date, source, args.run_dir)
    start = args.visual_frame if args.visual_frame is not None else sync.visual_start_frame
    stride = args.stride
    visual_frames = _selected_visual_frames(sync, start, stride, args.frame_count)
    frame_pairs = _frame_pairs(sync, mocap.frame_time, visual_frames, args.mocap_time_shift)
    if not frame_pairs:
        raise ValueError(f"No validation frames selected for {session}")

    media_only = getattr(args, "media_only", False)
    if not media_only:
        save_spatial_calibration(out_dir / "calibration", spatial_transform)
    static_options = {"write_debug": False} if media_only else {}
    static_output = render_static_frame(
        out_dir / "static",
        project_root,
        date,
        session,
        mocap,
        camera_calibration.cameras,
        frame_pairs[0][0],
        frame_pairs[0][2],
        frame_pairs[0][1],
        spatial_transform,
        **static_options,
    )
    dynamic_output = render_dynamic_video(
        out_dir / "dynamic",
        project_root,
        date,
        session,
        mocap,
        camera_calibration.cameras,
        frame_pairs,
        spatial_transform,
        args.fps,
    )
    if not media_only:
        _write_manifest(
            out_dir, date, session, frame_pairs, source.skeleton_id, args.mocap_time_shift,
            spatial_transform, camera_calibration, static_output=static_output, dynamic_output=dynamic_output,
        )
    print(f"[validation] {session}: frames={len(frame_pairs)} static={static_output} dynamic={dynamic_output}")
    return {"session": session, "date": date, "static_output": str(static_output),
            "dynamic_output": str(dynamic_output), "frame_pairs": frame_pairs}


def run_training_data(
    project_root: Path,
    args: argparse.Namespace,
    source: SessionSource,
    date: str,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> None:
    session = source.session_id
    sync, mocap, out_dir = load_session_context(project_root, date, source, args.run_dir)
    stride = args.stride
    start = args.visual_frame if args.visual_frame is not None else sync.visual_start_frame
    visual_frames = _selected_visual_frames(sync, start, stride, args.frame_count)
    frame_pairs = _frame_pairs(sync, mocap.frame_time, visual_frames, args.mocap_time_shift)
    save_spatial_calibration(out_dir / "calibration", spatial_transform)
    output_dir = write_training_data(
        out_dir / "training_data",
        project_root,
        date,
        session,
        mocap,
        camera_calibration,
        frame_pairs,
        spatial_transform,
    )
    _write_manifest(
        out_dir,
        date,
        session,
        frame_pairs,
        source.skeleton_id,
        args.mocap_time_shift,
        spatial_transform,
        camera_calibration,
        training_output=output_dir,
        manifest_name="train_manifest.json",
    )
    print(f"[train-data] {session}: frames={len(frame_pairs)} output={output_dir}")


def run_diagnostics(
    project_root: Path,
    args: argparse.Namespace,
    source: SessionSource,
    date: str,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> None:
    session = source.session_id
    sync = load_sync_marks(project_root, session, expected_date=date)
    if sync.date != date:
        print(f"[WARN] Reviewed alignment date inferred as {sync.date}, but using date={date}.")
    out_dir = session_output_root(project_root, session, args.run_dir)
    visual_frame = args.visual_frame if args.visual_frame is not None else sync.visual_start_frame
    _selected_visual_frames(sync, visual_frame, 1, 1)
    visual_time = sync.visual_time_from_frame(visual_frame)
    # Diagnostics do not need skeleton reconstruction, but use the raw BVH
    # frame time so the reported MOCAP frame matches validation/train-data.
    mocap = load_bvh_motion(source.bvh_path)
    mocap_frame = sync.mocap_frame_float_from_visual_frame(visual_frame, mocap.frame_time, args.mocap_time_shift)
    save_spatial_calibration(out_dir / "calibration", spatial_transform)
    output_dir = write_alignment_diagnostics(
        out_dir / "diagnostics",
        project_root,
        date,
        session,
        camera_calibration,
        spatial_transform,
        visual_frame,
        visual_time,
        mocap_frame,
    )
    print(f"[diagnostics] {session}: visual_frame={visual_frame} output={output_dir}")


def load_session_context(project_root: Path, date: str, source: SessionSource, run_dir: Path | None):
    session = source.session_id
    sync = load_sync_marks(project_root, session, expected_date=date)
    if sync.date != date:
        print(f"[WARN] Reviewed alignment date inferred as {sync.date}, but using date={date}.")
    mocap = load_bvh_motion(source.bvh_path)
    out_dir = output_root(project_root, session, run_dir)
    return sync, mocap, out_dir


def output_root(project_root: Path, session: str, run_dir: Path | None = None) -> Path:
    if run_dir is None:
        raise ValueError("An explicit --run-dir is required for alignment writes")
    return stage_output_root(project_root, run_dir, "mocap_camera_alignment", session, "from_bvh")


def session_output_root(project_root: Path, session: str, run_dir: Path | None = None) -> Path:
    if run_dir is None:
        raise ValueError("An explicit --run-dir is required for diagnostic writes")
    return stage_output_root(project_root, run_dir, "mocap_camera_alignment", session)


def synthetic_self_test() -> None:
    matrix = np.asarray([[1000.0, 0.0, 640.0], [0.0, 1000.0, 480.0], [0.0, 0.0, 1.0]])
    distortion = np.zeros(5)
    camera = Camera(1, matrix, distortion, np.eye(3), np.asarray([0.0, 0.0, 100.0]))
    points = np.asarray([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    projected = camera.project(points)
    expected = np.asarray([[640.0, 480.0], [740.0, 480.0], [640.0, 580.0], [640.0, 480.0]])
    max_error = float(np.max(np.linalg.norm(projected - expected, axis=1)))
    print(f"synthetic_projection_max_error_px={max_error:.6f}")
    if max_error > 1e-6:
        raise SystemExit("Synthetic projection self-test failed")


def _write_manifest(
    out_dir: Path,
    date: str,
    session: str,
    frame_pairs: list[tuple[int, float, float]],
    skeleton_id: str,
    mocap_time_shift_s: float,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
    static_output: Path | None = None,
    dynamic_output: Path | None = None,
    training_output: Path | None = None,
    manifest_name: str = "validation_manifest.json",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "date": date,
        "session": session,
        "pipeline": PIPELINE_NAME,
        "skeleton_id": skeleton_id,
        "mocap_axis_convention": "raw",
        "image_lookup": "nearest_per_camera_timestamp",
        "mocap_time_shift_s": mocap_time_shift_s,
        "spatial_transform": spatial_transform.manifest_payload(),
        "camera_calibration": camera_calibration.manifest_payload(),
        "static_output": str(static_output) if static_output else None,
        "dynamic_output": str(dynamic_output) if dynamic_output else None,
        "training_output": str(training_output) if training_output else None,
        "frame_pairs": [
            {"visual_frame": v, "visual_time_s": round(float(t), 8), "mocap_frame": round(float(m), 8)}
            for v, m, t in frame_pairs
        ],
    }
    (out_dir / manifest_name).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
