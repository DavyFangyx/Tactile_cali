"""Command-line interface for the marker-to-camera alignment pipeline."""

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

from Data_Process.vision.alignment_review import load_selection
from Data_Process.common.sources import DEFAULT_PROJECT_ROOT, SessionSource, resolve_run_dir, resolve_target_sources, stage_output_root

from .calibration import CameraCalibration, load_fixed_alignment_cameras
from .marker_dataset import PIPELINE_NAME, write_marker_training_data
from .marker_trc import MarkerTrcMotion, load_marker_trc
from .spatial_transform import SpatialTransform, load_fixed_spatial_transform, save_spatial_calibration
from .sync import load_sync_marks, selected_visual_frames as _selected_visual_frames, frame_pairs as _frame_pairs
from .visualize import render_dynamic_video, render_static_frame


DEFAULT_MVA_MOCAP_TIME_SHIFT_S = 0.40
PURPOSES = {"validation", "validate", "train-data", "training"}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv in (["-h"], ["--help"], []):
        print_top_level_help()
        return
    quick_command(argv)


def print_top_level_help() -> None:
    print(
        """usage:
  run_marker_camera_alignment.py <target> <purpose> [options]

Marker pipeline:
  session TRC h_SkeletonN marker global coordinates (N from the single BVH)
    -> TRC mm multiplied by 0.1
    -> published date JSON raw MOCAP/TRC to checkerboard-world transform
    -> published date JSON world-to-camera extrinsics
    -> four-camera RGB projection

target:
  S1/S2/...            process all aligned sessions in one group
  S1011               process one session
  S1011+S3011         process an explicit list

purpose:
  validation           render static PNG and dynamic MP4 marker overlays
  train-data           export synchronized 3D markers and 2D projections

Common options:
  active SkeletonN     automatically read from the session's single BVH file
  --visual-frame N     validation start visual frame; default: reviewed alignment start
  --frame-count N      validation video frame count; default: full valid range
  --stride N           validation/training frame stride; default: 1
  --fps FPS            validation video fps; default: 10
  --limit N            process at most N sessions when target is a group
  --mocap-time-shift S selected compensation for overlay/export; otherwise default 0.40
  --calibration-json P explicit candidate date JSON for review
  --date YYYYMMDD      must match the resolved raw date
  --run-dir PATH       required isolated output root

Output root:
  /data/lizhe/projects/Tactile/3_Result/processed/mocap_camera_alignment/<session>/from_marker/
"""
    )


def quick_command(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Marker/RGB validation or training export")
    parser.add_argument("target", help="Group, session, all, or a + joined list")
    parser.add_argument("purpose", choices=sorted(PURPOSES), help="validation or train-data")
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--date", default=None, help="Optional override; otherwise inferred from session")
    parser.add_argument("--run-dir", required=True, help="Explicit isolated run output root")
    parser.add_argument("--visual-frame", type=int, default=None, help="Validation start visual frame")
    parser.add_argument("--frame-count", type=int, default=None, help="Validation video frame count")
    parser.add_argument("--stride", type=int, default=1, help="Validation/training frame stride")
    parser.add_argument("--fps", type=float, default=10.0, help="Validation video output fps")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N sessions when target is a group")
    parser.add_argument("--mocap-time-shift", type=float, default=None)
    parser.add_argument("--calibration-json", type=Path, help="Explicit candidate date JSON for human overlay review")
    parser.add_argument("--date-config", type=Path, help="Explicit Body_0 config for new-date coordinate diagnostics")
    args = parser.parse_args(argv)

    purpose = "train-data" if args.purpose in {"train-data", "training"} else "validation"
    project_root = Path(args.project_root)
    sources = resolve_target_sources(project_root, args.target, limit=args.limit)
    if not sources:
        raise SystemExit(f"No sessions found for target {args.target!r}")
    args.run_dir = resolve_run_dir(project_root, args.run_dir)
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
    failures = []
    for source in sources:
        session = source.session_id
        try:
            date = args.date or source.date
            if date != source.date:
                raise ValueError(f"Requested date {date} differs from resolved raw source date {source.date}")
            if date not in calibration_cache:
                calibration_json = selected_calibrations[date] if selection is not None else args.calibration_json
                calibration_cache[date] = (
                    load_fixed_spatial_transform(project_root, date, calibration_json=calibration_json),
                    load_fixed_alignment_cameras(project_root, date, calibration_json=calibration_json),
                )
            spatial_transform, camera_calibration = calibration_cache[date]
            if purpose == "validation":
                run_validation(project_root, args, source, date, spatial_transform, camera_calibration)
            else:
                run_training_data(project_root, args, source, date, spatial_transform, camera_calibration)
        except Exception as exc:
            failures.append((session, exc))
            print(f"[ERROR] {session}: {exc}")
            if len(sources) == 1:
                raise
    if failures:
        details = "; ".join(f"{session}: {exc}" for session, exc in failures)
        raise SystemExit(f"{len(failures)} session(s) failed: {details}")


def run_validation(
    project_root: Path,
    args: argparse.Namespace,
    source: SessionSource,
    date: str,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> None:
    session = source.session_id
    sync, markers, out_dir = load_session_context(project_root, date, source, args.run_dir)
    start = args.visual_frame if args.visual_frame is not None else sync.visual_start_frame
    stride = args.stride
    visual_frames = _selected_visual_frames(sync, start, stride, args.frame_count)
    frame_pairs = _frame_pairs(sync, markers.frame_time, visual_frames, args.mocap_time_shift)
    if not frame_pairs:
        raise ValueError(f"No validation frames selected for {session}")

    save_spatial_calibration(out_dir / "calibration", spatial_transform)
    static_output = render_static_frame(
        out_dir / "static",
        project_root,
        date,
        session,
        markers,
        camera_calibration.cameras,
        frame_pairs[0][0],
        frame_pairs[0][2],
        frame_pairs[0][1],
        spatial_transform,
        edges=(),
        point_kind="marker",
        labeled_points=set(),
    )
    dynamic_output = render_dynamic_video(
        out_dir / "dynamic",
        project_root,
        date,
        session,
        markers,
        camera_calibration.cameras,
        frame_pairs,
        spatial_transform,
        args.fps,
        edges=(),
        point_kind="marker",
        labeled_points=set(),
    )
    _write_manifest(
        out_dir,
        date,
        session,
        markers,
        frame_pairs,
        args.mocap_time_shift,
        spatial_transform,
        camera_calibration,
        static_output=static_output,
        dynamic_output=dynamic_output,
    )
    print(f"[validation] {session}: frames={len(frame_pairs)} static={static_output} dynamic={dynamic_output}")


def run_training_data(
    project_root: Path,
    args: argparse.Namespace,
    source: SessionSource,
    date: str,
    spatial_transform: SpatialTransform,
    camera_calibration: CameraCalibration,
) -> None:
    session = source.session_id
    sync, markers, out_dir = load_session_context(project_root, date, source, args.run_dir)
    stride = args.stride
    start = args.visual_frame if args.visual_frame is not None else sync.visual_start_frame
    visual_frames = _selected_visual_frames(sync, start, stride, args.frame_count)
    frame_pairs = _frame_pairs(sync, markers.frame_time, visual_frames, args.mocap_time_shift)
    save_spatial_calibration(out_dir / "calibration", spatial_transform)
    output_dir = write_marker_training_data(
        out_dir / "training_data",
        project_root,
        date,
        session,
        markers,
        camera_calibration,
        frame_pairs,
        spatial_transform,
    )
    _write_manifest(
        out_dir,
        date,
        session,
        markers,
        frame_pairs,
        args.mocap_time_shift,
        spatial_transform,
        camera_calibration,
        training_output=output_dir,
        manifest_name="train_manifest.json",
    )
    print(f"[train-data] {session}: frames={len(frame_pairs)} output={output_dir}")


def load_session_context(project_root: Path, date: str, source: SessionSource, run_dir: Path | None):
    session = source.session_id
    sync = load_sync_marks(project_root, session, expected_date=date)
    if sync.date != date:
        print(f"[WARN] Reviewed alignment date inferred as {sync.date}, but using date={date}.")
    markers = load_marker_trc(source.trc_path, source.skeleton_id)
    out_dir = output_root(project_root, session, run_dir)
    return sync, markers, out_dir


def output_root(project_root: Path, session: str, run_dir: Path | None = None) -> Path:
    if run_dir is None:
        raise ValueError("An explicit --run-dir is required for marker alignment writes")
    return stage_output_root(project_root, run_dir, "mocap_camera_alignment", session, "from_marker")


def _write_manifest(
    out_dir: Path,
    date: str,
    session: str,
    markers: MarkerTrcMotion,
    frame_pairs: list[tuple[int, float, float]],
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
        "source_trc": str(markers.source_path),
        "skeleton_id": markers.skeleton_id,
        "marker_count": len(markers.marker_names),
        "marker_ids": list(markers.marker_ids),
        "mocap_axis_convention": "raw_trc_marker_global_coordinates",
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
