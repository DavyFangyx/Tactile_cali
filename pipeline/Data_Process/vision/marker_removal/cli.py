"""CLI for offset marker removal with DeepFillv2."""

from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))
    __package__ = "Data_Process.vision.marker_removal"

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path

from Data_Process.vision.alignment_review import load_selection
from Data_Process.common.sources import resolve_run_dir, resolve_target_sources

from .config import (
    DEFAULT_CHECKPOINT,
    DEFAULT_METHOD_ID,
    METHOD_IDS,
    RemovalConfig,
    get_method,
)
from .pipeline import finalize_remove_session, prepare_remove_session, run_validation_session
from .workers import resolve_devices, run_camera_jobs_on_devices


from Data_Process.common.sources import DEFAULT_PROJECT_ROOT


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)

    project_root = Path(args.project_root).resolve()
    sources = resolve_target_sources(project_root, args.target, limit=args.limit)
    if not sources:
        raise SystemExit(f"No sessions selected for {args.target!r}")
    sessions = [source.session_id for source in sources]
    source_dates = {source.session_id: source.date for source in sources}
    run_dir = resolve_run_dir(project_root, args.run_dir)
    selection = load_selection(project_root, run_dir, sessions=sessions, required=True)
    if args.mocap_time_shift is not None and args.mocap_time_shift != selection["mocap_time_shift"]:
        raise ValueError("--mocap-time-shift conflicts with the alignment selection")
    args.mocap_time_shift = selection["mocap_time_shift"]
    config = RemovalConfig(
        project_root=project_root,
        run_dir=run_dir,
        method=get_method(args.method),
        command=args.command,
        visual_frame=args.visual_frame,
        frame_count=args.frame_count,
        stride=1 if args.stride is None else args.stride,
        fps=args.fps,
        checkpoint=project_root / DEFAULT_CHECKPOINT,
        device=args.device,
        batch_size=args.batch_size,
        resume=args.resume,
        mocap_time_shift_s=args.mocap_time_shift,
        human_mask_source=args.human_mask_source,
        calibration_root=Path(selection["calibration_root"]),
    )

    if args.command == "remove":
        run_remove(sessions, source_dates, config, args)
        return

    failures: list[tuple[str, Exception]] = []
    for session in sessions:
        try:
            date = args.date or source_dates[session]
            output_dir = run_validation_session(session, date, config)
            print(f"[marker-removal] {session}: output={output_dir}", flush=True)
        except Exception as exc:
            failures.append((session, exc))
            print(f"[ERROR] {session}: {exc}", file=sys.stderr, flush=True)
            if len(sessions) == 1:
                raise
    if failures:
        details = "; ".join(f"{session}: {exc}" for session, exc in failures)
        raise SystemExit(f"{len(failures)} session(s) failed: {details}")


def run_remove(
    sessions: list[str],
    source_dates: dict[str, str],
    config: RemovalConfig,
    args: argparse.Namespace,
) -> None:
    if not config.checkpoint.is_file():
        raise SystemExit(f"Required DeepFillv2 Places365 checkpoint does not exist: {config.checkpoint}")
    session_dates = {session: args.date or source_dates[session] for session in sessions}
    jobs = []
    for session in sessions:
        date = session_dates[session]
        prepare_remove_session(session, date, config)
        for camera_id in (1, 2, 3, 4):
            jobs.append({"session": session, "date": date, "camera_id": camera_id})

    devices = resolve_devices(args.device, args.gpu_ids, args.max_gpus, args.gpu_min_free_gb, args.gpu_max_util)
    results = run_camera_jobs_on_devices(jobs, devices, config)

    by_session: dict[str, list[dict[str, object]]] = defaultdict(list)
    for result in results:
        by_session[str(result["session"])].append(result)
    for session in sessions:
        output_dir = finalize_remove_session(session, session_dates[session], config, by_session[session], devices)
        print(f"[marker-removal] {session}: output={output_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove true session-TRC skeleton markers with the validated offset repair-mask method "
            "and DeepFillv2 Places365 ROI inpainting."
        ),
    )
    parser.add_argument("target", help="Group, session, all, or a + joined list")
    parser.add_argument("command", choices=("remove", "validation"))
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--date", default=None, help="Optional date assertion; otherwise inferred from the resolved session")
    parser.add_argument("--run-dir", default=None, help="Isolated preprocessing run root")
    parser.add_argument(
        "--method",
        choices=METHOD_IDS,
        default=DEFAULT_METHOD_ID,
        help="Validated marker-removal method; default: method_1_offset",
    )
    parser.add_argument("--mocap-time-shift", type=float, default=None)
    parser.add_argument("--human-mask-source", default="run",
                        help="run: current run only; canonical: project canonical masks; otherwise a mask root containing session/camera/image.png (relative to project-root)")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N sessions for group targets")
    parser.add_argument("--visual-frame", type=int, default=None, help="Start visual frame; default: reviewed alignment start")
    parser.add_argument("--frame-count", type=int, default=None, help="Selected frame count; default: full synchronized range")
    parser.add_argument("--stride", type=int, default=None, help="Frame stride; default: 1")
    parser.add_argument("--fps", type=float, default=10.0, help="Validation MP4 FPS")
    parser.add_argument("--device", default="cuda", help="Device for single-device remove runs: cuda:0, cuda, cpu, or auto")
    parser.add_argument("--gpu-ids", default="auto", help="Comma-separated GPU ids/devices, or 'auto', for multi-device remove runs")
    parser.add_argument("--max-gpus", type=int, default=4, help="Use at most N GPUs when --gpu-ids is provided")
    parser.add_argument("--gpu-min-free-gb", type=float, default=12.0, help="Auto GPU selection free-memory threshold")
    parser.add_argument("--gpu-max-util", type=float, default=20.0, help="Auto GPU selection utilization threshold")
    parser.add_argument("--batch-size", type=int, default=8, help="DeepFillv2 ROI batch size per worker")
    parser.add_argument("--resume", action="store_true", help="Reuse verified RGB/mask pairs with matching inputs and contract")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not args.run_dir:
        raise SystemExit("An explicit --run-dir is required; choose a new preprocessing run")
    project_root = Path(args.project_root)
    if not project_root.is_dir():
        raise SystemExit(f"--project-root does not exist: {project_root}")
    if args.mocap_time_shift is not None and not math.isfinite(args.mocap_time_shift):
        raise SystemExit("--mocap-time-shift must be finite")
    if not args.human_mask_source.strip():
        raise SystemExit("--human-mask-source must not be empty")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer")
    if args.visual_frame is not None and args.visual_frame < 0:
        raise SystemExit("--visual-frame must be non-negative")
    if args.frame_count is not None and args.frame_count <= 0:
        raise SystemExit("--frame-count must be a positive integer")
    if args.stride is not None and args.stride <= 0:
        raise SystemExit("--stride must be a positive integer")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if not 1 <= args.max_gpus <= 4:
        raise SystemExit("--max-gpus must be in [1, 4]")
    if args.gpu_min_free_gb < 0:
        raise SystemExit("--gpu-min-free-gb must be non-negative")
    if not 0 <= args.gpu_max_util <= 100:
        raise SystemExit("--gpu-max-util must be in [0, 100]")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")


if __name__ == "__main__":
    main()
