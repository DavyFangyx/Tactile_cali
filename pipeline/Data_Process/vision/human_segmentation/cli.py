"""Command-line orchestration for four-camera RGB human masks."""

from __future__ import annotations

# Allow absolute script execution without relying on the caller's working directory.
if __package__ in (None, ""):
    import sys
    from pathlib import Path as _BootstrapPath
    sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[3]))
    __package__ = "Data_Process.vision.human_segmentation"

import argparse
import json
import multiprocessing as mp
import queue
import sys
import traceback
from pathlib import Path
from typing import Any

from Data_Process.common.storage import capture_output_scopes, restore_output_scopes
from Data_Process.vision.alignment_review import load_selection
from Data_Process.common.sources import (
    SessionIdentity,
    resolve_compute_devices,
    resolve_run_dir,
    resolve_target_identities,
)

from .constants import (
    CAMERA_IDS,
    DEFAULT_PROJECT_ROOT,
    DEFAULT_PROMPT,
    FAILURE_FIELDS,
    INDEX_FIELDS,
)
from .frames import output_root, select_frame_records
from .outputs import write_csv, write_manifest, write_quad_overlay_video, write_sample_overlays
from .rows import failure_row, index_key, read_index
from .sam31 import Sam31VideoTracker
from .segmentation import segment_camera_sequence


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    validate_args(args)
    project_root = Path(args.project_root)
    sources = resolve_target_identities(project_root, args.target, limit=args.limit)
    if not sources:
        raise SystemExit(f"No sessions found for target {args.target!r}")
    args.run_dir = resolve_run_dir(project_root, args.run_dir)

    if args.purpose == "masks":
        run_masks_for_sessions(project_root, sources, args)
        return

    failures: list[tuple[str, Exception]] = []
    for source in sources:
        session = source.session_id
        try:
            date = args.date or source.date
            run_validation(project_root, date, session, args)
        except Exception as exc:
            failures.append((session, exc))
            print(f"[ERROR] {session}: {exc}", file=sys.stderr)
            if len(sources) == 1:
                raise
    if failures:
        details = "; ".join(f"{session}: {exc}" for session, exc in failures)
        raise SystemExit(f"{len(failures)} session(s) failed: {details}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate and validate four-camera RGB human masks.")
    parser.add_argument("target", help="Group, session, all, or a + joined list")
    parser.add_argument("purpose", choices=("masks", "validation"))
    parser.add_argument("--project-root", default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--date", default=None, help="Optional override; otherwise inferred from session")
    parser.add_argument("--run-dir", default=None, help="Isolated run output root")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N sessions for group targets")
    parser.add_argument("--stride", type=int, default=None, help="Frame stride; default: masks=1, validation=4")
    parser.add_argument("--visual-frame", type=int, default=None, help="Start visual frame; default: reviewed alignment start")
    parser.add_argument("--frame-count", type=int, default=None, help="Number of selected visual frames")
    parser.add_argument(
        "--clip-frame-count",
        "--clip-count",
        dest="clip_frame_count",
        type=int,
        default=500,
        help="Maximum selected frames per SAM3.1 video tracking clip for masks; default: 500",
    )
    parser.add_argument(
        "--clip-init-search",
        type=int,
        default=30,
        help="Frames to scan from each clip start when SAM3.1 cannot initialize on the first frame; default: 30",
    )

    parser.add_argument("--model-dir", default=None, help="SAM3.1 model directory; default: <project-root>/models/sam3.1")
    parser.add_argument("--checkpoint", default=None, help="Optional SAM3.1 checkpoint path")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, help="Text prompt used for human segmentation")
    parser.add_argument("--conf", type=float, default=0.35, help="SAM3.1 confidence threshold")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-gpus", type=int, default=4, help="Use at most N GPUs for mask generation; capped at 4")
    parser.add_argument(
        "--gpu-ids",
        default="auto",
        help="Comma-separated GPU ids/devices for masks, or 'auto' to select idle GPUs with nvidia-smi",
    )
    parser.add_argument("--gpu-min-free-gb", type=float, default=12.0, help="Auto GPU selection free-memory threshold")
    parser.add_argument("--gpu-max-util", type=float, default=20.0, help="Auto GPU selection utilization threshold")
    parser.add_argument("--postprocess", choices=("none", "clean"), default="clean")
    parser.add_argument("--min-area-ratio", type=float, default=0.001)
    parser.add_argument("--max-area-ratio", type=float, default=0.90)
    parser.add_argument("--resume", action="store_true", help="Preserve indexed masks and exact bbox/conf; replay clips containing missing masks")

    parser.add_argument("--fps", type=float, default=40.0, help="Validation video FPS")
    parser.add_argument("--alpha", type=float, default=0.45, help="Mask overlay alpha for validation/sample images")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    project_root = Path(args.project_root)
    if not project_root.exists():
        raise SystemExit(f"--project-root does not exist: {project_root}")
    if args.purpose == "masks" and not args.run_dir:
        raise SystemExit("masks requires --run-dir; use a new isolated output directory")
    if args.model_dir is None:
        args.model_dir = str(project_root / "models" / "sam3.1")
    if args.limit is not None and args.limit <= 0:
        raise SystemExit("--limit must be a positive integer")
    if args.stride is not None and args.stride <= 0:
        raise SystemExit("--stride must be a positive integer")
    if args.visual_frame is not None and args.visual_frame < 0:
        raise SystemExit("--visual-frame must be non-negative")
    if args.frame_count is not None and args.frame_count <= 0:
        raise SystemExit("--frame-count must be a positive integer")
    if args.clip_frame_count <= 0:
        raise SystemExit("--clip-frame-count must be a positive integer")
    if args.clip_init_search < 0:
        raise SystemExit("--clip-init-search must be non-negative")
    if not args.prompt.strip():
        raise SystemExit("--prompt must not be empty")
    if not 1 <= args.max_gpus <= 4:
        raise SystemExit("--max-gpus must be in [1, 4]")
    if args.gpu_min_free_gb < 0:
        raise SystemExit("--gpu-min-free-gb must be non-negative")
    if not 0 <= args.gpu_max_util <= 100:
        raise SystemExit("--gpu-max-util must be in [0, 100]")
    if not 0.0 <= args.conf <= 1.0:
        raise SystemExit("--conf must be in [0, 1]")
    if args.fps <= 0:
        raise SystemExit("--fps must be positive")
    if not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be in [0, 1]")
    if not 0.0 < args.min_area_ratio < args.max_area_ratio <= 1.0:
        raise SystemExit("--min-area-ratio and --max-area-ratio must satisfy 0 < min < max <= 1")
    if args.checkpoint is not None:
        checkpoint = Path(args.checkpoint)
        if not checkpoint.exists():
            raise SystemExit(f"--checkpoint does not exist: {checkpoint}")
    if args.purpose == "masks" and not Path(args.model_dir).exists():
        raise SystemExit(f"--model-dir does not exist: {args.model_dir}")


def validate_resume_contract(output_dir: Path, date: str, session: str, args: argparse.Namespace) -> None:
    path = output_dir / "segmentation_manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Resume requires a readable segmentation manifest: {path}; use a new run directory") from exc
    if not isinstance(payload, dict) or payload.get("session") != session or payload.get("date") != date:
        raise ValueError(f"Resume manifest identity differs for {date}/{session}: {path}")
    previous = payload.get("command_args")
    fields = ("clip_frame_count", "clip_init_search", "prompt", "model_dir", "checkpoint", "conf",
              "postprocess", "min_area_ratio", "max_area_ratio", "stride", "visual_frame", "frame_count",
              "project_root")
    if not isinstance(previous, dict) or any(field not in previous for field in fields):
        raise ValueError(f"Resume manifest lacks required command_args: {path}; use a new run directory")
    changed = []
    for field in fields:
        old, new = previous[field], getattr(args, field)
        if field == "stride":
            old, new = 1 if old is None else old, 1 if new is None else new
        if old != (str(new) if isinstance(new, Path) else new):
            changed.append(field)
    if changed:
        raise ValueError(f"Resume parameters differ: {', '.join(changed)}; use a new run directory")


def run_masks_for_sessions(project_root: Path, sources: list[SessionIdentity], args: argparse.Namespace) -> None:
    load_selection(project_root, args.run_dir, sessions=[source.session_id for source in sources], required=True)
    session_payloads: dict[str, dict[str, Any]] = {}
    jobs: list[dict[str, Any]] = []

    for source in sources:
        session = source.session_id
        date = args.date or source.date
        output_dir = output_root(project_root, session, args.run_dir)
        records = select_frame_records(
            project_root,
            date,
            session,
            output_dir,
            stride=args.stride if args.stride is not None else 1,
            visual_frame=args.visual_frame,
            frame_count=args.frame_count,
        )
        if not records:
            raise ValueError(f"No frames selected for {session}")
        index_path = output_dir / "masks_index.csv"
        if not args.resume and (index_path.exists() or any(record.mask_path.exists() for record in records)):
            raise FileExistsError(f"Existing masks/index in {output_dir}; use --resume or a new run directory")
        if args.resume and (
            index_path.exists() or (output_dir / "segmentation_manifest.json").exists()
            or any(any((output_dir / str(camera)).glob("*.png")) for camera in CAMERA_IDS)
        ):
            validate_resume_contract(output_dir, date, session, args)
            if not index_path.is_file():
                raise ValueError(f"Resume requires an existing mask index: {index_path}; use a new run directory")
        existing_rows = read_index(index_path) if args.resume else {}
        if any(key[:2] != (date, session) for key in existing_rows):
            raise ValueError(f"Index date/session differs from {date}/{session}: {index_path}")

        for camera_id in CAMERA_IDS:
            (output_dir / str(camera_id)).mkdir(parents=True, exist_ok=True)
        (output_dir / "overlays_sample").mkdir(parents=True, exist_ok=True)

        by_camera = {camera_id: [record for record in records if record.camera_id == camera_id] for camera_id in CAMERA_IDS}
        session_payloads[session] = {
            "date": date,
            "output_dir": output_dir,
            "records": records,
            "index_rows": existing_rows,
        }
        for camera_id in CAMERA_IDS:
            camera_records = by_camera[camera_id]
            if camera_records:
                jobs.append({"session": session, "camera_id": camera_id, "records": camera_records,
                             "existing_rows": {key: row for key, row in existing_rows.items() if key[2] == camera_id}})

    if not jobs:
        raise ValueError("No camera sequences selected for mask generation")

    devices = resolve_mask_devices(args)
    args.actual_devices = list(devices)
    print(
        f"[batch] sessions={len(session_payloads)} camera_jobs={len(jobs)} devices={','.join(devices)}",
        flush=True,
    )
    results = run_mask_jobs_on_devices(jobs, devices, args)

    for result in results:
        payload = session_payloads[result["session"]]
        payload["index_rows"].update((index_key(row), row) for row in result["index_rows"])

    for session in (source.session_id for source in sources):
        payload = session_payloads[session]
        output_dir = payload["output_dir"]
        records = payload["records"]
        index_rows = sorted(
            payload["index_rows"].values(),
            key=lambda row: (int(row["visual_frame"]), int(row["camera"])),
        )
        failure_rows = [
            {**{field: row[field] for field in FAILURE_FIELDS if field != "reason"}, "reason": row["status"]}
            for row in index_rows if row["status"] not in {"ok", "skipped_existing"}
        ]
        fields = list(dict.fromkeys(INDEX_FIELDS + [field for row in index_rows for field in row]))
        write_csv(output_dir / "masks_index.csv", fields, index_rows)
        write_csv(output_dir / "failures.csv", FAILURE_FIELDS, failure_rows)
        write_sample_overlays(output_dir, records, args.alpha)
        write_manifest(output_dir, project_root, payload["date"], session, args, records, index_rows, failure_rows)
        print(
            f"[masks] {session}: frames={len(records)} failures={len(failure_rows)} output={output_dir}",
            flush=True,
        )


def run_mask_jobs_on_devices(
    jobs: list[dict[str, Any]],
    devices: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    ctx = mp.get_context("spawn")
    job_queue = ctx.Queue()
    result_queue = ctx.Queue()
    worker_config = mask_worker_config(args)

    for job in jobs:
        job_queue.put(job)
    for _ in devices:
        job_queue.put(None)

    workers = [
        ctx.Process(
            target=mask_worker_main,
            args=(worker_id, device, worker_config, job_queue, result_queue),
            daemon=False,
        )
        for worker_id, device in enumerate(devices)
    ]
    for worker in workers:
        worker.start()

    results: list[dict[str, Any]] = []
    errors: list[str] = []
    try:
        while len(results) < len(jobs) and not errors:
            try:
                result = result_queue.get(timeout=10)
            except queue.Empty:
                if not any(worker.is_alive() for worker in workers):
                    errors.append("All mask workers exited before completing every camera job")
                    break
                continue

            if result.get("type") == "worker_error":
                errors.append(
                    f"worker={result['worker_id']} device={result['device']} error={result['error']}\n"
                    f"{result['traceback']}"
                )
                break

            results.append(result)
            print(
                f"[batch] done {len(results)}/{len(jobs)} "
                f"{result['session']} cam{result['camera_id']} "
                f"device={result['device']} failures={len(result['failure_rows'])}",
                flush=True,
            )
    finally:
        if errors:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
        for worker in workers:
            worker.join()

    if errors:
        raise RuntimeError("; ".join(errors))
    return results


def mask_worker_main(worker_id, device, config, job_queue, result_queue):
    with restore_output_scopes(config.get("output_scopes", ())):
        _mask_worker_main(worker_id, device, config, job_queue, result_queue)


def _mask_worker_main(
    worker_id: int,
    device: str,
    config: dict[str, Any],
    job_queue,
    result_queue,
) -> None:
    try:
        tracker = Sam31VideoTracker(
            model_dir=Path(config["model_dir"]),
            checkpoint=Path(config["checkpoint"]) if config["checkpoint"] else None,
            device=device,
            prompt=config["prompt"],
            confidence_threshold=config["conf"],
        )
        while True:
            job = job_queue.get()
            if job is None:
                return
            session = job["session"]
            camera_id = job["camera_id"]
            records = job["records"]
            try:
                camera_rows = segment_camera_sequence(
                    tracker,
                    records,
                    resume=config["resume"],
                    postprocess=config["postprocess"],
                    min_area_ratio=config["min_area_ratio"],
                    max_area_ratio=config["max_area_ratio"],
                    clip_frame_count=config["clip_frame_count"],
                    clip_init_search=config["clip_init_search"],
                    existing_rows=job["existing_rows"],
                )
                camera_failures = [
                    failure_row(record, str(row["status"]))
                    for record, row in zip(records, camera_rows, strict=True)
                    if row["status"] not in {"ok", "skipped_existing"}
                ]
                result_queue.put(
                    {
                        "type": "job_result",
                        "worker_id": worker_id,
                        "device": device,
                        "session": session,
                        "camera_id": camera_id,
                        "index_rows": camera_rows,
                        "failure_rows": camera_failures,
                    }
                )
            except Exception:
                result_queue.put(
                    {
                        "type": "worker_error",
                        "worker_id": worker_id,
                        "device": device,
                        "error": f"{session} cam{camera_id} failed",
                        "traceback": traceback.format_exc(),
                    }
                )
                return
    except Exception as exc:
        result_queue.put(
            {
                "type": "worker_error",
                "worker_id": worker_id,
                "device": device,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )


def mask_worker_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "project_root": str(getattr(args, "project_root", DEFAULT_PROJECT_ROOT)),
        "output_scopes": capture_output_scopes(),
        "model_dir": args.model_dir,
        "checkpoint": args.checkpoint,
        "prompt": args.prompt,
        "conf": args.conf,
        "resume": args.resume,
        "postprocess": args.postprocess,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "clip_frame_count": args.clip_frame_count,
        "clip_init_search": args.clip_init_search,
    }


def resolve_mask_devices(args: argparse.Namespace) -> list[str]:
    return resolve_compute_devices(
        args.device,
        args.gpu_ids,
        args.max_gpus,
        args.gpu_min_free_gb,
        args.gpu_max_util,
    )


def run_validation(project_root: Path, date: str, session: str, args: argparse.Namespace) -> None:
    load_selection(project_root, args.run_dir, sessions=[session])
    output_dir = output_root(project_root, session, args.run_dir)
    records = select_frame_records(
        project_root,
        date,
        session,
        output_dir,
        stride=args.stride if args.stride is not None else 4,
        visual_frame=args.visual_frame,
        frame_count=args.frame_count,
    )
    missing = [record for record in records if not record.mask_path.exists()]
    if missing:
        examples = ", ".join(str(record.mask_path) for record in missing[:8])
        raise FileNotFoundError(f"Missing {len(missing)} mask(s); examples: {examples}")
    video_path = output_dir / "dynamic" / "quad_mask_overlay.mp4"
    write_quad_overlay_video(video_path, records, args.fps, args.alpha)
    (output_dir / "validation_manifest.json").write_text(
        json.dumps({"session": session, "date": date,
                    "frame_count": len({record.visual_frame for record in records}),
                    "outputs": {"video": str(video_path.resolve())}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[validation] {session}: frames={len(records) // 4} video={video_path}", flush=True)


if __name__ == "__main__":
    main()
