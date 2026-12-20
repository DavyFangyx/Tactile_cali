"""Prepare independent same-filesystem copies and summarize full-path CUDA benchmarks."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from .journal import FrameSpec, digest, directory_at, read_input, scoped_parts
from .plan import PLAN_DB, canonical_directory, check_separate, dataset_lock, freeze_plan, read_regular_at, strict_json, write_json
from .runner import load_frozen_plan
from .round2_plan import ROUND2_PLAN_SCHEMA, freeze_round2_fixture


def _write_copy(path: Path, data: bytes) -> None:
    with path.open("xb") as target:
        if target.write(data) != len(data):
            raise OSError(f"Short fixture write: {path}")
        target.flush()
        os.fsync(target.fileno())


def prepare(dataset: Path, run_root: Path, keys_path: Path, rounds: list[str]) -> dict:
    dataset, run_root = canonical_directory(dataset), canonical_directory(run_root)
    check_separate(dataset, run_root)
    target = run_root / "benchmarks"
    target.mkdir(exist_ok=True)
    canonical_directory(target)
    if not rounds or len(rounds) != len(set(rounds)) or any(
        not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name) or os.path.lexists(target / name) for name in rounds
    ):
        raise ValueError("Each benchmark round must have a distinct new name")
    keys = strict_json(keys_path.read_bytes())["keys"]
    if (not isinstance(keys, list) or not 1 <= len(keys) <= 1024
            or not all(isinstance(key, str) for key in keys) or len(set(keys)) != len(keys)):
        raise ValueError("Benchmark keys must be a unique, bounded list")

    plan, receipt = load_frozen_plan(run_root / "plan", None)
    started = time.monotonic()
    requested = {}
    source_bytes = 0
    reading_seconds = 0
    writing_seconds = 0
    copied = {}
    with closing(plan), dataset_lock(dataset, exclusive=False) as root_fd:
        info = os.fstat(root_fd)
        if [str(dataset), info.st_dev, info.st_ino] != [
            receipt["dataset_root"], receipt["dataset_device"], receipt["dataset_inode"],
        ]:
            raise ValueError("Benchmark source differs from the frozen Dataset")
        if os.path.lexists(dataset / ".dataset-maintenance.json"):
            raise ValueError("Cannot copy benchmark inputs during Dataset maintenance")
        for key in keys:
            row = plan.execute(
                """SELECT f.*,r.key AS recording_key,r.meta_sha256,r.bbox_sha256
                   FROM frames f JOIN recordings r ON r.id=f.recording_id
                   WHERE f.key=? AND f.eligible=1""", (key,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Benchmark frame does not belong to the formal plan: {key}")
            requested.setdefault(row["recording_key"], []).append(row)
        for name in rounds:
            fixture = target / name / "dataset"
            fixture.mkdir(parents=True)
            execution = target / name / "execution"
            for recording, rows in requested.items():
                destination = fixture / recording
                destination.mkdir(parents=True)
                for camera in range(1, 5):
                    (destination / str(camera)).mkdir()
                    (destination / "human_masks" / str(camera)).mkdir(parents=True)
                with directory_at(root_fd, scoped_parts(recording)) as descriptor:
                    meta = read_regular_at(descriptor, "meta.json")[0]
                    bbox = read_regular_at(descriptor, "bbox.json")[0]
                if digest(meta) != rows[0]["meta_sha256"] or digest(bbox) != rows[0]["bbox_sha256"]:
                    raise ValueError(f"Benchmark source metadata changed: {recording}")
                box_data = strict_json(bbox)
                boxes = box_data["bbox_xyxy_normalized"]
                box_data["bbox_xyxy_normalized"] = {
                    row["key"][len(recording) + 1:]: boxes[row["key"][len(recording) + 1:]]
                    for row in rows
                }
                _write_copy(destination / "meta.json", meta)
                write_json(destination / "bbox.json", box_data)
                for row in rows:
                    tick = time.monotonic()
                    item = read_input(root_fd, FrameSpec.from_row(row), 8 << 20)
                    reading_seconds += time.monotonic() - tick
                    source_bytes += len(item.jpeg) + len(item.mask)
                    tick = time.monotonic()
                    _write_copy(fixture / item.spec.key, item.jpeg)
                    _write_copy(fixture / item.spec.mask_key, item.mask)
                    writing_seconds += time.monotonic() - tick
                    if (fixture / item.spec.key).stat().st_ino == item.spec.rgb.ino:
                        raise ValueError(f"Fixture image unexpectedly links to the source: {item.spec.key}")
            if receipt["schema"] == ROUND2_PLAN_SCHEMA:
                result = freeze_round2_fixture(
                    fixture, execution / "plan", run_root / "plan" / PLAN_DB, receipt,
                    expected_frames=len(keys), expected_recordings=len(requested),
                )
            else:
                result = freeze_plan(fixture, execution / "plan", expected_frames=len(keys),
                                     expected_recordings=len(requested))
            if result["status"] != "pass":
                raise ValueError(f"Benchmark fixture failed its plan: {fixture}")
            copied[name] = {"dataset": str(fixture), "plan_sha256": result["plan_sha256"],
                            "run_root": str(execution)}
    report = {
        "source_plan_sha256": receipt["plan_sha256"], "images_per_round": len(keys),
        "recordings_per_round": len(requested), "rounds": copied, "elapsed_seconds": time.monotonic() - started,
        "file_reads_bytes": source_bytes, "file_writes_fsync_bytes": source_bytes,
        "source_read_and_hash_seconds": reading_seconds, "independent_writes_fsync_seconds": writing_seconds,
        "source_read_and_hash_mib_s": source_bytes / (1 << 20) / reading_seconds,
        "independent_writes_fsync_mib_s": source_bytes / (1 << 20) / writing_seconds,
    }
    label = "_".join(rounds)
    write_json(target / f"PREPARED_{label}.json", report)
    return report


def summarize(run_root: Path, rounds: list[str], *, output_path: Path | None = None) -> dict:
    root = canonical_directory(run_root)
    plan, receipt = load_frozen_plan(root / "plan", None)
    results = {}
    baseline_results = None
    with closing(plan):
        for name in rounds:
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", name):
                raise ValueError(f"Invalid result round: {name}")
            runtime = canonical_directory(root / "benchmarks" / name / "execution" / "runtime")
            with closing(sqlite3.connect(f"{(runtime / 'journal.sqlite3').as_uri()}?mode=ro", uri=True)) as rows:
                rows.row_factory = sqlite3.Row
                terminal = strict_json((runtime / "attempt01" / "TERMINAL.json").read_bytes())
                exit_code = int((runtime / "attempt01" / "EXIT_CODE").read_text())
                if exit_code != 0 or not terminal.get("verification", {}).get("verified"):
                    raise ValueError(f"Benchmark did not complete and verify: {name}")
                measured = {}
                frame_results = {}
                for row in rows.execute("SELECT target,state,reason,output_sha256,output_allocated FROM results"):
                    frame_results[row["target"]] = (row["state"], row["reason"], row["output_sha256"])
                    spec = plan.execute(
                        """SELECT substr(key,5,8) AS date,camera,rgb_nlink,rgb_allocated
                           FROM frames WHERE key = ? AND eligible = 1""", (row["target"],),
                    ).fetchone()
                    if spec is None:
                        raise ValueError(f"Benchmark result not from formal plan: {row['target']}")
                    key = (f"{spec['date']}/{spec['camera']}", spec["rgb_nlink"] > 1)
                    summary = measured.setdefault(key, {"images": 0, "blurred": 0, "net_bytes": 0})
                    summary["images"] += 1
                    if row["state"] == "blurred":
                        summary["blurred"] += 1
                        reclaimed = spec["rgb_allocated"] if spec["rgb_nlink"] == 1 else 0
                        summary["net_bytes"] += row["output_allocated"] - reclaimed
                projections = {}
                for key, totals in receipt["by_date_camera"].items():
                    linked = totals["rgb_nlink_gt1"]
                    for is_linked, count in ((False, totals["rgb"] - linked), (True, linked)):
                        if not count:
                            continue
                        sample = measured.get((key, is_linked))
                        if sample is None:
                            raise ValueError(f"Benchmark is missing a formal stratum: {key}, nlink>1={is_linked}")
                        projections[f"{key}/{int(is_linked)}"] = {
                            **sample, "population": count,
                            "projected_net_bytes": round(count * sample["net_bytes"] / sample["images"]),
                        }
                total = sum(row["projected_net_bytes"] for row in projections.values())
                # Credit no negative strata in the conservative pre-launch capacity estimate.
                conservative = sum(max(0, row["projected_net_bytes"]) for row in projections.values())
                if baseline_results is None:
                    baseline_results = frame_results
                if set(frame_results) != set(baseline_results):
                    raise ValueError(f"Benchmark round used different frame keys: {name}")
                differences = [key for key, result in frame_results.items() if result != baseline_results[key]]
                results[name] = {
                    "measured_full_dataset_net_allocated_bytes": total,
                    "estimated_growth_bytes": conservative,
                    "strata": projections,
                    "terminal": str(runtime / "attempt01" / "TERMINAL.json"),
                    "blurred": terminal["blurred"], "skipped": terminal["skipped_no_reliable_face"],
                    "images_per_second": terminal["images_per_second"],
                    "steady_commit_images_per_second": terminal["steady_commit_images_per_second"],
                    "first_commit_seconds": terminal["first_commit_seconds"], "gpu_sampled_peaks": terminal["gpu_sampled_peaks"],
                    "worker_pool_start_to_ready_seconds": terminal["worker_pool_start_to_ready_seconds"],
                    "publication_wall_seconds": terminal.get("publication_wall_seconds"),
                    "mean_worker_timing_seconds": terminal.get("mean_worker_timing_seconds"),
                    "spool_peak_bytes": terminal["spool_peak_bytes"], "schedule": terminal["schedule"],
                    "inference_batch": terminal["inference_batch"], "exit_code": exit_code,
                    "result_differences_from_first_round": differences,
                }
    report = {"source_plan_sha256": receipt["plan_sha256"], "rounds": results}
    write_json(output_path or root / "benchmarks" / "BENCHMARK_SUMMARY.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    copy = actions.add_parser("prepare")
    copy.add_argument("--dataset", type=Path, required=True)
    copy.add_argument("--keys", type=Path, required=True)
    for item in (copy, actions.add_parser("summarize")):
        item.add_argument("--run-root", type=Path, required=True)
        item.add_argument("--rounds", nargs="+", required=True)
    args = parser.parse_args()
    result = (prepare(args.dataset, args.run_root, args.keys, args.rounds) if args.action == "prepare"
              else summarize(args.run_root, args.rounds))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
