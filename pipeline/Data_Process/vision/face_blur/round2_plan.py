"""Freeze the original-byte skips of a verified first-pass transaction."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time

from Data_Process.dataset_maintenance.transaction import MAINTENANCE_MARKER
from .journal import read_metadata_hashes
from .plan import (
    DIR_FLAGS, PLAN_DB, PLAN_SCHEMA, PLAN_SUMMARY, SCHEMA, canonical_directory, check_separate,
    dataset_lock, freeze_plan, recording_keys, sha256_file, strict_json, sync_directory, write_json,
)

ROUND2_PLAN_SCHEMA = "tactile_face_blur_round2_plan/v1"
ROUND2_AUXILIARY_SCHEMA = """
ALTER TABLE frames ADD COLUMN prior_skip_reason TEXT;
ALTER TABLE frames ADD COLUMN expected_input_sha256 TEXT;
ALTER TABLE frames ADD COLUMN expected_mask_sha256 TEXT;
CREATE TABLE protected_frames (
    id INTEGER PRIMARY KEY,
    recording_id INTEGER NOT NULL REFERENCES recordings(id),
    key TEXT NOT NULL UNIQUE,
    camera INTEGER NOT NULL,
    rgb_dev INTEGER NOT NULL, rgb_ino INTEGER NOT NULL, rgb_size INTEGER NOT NULL, rgb_mtime_ns INTEGER NOT NULL,
    rgb_sha256 TEXT NOT NULL
);
CREATE INDEX protected_frames_recording ON protected_frames(recording_id);
"""


def immutable_sqlite(path: Path) -> str:
    path = path.absolute()
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected finalized regular SQLite snapshot: {path}")
    # Opening a clean WAL-mode database for reading may create an empty WAL and SHM.
    for extension in ("-wal", "-journal"):
        sidecar = Path(str(path) + extension)
        if os.path.lexists(sidecar) and (sidecar.is_symlink() or not sidecar.is_file() or sidecar.stat().st_size):
            raise ValueError(f"Uncheckpointed SQLite snapshot: {sidecar}")
    return f"{path.as_uri()}?mode=ro&immutable=1"


@contextmanager
def _new_plan(plan_dir: Path):
    plan_dir.parent.mkdir(parents=True, exist_ok=True)
    canonical_directory(plan_dir.parent)
    plan_dir.mkdir(exist_ok=True)
    canonical_directory(plan_dir)
    descriptor = os.open(plan_dir, DIR_FLAGS)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(os.path.lexists(plan_dir / name) for name in (PLAN_DB, PLAN_SUMMARY)):
            raise ValueError(f"Plan already exists or requires inspection: {plan_dir}")
        temporary_fd, temporary = tempfile.mkstemp(prefix=".round2-plan-", dir=plan_dir)
        os.close(temporary_fd)
        scratch = Path(temporary)
        try:
            with closing(sqlite3.connect(scratch.as_uri(), uri=True)) as connection:
                connection.execute("PRAGMA synchronous=FULL")
                connection.execute("PRAGMA foreign_keys=ON")
                connection.executescript(SCHEMA + ROUND2_AUXILIARY_SCHEMA)
                yield connection
            with scratch.open("rb") as handle:
                os.fsync(handle.fileno())
            os.link(scratch, plan_dir / PLAN_DB)
            sync_directory(plan_dir)
        finally:
            scratch.unlink(missing_ok=True)
    finally:
        os.close(descriptor)


def _settings(connection: sqlite3.Connection, payload: dict) -> None:
    connection.execute("INSERT INTO settings VALUES (1, ?)", (json.dumps(payload, sort_keys=True),))


def _publish_plan_receipt(plan_dir: Path, payload: dict) -> dict:
    receipt = dict(payload, plan_sha256=sha256_file(plan_dir / PLAN_DB))
    write_json(plan_dir / PLAN_SUMMARY, receipt)
    return receipt


def _metadata_identity(dataset: Path, root_fd: int, connection: sqlite3.Connection) -> int:
    parent = {
        key: (meta, bbox)
        for key, meta, bbox in connection.execute("SELECT key,meta_sha256,bbox_sha256 FROM recordings")
    }
    if set(recording_keys(dataset)) != set(parent):
        raise ValueError("Dataset recording membership differs from the first-pass plan")
    for key, expected in parent.items():
        if read_metadata_hashes(root_fd, key) != expected:
            raise ValueError(f"Dataset recording metadata or bbox changed after the first pass: {key}")
    return 2 * len(parent)


def _parent_receipts(parent: Path, attempt: str, expected_frames: int, expected_skips: int) -> tuple[dict, dict]:
    if not (attempt.startswith("attempt") and attempt[7:].isdecimal()):
        raise ValueError("Parent attempt must be a numbered attempt")
    if not 0 < expected_skips < expected_frames:
        raise ValueError("Second pass requires a strict subset of the first pass")

    plan_path = parent / "plan" / PLAN_DB
    journal_path = parent / "runtime" / "journal.sqlite3"
    terminal_directory = parent / "runtime" / attempt
    terminal_path = terminal_directory / "TERMINAL.json"
    p4_path = parent / "validation" / "P4_VERIFICATION.json"
    for path in (plan_path, journal_path):
        immutable_sqlite(path)
    plan_receipt = strict_json((parent / "plan" / PLAN_SUMMARY).read_bytes())
    terminal = strict_json(terminal_path.read_bytes())
    p4 = strict_json(p4_path.read_bytes())
    source = {
        "kind": "verified_first_pass_skips",
        "run_root": str(parent), "attempt": attempt,
        "plan": str(plan_path), "plan_sha256": sha256_file(plan_path),
        "journal": str(journal_path), "journal_sha256": sha256_file(journal_path),
        "terminal": str(terminal_path), "terminal_sha256": sha256_file(terminal_path),
        "p4": str(p4_path), "p4_sha256": sha256_file(p4_path),
    }
    verification = terminal.get("verification", {})
    counts = {
        "eligible": expected_frames, "blurred": expected_frames - expected_skips,
        "skipped_no_reliable_face": expected_skips, "error": 0, "pending": 0, "prepared": 0,
    }
    if (
        plan_receipt.get("schema") != PLAN_SCHEMA or plan_receipt.get("status") != "pass"
        or not (source["plan_sha256"] == plan_receipt.get("plan_sha256")
                == terminal.get("plan_sha256") == p4.get("frozen_plan_sha256"))
        or int((terminal_directory / "EXIT_CODE").read_text()) != 0
        or terminal.get("exit_code") != 0 or terminal.get("state") != "completed_with_skips"
        or terminal.get("maintenance_marker") is not False
        or not verification.get("verified") or not verification.get("online_input_decode_and_candidate_checks")
        or verification.get("terminal_frame_bindings_verified") != expected_frames
        or verification.get("rgb_name_count") != expected_frames
        or p4.get("status") != "pass" or p4.get("journal") != str(journal_path)
        or p4.get("maintenance_marker_present") is not False
        or any(terminal.get(key) != value or p4.get("counts", {}).get(key) != value for key, value in counts.items())
    ):
        raise ValueError("Parent plan, successful terminal or independent P4 evidence did not match the authorized scope")
    source.update(counts, transaction_id=p4["transaction_id"])
    return plan_receipt, source


def _counts(connection: sqlite3.Connection) -> tuple[dict, dict, dict]:
    population = Counter(dict.fromkeys((
        "rgb", "eligible", "ineligible", "bbox", "human_masks", "rgb_logical_bytes", "rgb_allocated_bytes",
        "rgb_nlink_gt1", "rgb_nlink_gt1_allocated_bytes", "rgb_reclaimable_allocated_bytes",
    ), 0))
    by_date_camera = {}
    for day, camera, count, size, allocated, linked, linked_allocated in connection.execute(
        """SELECT substr(key,5,8),camera,count(*),sum(rgb_size),sum(rgb_allocated),
                  sum(rgb_nlink>1),sum(CASE WHEN rgb_nlink>1 THEN rgb_allocated ELSE 0 END)
           FROM frames GROUP BY 1,2"""
    ):
        by_date_camera[f"{day}/{camera}"] = {
            "rgb": count, "eligible": count, "rgb_nlink_gt1": linked,
            "rgb_allocated_bytes": allocated,
        }
        population.update({
            "rgb": count, "eligible": count, "bbox": count, "human_masks": count,
            "rgb_logical_bytes": size, "rgb_allocated_bytes": allocated, "rgb_nlink_gt1": linked,
            "rgb_nlink_gt1_allocated_bytes": linked_allocated,
            "rgb_reclaimable_allocated_bytes": allocated - linked_allocated,
        })
    population["recordings"] = connection.execute("SELECT count(*) FROM recordings").fetchone()[0]
    priors = dict(connection.execute("SELECT prior_skip_reason,count(*) FROM frames GROUP BY prior_skip_reason"))
    return dict(population), by_date_camera, priors


def freeze_round2_plan(dataset: Path, plan_dir: Path, parent_run: Path, *,
                       parent_attempt: str = "attempt03", expected_frames: int = 729059,
                       expected_skips: int = 460269) -> dict:
    started = time.monotonic()
    dataset, parent_run = canonical_directory(dataset), canonical_directory(parent_run)
    plan_dir = plan_dir.absolute()
    check_separate(dataset, plan_dir)
    check_separate(parent_run, plan_dir)
    parent, source = _parent_receipts(parent_run, parent_attempt, expected_frames, expected_skips)
    with dataset_lock(dataset, exclusive=False) as root_fd:
        info = os.fstat(root_fd)
        if (os.path.lexists(dataset / MAINTENANCE_MARKER)
                or [str(dataset), info.st_dev, info.st_ino] != [
                    parent.get("dataset_root"), parent.get("dataset_device"), parent.get("dataset_inode")]):
            raise ValueError("Parent Dataset identity changed or another maintenance transaction is active")
        with _new_plan(plan_dir) as connection:
            connection.execute("ATTACH DATABASE ? AS parent", (immutable_sqlite(Path(source["plan"])),))
            connection.execute("ATTACH DATABASE ? AS previous", (immutable_sqlite(Path(source["journal"])),))
            parent_db = json.loads(connection.execute("SELECT payload FROM parent.settings WHERE id=1").fetchone()[0])
            if parent_db != {key: value for key, value in parent.items() if key != "plan_sha256"}:
                raise ValueError("Parent plan settings differ from its receipt")
            binding = json.loads(connection.execute("SELECT payload FROM previous.binding WHERE id=1").fetchone()[0])
            if (binding.get("plan_sha256") != source["plan_sha256"]
                    or binding.get("transaction_id") != source["transaction_id"]
                    or binding.get("dataset_root") != [str(dataset), info.st_dev, info.st_ino]):
                raise ValueError("Parent journal binding did not match the Dataset or prior acceptance")
            invalid = connection.execute(
                """SELECT count(*) FROM parent.frames f LEFT JOIN previous.results r ON r.frame_id=f.id
                   WHERE f.eligible!=1 OR r.frame_id IS NULL OR r.target IS NOT f.key OR r.input_size IS NOT f.rgb_size
                   OR r.state NOT IN ('blurred','skipped_no_reliable_face')
                   OR length(coalesce(r.input_sha256,''))!=64 OR r.input_sha256 GLOB '*[^0-9a-f]*'
                   OR length(coalesce(r.mask_sha256,''))!=64 OR r.mask_sha256 GLOB '*[^0-9a-f]*'
                   OR (r.state='skipped_no_reliable_face' AND (
                       coalesce(r.reason,'')='' OR r.output_sha256 IS NOT NULL OR r.output_inode IS NOT NULL
                       OR r.output_size IS NOT NULL))
                   OR (r.state='blurred' AND (
                       length(coalesce(r.output_sha256,''))!=64 OR r.output_sha256 GLOB '*[^0-9a-f]*'
                       OR r.output_inode IS NULL OR r.output_dev IS NOT f.rgb_dev
                       OR r.output_size IS NULL OR r.output_size<=0 OR r.output_mtime_ns IS NULL))"""
            ).fetchone()[0]
            if (invalid or connection.execute("SELECT count(*) FROM parent.frames").fetchone()[0] != expected_frames
                    or connection.execute("SELECT count(*) FROM previous.results").fetchone()[0] != expected_frames):
                raise ValueError(f"Parent plan-to-journal membership or terminal identity failed: {invalid} invalid rows")

            with connection:
                connection.execute("INSERT INTO recordings SELECT * FROM parent.recordings")
                connection.execute(
                    """INSERT INTO frames SELECT f.*,r.reason,r.input_sha256,r.mask_sha256
                       FROM parent.frames f JOIN previous.results r ON r.frame_id=f.id
                       WHERE r.state='skipped_no_reliable_face' ORDER BY f.id"""
                )
                connection.execute(
                    """INSERT INTO protected_frames
                       SELECT f.id,f.recording_id,f.key,f.camera,r.output_dev,r.output_inode,
                              r.output_size,r.output_mtime_ns,r.output_sha256
                       FROM parent.frames f JOIN previous.results r ON r.frame_id=f.id
                       WHERE r.state='blurred' ORDER BY f.id"""
                )
                counts, by_date_camera, prior_reasons = _counts(connection)
                protected = connection.execute("SELECT count(*) FROM protected_frames").fetchone()[0]
                if counts["eligible"] != expected_skips or protected != expected_frames - expected_skips:
                    raise ValueError("Exact first-pass state counts did not match the approved partition")
                checked_metadata = _metadata_identity(dataset, root_fd, connection)
                storage = os.fstatvfs(root_fd)
                payload = {
                    "schema": ROUND2_PLAN_SCHEMA, "status": "pass", "issue_count": 0,
                    "dataset_root": str(dataset), "dataset_device": info.st_dev, "dataset_inode": info.st_ino,
                    "dataset_free_bytes_after_enumeration": storage.f_bavail * storage.f_frsize,
                    "counts": counts, "by_date_camera": by_date_camera,
                    "prior_skip_reasons": prior_reasons, "parent": source,
                    "full_rgb_count": expected_frames, "protected_parent_blur_count": protected,
                    "metadata_hash_count": checked_metadata,
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                }
                _settings(connection, payload)
        return _publish_plan_receipt(plan_dir, payload)


def freeze_round2_fixture(dataset: Path, plan_dir: Path, source_plan: Path, source_receipt: dict, *,
                          expected_frames: int, expected_recordings: int) -> dict:
    """Freeze isolated copies of second-pass frame bytes for end-to-end benchmarking."""
    dataset = canonical_directory(dataset)
    plan_dir = plan_dir.absolute()
    check_separate(dataset, plan_dir)
    check_separate(dataset, Path(source_receipt["dataset_root"]))
    if source_receipt["schema"] != ROUND2_PLAN_SCHEMA or source_receipt["parent"]["kind"] != "verified_first_pass_skips":
        raise ValueError("Benchmark source must be the original-byte second-pass plan")

    plan_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".copy-inventory-", dir=plan_dir.parent) as scratch:
        scan = Path(scratch)
        copied = freeze_plan(dataset, scan, expected_frames=expected_frames, expected_recordings=expected_recordings)
        if copied["status"] != "pass":
            raise ValueError("Copied fixture inventory failed")
        with _new_plan(plan_dir) as connection:
            connection.execute("ATTACH DATABASE ? AS copied", (immutable_sqlite(scan / PLAN_DB),))
            connection.execute("ATTACH DATABASE ? AS source", (immutable_sqlite(source_plan),))
            with connection:
                connection.execute("INSERT INTO recordings SELECT * FROM copied.recordings")
                connection.execute(
                    """INSERT INTO frames SELECT f.*,s.prior_skip_reason,s.expected_input_sha256,s.expected_mask_sha256
                       FROM copied.frames f JOIN source.frames s ON s.key=f.key
                       WHERE f.eligible=1 AND f.rgb_size=s.rgb_size AND f.mask_size=s.mask_size
                       AND f.bbox_json=s.bbox_json ORDER BY f.id""",
                )
                counts, by_date_camera, reasons = _counts(connection)
                if counts["eligible"] != expected_frames:
                    raise ValueError("Benchmark fixture includes a frame outside the second-pass scope or changed annotation")
                payload = {
                    **{key: value for key, value in copied.items() if key != "plan_sha256"},
                    "schema": ROUND2_PLAN_SCHEMA, "counts": counts, "by_date_camera": by_date_camera,
                    "prior_skip_reasons": reasons, "full_rgb_count": expected_frames, "protected_parent_blur_count": 0,
                    "parent": {
                        "kind": "isolated_fixture_from_verified_skips",
                        "round2_source_plan": str(source_plan),
                        "round2_source_plan_sha256": source_receipt["plan_sha256"],
                    },
                }
                _settings(connection, payload)
        return _publish_plan_receipt(plan_dir, payload)
