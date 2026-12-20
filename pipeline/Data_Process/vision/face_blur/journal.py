"""Durable per-frame outcomes and recovery for same-filesystem RGB replacement."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import stat
import time
import uuid

from Data_Process.dataset_maintenance.transaction import FileIdentity, MAINTENANCE_MARKER
from .plan import DIR_FLAGS, FILE_FLAGS, read_regular_at, strict_json, sync_directory

JOURNAL_NAME = "journal.sqlite3"
JOURNAL_SCHEMA = "tactile_face_blur_journal/v1"
CANDIDATE_NAME = re.compile(r"[0-9]{9}\.jpg")
SCHEMA = """
CREATE TABLE binding (id INTEGER PRIMARY KEY CHECK (id = 1), payload TEXT NOT NULL);
CREATE TABLE results (
    frame_id INTEGER PRIMARY KEY,
    target TEXT NOT NULL UNIQUE,
    state TEXT NOT NULL CHECK (state IN ('prepared', 'blurred', 'skipped_no_reliable_face', 'error')),
    reason TEXT,
    input_sha256 TEXT,
    mask_sha256 TEXT,
    output_sha256 TEXT,
    input_size INTEGER NOT NULL,
    output_size INTEGER,
    output_dev INTEGER,
    output_inode INTEGER,
    output_mtime_ns INTEGER,
    old_allocated INTEGER,
    output_allocated INTEGER,
    reclaimed_allocated INTEGER,
    metrics TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX results_state ON results(state, frame_id);
CREATE TABLE error_retries (
    frame_id INTEGER PRIMARY KEY,
    target TEXT NOT NULL,
    reason TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    mask_sha256 TEXT NOT NULL,
    metrics TEXT NOT NULL,
    recorded_at REAL NOT NULL
);
"""


class DriftError(RuntimeError):
    """Frozen input, candidate or transaction state changed unexpectedly."""


class SpaceError(RuntimeError):
    """The configured filesystem safety budget prevents further commits."""


@dataclass(frozen=True)
class FrameSpec:
    id: int
    key: str
    mask_key: str
    bbox: list[float]
    rgb: FileIdentity
    mask: FileIdentity
    rgb_allocated: int
    rgb_nlink: int
    expected_input_sha256: str | None = None
    expected_mask_sha256: str | None = None
    prior_skip_reason: str | None = None

    @property
    def space_stratum(self) -> str:
        _, date, _, _, camera, _ = self.key.split("/")
        return f"{date}/{camera}/{int(self.rgb_nlink > 1)}"

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> FrameSpec:
        def identity(prefix: str) -> FileIdentity:
            return FileIdentity(*(row[f"{prefix}_{field}"] for field in ("dev", "ino", "size", "mtime_ns")))

        parent = {}
        if "prior_skip_reason" in row.keys():
            parent = {name: row[name] for name in ("prior_skip_reason", "expected_input_sha256", "expected_mask_sha256")}
            if not parent["prior_skip_reason"] or any(
                not re.fullmatch("[0-9a-f]{64}", parent[name] or "")
                for name in ("expected_input_sha256", "expected_mask_sha256")
            ):
                raise DriftError(f"Incomplete parent skip binding: {row['key']}")
        return cls(row["id"], row["key"], row["mask_key"], json.loads(row["bbox_json"]),
                   identity("rgb"), identity("mask"), row["rgb_allocated"], row["rgb_nlink"], **parent)


@dataclass(frozen=True)
class InputFrame:
    spec: FrameSpec
    jpeg: bytes
    mask: bytes
    input_sha256: str
    mask_sha256: str


@dataclass
class Outcome:
    spec: FrameSpec
    input_sha256: str | None
    mask_sha256: str | None
    metrics: dict
    jpeg: bytes | None = None
    skip_reason: str | None = None
    error_reason: str | None = None


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scoped_parts(key: str) -> tuple[str, ...]:
    if not isinstance(key, str) or "\\" in key:
        raise ValueError(f"Invalid Dataset path: {key!r}")
    parts = PurePosixPath(key).parts
    if not parts or parts[0] != "rgb" or ".." in parts or "/".join(parts) != key:
        raise ValueError(f"Invalid Dataset path: {key!r}")
    return parts


@contextmanager
def directory_at(root_fd: int, parts: tuple[str, ...]):
    device = os.fstat(root_fd).st_dev
    descriptor = os.dup(root_fd)
    try:
        for part in parts:
            child = os.open(part, DIR_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
            if os.fstat(descriptor).st_dev != device:
                raise DriftError(f"Path crosses filesystem boundary: {'/'.join(parts)}")
        yield descriptor
    finally:
        os.close(descriptor)


@contextmanager
def media_parent(root_fd: int, key: str, *, for_mask: bool = False):
    parts = scoped_parts(key)
    if for_mask:
        valid = len(parts) == 7 and parts[4] == "human_masks" and parts[5] in ("1", "2", "3", "4")
        suffix = ".png"
    else:
        valid = len(parts) == 6 and parts[4] in ("1", "2", "3", "4")
        suffix = ".jpg"
    if not valid or not parts[-1].endswith(suffix):
        raise ValueError(f"Invalid formal media path: {key!r}")
    with directory_at(root_fd, parts[:-1]) as parent:
        yield parent, parts[-1]


def read_input(root_fd: int, spec: FrameSpec, max_bytes: int) -> InputFrame:
    with media_parent(root_fd, spec.key) as (parent, name):
        jpeg, _ = read_regular_at(parent, name, spec.rgb, max_bytes=max_bytes)
    with media_parent(root_fd, spec.mask_key, for_mask=True) as (parent, name):
        mask, _ = read_regular_at(parent, name, spec.mask, max_bytes=max_bytes)
    jpeg_hash, mask_hash = digest(jpeg), digest(mask)
    if spec.expected_input_sha256 not in (None, jpeg_hash) or spec.expected_mask_sha256 not in (None, mask_hash):
        raise DriftError(f"Bound source or human-mask digest changed: {spec.key}")
    return InputFrame(spec, jpeg, mask, jpeg_hash, mask_hash)


def read_metadata_hashes(root_fd: int, recording_key: str) -> tuple[str, str]:
    parts = scoped_parts(recording_key)
    if len(parts) != 4:
        raise ValueError(f"Invalid recording path: {recording_key!r}")
    with directory_at(root_fd, parts) as parent:
        return tuple(digest(read_regular_at(parent, name)[0]) for name in ("meta.json", "bbox.json"))


def _candidate_name(frame_id: int) -> str:
    name = f"{frame_id:09d}.jpg"
    if not CANDIDATE_NAME.fullmatch(name) or not frame_id:
        raise ValueError(f"Invalid frame ID: {frame_id}")
    return name


def _stat_regular(parent: int, name: str) -> os.stat_result:
    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode):
        raise DriftError(f"Expected a regular file: {name}")
    return info


def _get_xattr(fd: int, name: str) -> bytes | None:
    try:
        return os.getxattr(fd, name)
    except OSError as error:
        if error.errno in {errno.ENODATA, errno.ENOTSUP}:
            return None
        raise


class Publisher:
    """The unique SQLite and Dataset writer under the caller's exclusive root lock."""

    def __init__(self, root_fd: int, runtime: Path, binding: dict, *, spool_limit: int,
                 max_candidate_bytes: int):
        self.root_fd = root_fd
        self.runtime = runtime
        self.journal_path = runtime / JOURNAL_NAME
        self.spool = runtime / "spool"
        self.spool_limit = spool_limit
        self.max_candidate_bytes = max_candidate_bytes
        self.binding = binding
        self.database = None
        self.spool_fd = None
        self.owns_marker = False

    def __enter__(self):
        self.spool.mkdir(exist_ok=True)
        self.spool_fd = os.open(self.spool, DIR_FLAGS)
        try:
            if os.fstat(self.spool_fd).st_dev != os.fstat(self.root_fd).st_dev:
                raise DriftError("Candidate spool must be on the Dataset filesystem")
            if os.path.lexists(self.journal_path):
                info = self.journal_path.lstat()
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise DriftError(f"Invalid journal path: {self.journal_path}")
            self.database = sqlite3.connect(f"{self.journal_path.as_uri()}?mode=rwc", uri=True)
            self.database.row_factory = sqlite3.Row
            self.database.execute("PRAGMA journal_mode=WAL")
            self.database.execute("PRAGMA synchronous=FULL")
            if not self.database.execute("SELECT count(*) FROM sqlite_master WHERE name = 'binding'").fetchone()[0]:
                if self.read_marker() is not None:
                    raise DriftError("An existing maintenance marker requires its original journal")
                self.database.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
                payload = dict(self.binding, schema=JOURNAL_SCHEMA, transaction_id=uuid.uuid4().hex)
                self.database.execute("INSERT INTO binding VALUES (1, ?)", (json.dumps(payload, sort_keys=True),))
                self.database.commit()
                sync_directory(self.runtime)
            row = self.database.execute("SELECT payload FROM binding WHERE id = 1").fetchone()
            if row is None:
                raise DriftError(f"No run binding in journal: {self.journal_path}")
            recorded = json.loads(row["payload"])
            transaction_id = recorded.pop("transaction_id")
            if recorded != dict(self.binding, schema=JOURNAL_SCHEMA):
                raise DriftError("Journal binding differs from the frozen plan, algorithm or Dataset")
            self.marker_payload = {"transaction_id": transaction_id, "journal": str(self.journal_path)}
            actual = self.read_marker()
            if actual not in (None, self.marker_payload):
                raise DriftError("Dataset is maintained by another transaction")
            self.owns_marker = actual == self.marker_payload
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *_):
        try:
            if self.database is not None:
                self.database.close()
        finally:
            if self.spool_fd is not None:
                os.close(self.spool_fd)

    def read_marker(self) -> dict | None:
        try:
            marker, _ = read_regular_at(self.root_fd, MAINTENANCE_MARKER, max_bytes=65536)
        except FileNotFoundError:
            return None
        return strict_json(marker)

    def start_maintenance(self) -> None:
        if self.owns_marker:
            return
        name = ".maintenance-" + uuid.uuid4().hex
        file_fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.spool_fd)
        try:
            with os.fdopen(file_fd, "wb") as handle:
                handle.write(json.dumps(self.marker_payload, sort_keys=True).encode() + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.link(name, MAINTENANCE_MARKER, src_dir_fd=self.spool_fd, dst_dir_fd=self.root_fd,
                    follow_symlinks=False)
            self.owns_marker = True
            os.fsync(self.root_fd)
        finally:
            os.unlink(name, dir_fd=self.spool_fd)
            os.fsync(self.spool_fd)

    def finish_maintenance(self) -> None:
        if self.read_marker() != self.marker_payload:
            raise DriftError("Maintenance marker changed before completion")
        os.unlink(MAINTENANCE_MARKER, dir_fd=self.root_fd)
        os.fsync(self.root_fd)
        self.owns_marker = False

    def _require_maintenance(self) -> None:
        if not self.owns_marker:
            raise DriftError("Publisher does not own the Dataset maintenance marker")

    def _target_digest(self, parent: int, name: str, *, max_bytes: int | None = None) -> tuple[str, os.stat_result]:
        data, info = read_regular_at(parent, name, max_bytes=max_bytes or self.max_candidate_bytes)
        return digest(data), info

    def _stage(self, outcome: Outcome, name: str) -> os.stat_result:
        data = outcome.jpeg
        if not (data and len(data) <= self.max_candidate_bytes and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9"):
            raise DriftError(f"Invalid candidate stream or byte count: {outcome.spec.key}")
        with media_parent(self.root_fd, outcome.spec.key) as (parent, target):
            target_fd = os.open(target, FILE_FLAGS, dir_fd=parent)
            try:
                source = os.fstat(target_fd)
                if not stat.S_ISREG(source.st_mode) or FileIdentity.from_stat(source) != outcome.spec.rgb:
                    raise DriftError(f"Frozen image drift before staging: {outcome.spec.key}")
                acl = _get_xattr(target_fd, "system.posix_acl_access")
            finally:
                os.close(target_fd)

        descriptor = os.open(
            name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=self.spool_fd,
        )
        with os.fdopen(descriptor, "wb") as handle:
            candidate = os.fstat(descriptor)
            if (source.st_uid, source.st_gid) != (candidate.st_uid, candidate.st_gid):
                os.fchown(descriptor, source.st_uid, source.st_gid)
            os.fchmod(descriptor, stat.S_IMODE(source.st_mode))
            if acl is not None:
                os.setxattr(descriptor, "system.posix_acl_access", acl)
            elif _get_xattr(descriptor, "system.posix_acl_access") is not None:
                os.removexattr(descriptor, "system.posix_acl_access")
            if handle.write(data) != len(data):
                raise OSError(errno.ENOSPC, "Short write for staged JPEG", name)
            handle.flush()
            os.fsync(descriptor)
            written = os.fstat(descriptor)
            if written.st_size != len(data) or written.st_nlink != 1:
                raise DriftError(f"Incomplete or shared candidate: {outcome.spec.key}")
            return written

    def publish_batch(self, outcomes: list[Outcome]) -> dict:
        if not outcomes:
            return {"spool_peak_bytes": 0, "net_allocated_by_stratum": {}}
        self._require_maintenance()
        rows = []
        prepared = []
        block_size = os.fstatvfs(self.spool_fd).f_frsize
        projected = sum(((len(item.jpeg) + block_size - 1) // block_size) * block_size
                        for item in outcomes if item.jpeg is not None)
        if projected > self.spool_limit:
            raise SpaceError("Candidate batch exceeds configured spool budget")
        written_total = 0
        for outcome in outcomes:
            spec = outcome.spec
            name = _candidate_name(spec.id)
            output_hash, output = None, None
            if sum(action is not None for action in (outcome.jpeg, outcome.skip_reason, outcome.error_reason)) != 1:
                raise ValueError(f"Expected one result type for {spec.key}")
            if spec.prior_skip_reason and outcome.error_reason is None and (
                outcome.input_sha256 != spec.expected_input_sha256
                or outcome.mask_sha256 != spec.expected_mask_sha256
                or outcome.metrics.get("prior_skip_reason") != spec.prior_skip_reason
            ):
                raise DriftError(f"Outcome does not match the frozen parent skip: {spec.key}")
            if outcome.jpeg is not None:
                if not outcome.input_sha256 or not outcome.mask_sha256:
                    raise DriftError(f"Missing input identity for candidate: {spec.key}")
                output_hash = digest(outcome.jpeg)
                if output_hash == outcome.input_sha256:
                    raise DriftError(f"JPEG candidate equals the original: {spec.key}")
                output = self._stage(outcome, name)
                written_total += output.st_blocks * 512
                if written_total > self.spool_limit:
                    raise SpaceError("Allocated candidates exceed configured spool budget")
                state, reason = "prepared", None
                prepared.append((spec.id, spec))
            elif outcome.skip_reason:
                if not outcome.input_sha256 or not outcome.mask_sha256:
                    raise DriftError(f"Missing input identity for skipped frame: {spec.key}")
                with media_parent(self.root_fd, spec.key) as (parent, target):
                    original_hash, info = self._target_digest(parent, target, max_bytes=spec.rgb.size)
                if original_hash != outcome.input_sha256 or FileIdentity.from_stat(info) != spec.rgb:
                    raise DriftError(f"Original changed before recording skip: {spec.key}")
                state, reason = "skipped_no_reliable_face", outcome.skip_reason
            else:
                state, reason = "error", outcome.error_reason
            rows.append((
                spec.id, spec.key, state, reason, outcome.input_sha256, outcome.mask_sha256, output_hash,
                spec.rgb.size, output.st_size if output is not None else None,
                output.st_dev if output is not None else None, output.st_ino if output is not None else None,
                output.st_mtime_ns if output is not None else None,
                spec.rgb_allocated, output.st_blocks * 512 if output is not None else None,
                spec.rgb_allocated if output is not None and spec.rgb_nlink == 1 else 0,
                json.dumps(outcome.metrics, sort_keys=True, allow_nan=False, separators=(",", ":")), time.time(),
            ))
        if prepared:
            os.fsync(self.spool_fd)
        with self.database:
            self.database.executemany("INSERT INTO results VALUES (" + ",".join("?" * 17) + ")", rows)
        by_stratum = self._commit_prepared(prepared) if prepared else {}
        return {"spool_peak_bytes": written_total, "net_allocated_by_stratum": by_stratum}

    def _commit_prepared(self, prepared: list[tuple[int, FrameSpec]]) -> dict:
        updates = []
        target_parents = set()
        by_stratum = Counter()
        for frame_id, spec in prepared:
            row = self.database.execute("SELECT * FROM results WHERE frame_id = ?", (frame_id,)).fetchone()
            if row is None or row["state"] != "prepared" or row["target"] != spec.key:
                raise DriftError(f"Unexpected journal state: {spec.key}")
            expected_output = FileIdentity(row["output_dev"], row["output_inode"],
                                           row["output_size"], row["output_mtime_ns"])
            name = _candidate_name(frame_id)
            with media_parent(self.root_fd, spec.key) as (parent, target):
                current_hash, current_info = self._target_digest(
                    parent, target, max_bytes=max(spec.rgb.size, row["output_size"]),
                )
                if current_hash == row["output_sha256"]:
                    if FileIdentity.from_stat(current_info) != expected_output:
                        raise DriftError(f"Output bytes found on an unexpected inode: {spec.key}")
                    reclaimed = row["reclaimed_allocated"]
                elif current_hash == row["input_sha256"] and FileIdentity.from_stat(current_info) == spec.rgb:
                    try:
                        candidate_hash, candidate = self._target_digest(self.spool_fd, name)
                    except (OSError, ValueError) as error:
                        raise DriftError(f"Prepared candidate cannot be read: {spec.key}: {error}") from error
                    if (candidate_hash != row["output_sha256"] or candidate.st_nlink != 1
                            or FileIdentity.from_stat(candidate) != expected_output):
                        raise DriftError(f"Prepared candidate identity or hash changed: {spec.key}")
                    latest = _stat_regular(parent, target)
                    if FileIdentity.from_stat(latest) != spec.rgb or latest.st_ctime_ns != current_info.st_ctime_ns:
                        raise DriftError(f"Original changed immediately before replace: {spec.key}")
                    current_reclaimed = latest.st_blocks * 512 if latest.st_nlink == 1 else 0
                    # Keep recovery accounting conservative if another target shared this inode at freeze time.
                    reclaimed = min(current_reclaimed, row["reclaimed_allocated"])
                    if reclaimed != row["reclaimed_allocated"]:
                        with self.database:
                            self.database.execute(
                                "UPDATE results SET reclaimed_allocated = ? WHERE frame_id = ?", (reclaimed, frame_id),
                            )
                    os.replace(name, target, src_dir_fd=self.spool_fd, dst_dir_fd=parent)
                    if FileIdentity.from_stat(_stat_regular(parent, target)) != expected_output:
                        raise DriftError(f"Replacement inode differs: {spec.key}")
                else:
                    raise DriftError(f"Target does not equal the frozen input or prepared output: {spec.key}")
                by_stratum[spec.space_stratum] += row["output_allocated"] - reclaimed
                updates.append((time.time(), frame_id))
                target_parents.add(scoped_parts(spec.key)[:-1])
        for parts in target_parents:
            with directory_at(self.root_fd, parts) as parent:
                os.fsync(parent)
        os.fsync(self.spool_fd)
        self._finish_prepared(updates)
        return dict(by_stratum)

    def _finish_prepared(self, updates: list[tuple[float, int]]) -> None:
        with self.database:
            self.database.executemany(
                "UPDATE results SET state = 'blurred', updated_at = ? WHERE frame_id = ? AND state = 'prepared'",
                updates,
            )

    def recover(self, plan: sqlite3.Connection) -> None:
        self._require_maintenance()
        for row in self.database.execute(
            "SELECT frame_id,target,input_sha256,mask_sha256,metrics FROM results "
            "WHERE state = 'skipped_no_reliable_face'",
        ):
            frame = plan.execute("SELECT * FROM frames WHERE id = ? AND eligible = 1", (row["frame_id"],)).fetchone()
            if frame is None or row["target"] != frame["key"] or not re.fullmatch("[0-9a-f]{64}", row["input_sha256"] or ""):
                raise DriftError(f"Skipped result is not bound to the frozen plan: {row['target']}")
            spec = FrameSpec.from_row(frame)
            if spec.prior_skip_reason and (
                (row["input_sha256"], row["mask_sha256"])
                != (spec.expected_input_sha256, spec.expected_mask_sha256)
                or json.loads(row["metrics"]).get("prior_skip_reason") != spec.prior_skip_reason
            ):
                raise DriftError(f"Recovered skip does not bind the original first-pass bytes: {spec.key}")
            with media_parent(self.root_fd, spec.key) as (parent, name):
                if FileIdentity.from_stat(_stat_regular(parent, name)) != spec.rgb:
                    raise DriftError(f"Skipped source identity changed on recovery: {spec.key}")
        prepared = []
        for row in self.database.execute("SELECT frame_id FROM results WHERE state = 'prepared' ORDER BY frame_id"):
            state = plan.execute("SELECT * FROM frames WHERE id = ? AND eligible = 1", (row["frame_id"],)).fetchone()
            if state is None:
                raise DriftError(f"Prepared frame is outside the frozen plan: {row['frame_id']}")
            prepared.append((row["frame_id"], FrameSpec.from_row(state)))
        if prepared:
            self._commit_prepared(prepared)
        self.clean_spool()

    def clean_spool(self) -> None:
        self._require_maintenance()
        if self.database.execute("SELECT 1 FROM results WHERE state = 'prepared' LIMIT 1").fetchone():
            raise DriftError("Prepared candidates must be reconciled before cleaning the spool")
        for name in os.listdir(self.spool_fd):
            if not (CANDIDATE_NAME.fullmatch(name) or re.fullmatch(r"\.maintenance-[0-9a-f]{32}", name)):
                raise DriftError(f"Unmanaged file in candidate spool: {name}")
            info = _stat_regular(self.spool_fd, name)
            if info.st_nlink != 1 and not name.startswith(".maintenance-"):
                raise DriftError(f"Shared candidate in spool: {name}")
            os.unlink(name, dir_fd=self.spool_fd)
        os.fsync(self.spool_fd)

    def retry_errors(self, plan: sqlite3.Connection) -> dict:
        """Reschedule at most one still-original error attempt per frame."""
        self._require_maintenance()
        last_id = 0
        counts = {"rescheduled": 0, "still_unreadable": 0, "retry_limit_reached": 0}
        while True:
            errors = self.database.execute(
                """SELECT r.*, e.frame_id AS prior_retry FROM results r
                   LEFT JOIN error_retries e ON e.frame_id = r.frame_id
                   WHERE r.state = 'error' AND r.frame_id > ? ORDER BY r.frame_id LIMIT 128""",
                (last_id,),
            ).fetchall()
            if not errors:
                return counts
            retries = []
            for row in errors:
                if row["prior_retry"] is not None:
                    counts["retry_limit_reached"] += 1
                    continue
                frame = plan.execute("SELECT * FROM frames WHERE id = ? AND eligible = 1", (row["frame_id"],)).fetchone()
                if frame is None or row["target"] != frame["key"]:
                    raise DriftError(f"Error result is not bound to the frozen plan: {row['target']}")
                try:
                    parsed = read_input(self.root_fd, FrameSpec.from_row(frame), self.max_candidate_bytes)
                except (OSError, ValueError, DriftError):
                    counts["still_unreadable"] += 1
                    continue
                if (row["input_sha256"] not in (None, parsed.input_sha256)
                        or row["mask_sha256"] not in (None, parsed.mask_sha256)):
                    raise DriftError(f"An error source or mask changed before retry: {row['target']}")
                retries.append((row["frame_id"], row["target"], row["reason"], parsed.input_sha256,
                                parsed.mask_sha256, row["metrics"], time.time()))
            with self.database:
                self.database.executemany("INSERT INTO error_retries VALUES (?,?,?,?,?,?,?)", retries)
                self.database.executemany("DELETE FROM results WHERE frame_id = ? AND state = 'error'",
                                          ((row[0],) for row in retries))
            counts["rescheduled"] += len(retries)
            last_id = errors[-1]["frame_id"]

    def counts(self) -> dict:
        rows = self.database.execute("SELECT state, count(*) AS total FROM results GROUP BY state")
        totals = {"blurred": 0, "skipped_no_reliable_face": 0, "error": 0, "prepared": 0}
        totals.update({row["state"]: row["total"] for row in rows})
        return totals
