"""Frozen, same-filesystem maintenance moves for an existing dataset.

SQLite records each batch's intent before any rename. On recovery, the frozen
file identities determine which moves actually happened. The dataset directory
flock serializes writers across build roots, and the persistent marker tells
readers that the dataset can be between versions until verification succeeds.
"""

from __future__ import annotations

from collections import OrderedDict
from contextlib import closing, contextmanager
import ctypes
from dataclasses import dataclass
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile
import time
from typing import Callable, Iterable
import uuid


MAINTENANCE_MARKER = ".dataset-maintenance.json"
_CONTROL = "transaction"
_JOURNAL = "journal.sqlite3"
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
_RENAME_NOREPLACE = 1
_NONREGULAR = object()


class TransactionError(RuntimeError):
    """The frozen plan, journal or filesystem state prevents a safe move."""


@dataclass(frozen=True)
class FileIdentity:
    dev: int
    ino: int
    size: int
    mtime_ns: int

    @classmethod
    def capture(cls, path: Path) -> FileIdentity:
        info = Path(path).lstat()
        if not stat.S_ISREG(info.st_mode):
            raise TransactionError(f"Expected a regular file: {path}")
        return cls.from_stat(info)

    @classmethod
    def from_stat(cls, info: os.stat_result) -> FileIdentity:
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


@dataclass(frozen=True)
class Move:
    source: Path
    destination: Path
    identity: FileIdentity
    sha256: str | None = None


def _rename(source_fd: int, source: str, destination_fd: int, destination: str) -> None:
    """Use Linux renameat2 so a racing destination can never be overwritten."""
    if _renameat2(source_fd, os.fsencode(source), destination_fd, os.fsencode(destination),
                  _RENAME_NOREPLACE) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), source, None, destination)


_renameat2 = ctypes.CDLL(None, use_errno=True).renameat2
_renameat2.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
_renameat2.restype = ctypes.c_int


def _identity(row: sqlite3.Row) -> FileIdentity:
    return FileIdentity(row["dev"], row["ino"], row["size"], row["mtime_ns"])


class _Filesystem:
    def __init__(self, dataset_fd: int, build_fd: int, roots: dict[str, Path]):
        self.root_fds = {"D": dataset_fd, "B": build_fd}
        self.roots = roots
        self.device = os.fstat(dataset_fd).st_dev
        self.parents: OrderedDict[str, int] = OrderedDict()

    def close(self) -> None:
        for descriptor in self.parents.values():
            os.close(descriptor)
        self.parents.clear()

    def display(self, key: str) -> Path:
        return self.roots[key[0]] / key[2:]

    def parent(self, key: str, *, create: bool = False) -> int | None:
        parent = key.rsplit("/", 1)[0]
        if len(parent) == 1:
            return self.root_fds[parent]
        if parent in self.parents:
            self.parents.move_to_end(parent)
            return self.parents[parent]

        root = key[0]
        descriptor = os.dup(self.root_fds[root])
        try:
            for component in parent[2:].split("/"):
                try:
                    child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
                except FileNotFoundError:
                    if root == "B" and not create:
                        return None
                    if root == "D":
                        raise TransactionError(f"Missing dataset directory: {self.display(key).parent}") from None
                    os.mkdir(component, dir_fd=descriptor)
                    os.fsync(descriptor)
                    child = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
                if os.fstat(descriptor).st_dev != self.device:
                    raise TransactionError(f"Path crosses filesystem boundary: {self.display(key)}")
            self.parents[parent] = descriptor
            descriptor = None
            if len(self.parents) > 128:
                _, expired = self.parents.popitem(last=False)
                os.close(expired)
            return self.parents[parent]
        except OSError as error:
            raise TransactionError(f"Cannot open directory for {self.display(key)}: {error}") from error
        finally:
            if descriptor is not None:
                os.close(descriptor)

    def identity(self, key: str) -> FileIdentity | object | None:
        descriptor = self.parent(key)
        if descriptor is None:
            return None
        try:
            info = os.stat(key.rsplit("/", 1)[-1], dir_fd=descriptor, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            return _NONREGULAR
        return FileIdentity.from_stat(info)

    def check(self, key: str, expected: FileIdentity | None) -> None:
        actual = self.identity(key)
        if actual == expected:
            return
        if expected is None:
            raise TransactionError(f"Destination conflict: {self.display(key)}")
        raise TransactionError(f"Frozen file identity changed or missing: {self.display(key)}")

    def check_hash(self, key: str, expected: FileIdentity, digest: str, *, sync: bool = False) -> None:
        parent = self.parent(key)
        if parent is None:
            raise TransactionError(f"Missing file for digest check: {self.display(key)}")
        descriptor = os.open(key.rsplit("/", 1)[-1], _FILE_FLAGS, dir_fd=parent)
        with os.fdopen(descriptor, "rb") as handle:
            if FileIdentity.from_stat(os.fstat(descriptor)) != expected:
                raise TransactionError(f"Frozen file identity changed: {self.display(key)}")
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
            if actual != digest or FileIdentity.from_stat(os.fstat(descriptor)) != expected:
                raise TransactionError(f"Frozen file digest changed: {self.display(key)}")
            if sync:
                os.fsync(descriptor)

    def move(self, source: str, destination: str, identity: FileIdentity, digest: str | None) -> None:
        self.check(source, identity)
        self.check(destination, None)
        if digest is not None:
            self.check_hash(source, identity, digest, sync=True)
        source_fd = self.parent(source)
        destination_fd = self.parent(destination, create=True)
        assert source_fd is not None and destination_fd is not None
        try:
            _rename(source_fd, source.rsplit("/", 1)[-1], destination_fd, destination.rsplit("/", 1)[-1])
        except OSError as error:
            raise TransactionError(f"Cannot move {self.display(source)} to {self.display(destination)}: {error}") from error
        self.check(destination, identity)

    def sync_parents(self, moved: Iterable[sqlite3.Row]) -> None:
        # Each touched directory is committed once per batch instead of once per file.
        parents = {row[key].rsplit("/", 1)[0]: row[key] for row in moved for key in ("source", "destination")}
        for key in parents.values():
            descriptor = self.parent(key)
            assert descriptor is not None
            os.fsync(descriptor)


_SCHEMA = """
CREATE TABLE run (
    id TEXT PRIMARY KEY,
    roots TEXT NOT NULL,
    state TEXT NOT NULL,
    total INTEGER NOT NULL,
    applied INTEGER NOT NULL,
    pending_low INTEGER,
    pending_high INTEGER,
    verification_required INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL
);
CREATE TABLE moves (
    seq INTEGER PRIMARY KEY,
    source TEXT NOT NULL UNIQUE,
    destination TEXT NOT NULL UNIQUE,
    dev INTEGER NOT NULL,
    ino INTEGER NOT NULL,
    size INTEGER NOT NULL,
    mtime_ns INTEGER NOT NULL,
    sha256 TEXT,
    applied INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX moves_by_state ON moves(applied, seq);
"""


class Transaction:
    """Freeze a repeatable sequence of moves between explicit dataset/build roots.

    Dataset destination directories must exist. Archive directories may be
    created inside the build root. A path can be vacated and filled once, in
    that order. A move of a build candidate into the dataset requires a digest.
    An optional verification callback runs under the writer lock, before the
    terminal state is committed and the maintenance marker is removed.
    """

    def __init__(self, dataset_root: Path, build_root: Path, *, batch_size: int = 4096):
        self.dataset_root = Path(dataset_root).absolute()
        self.build_root = Path(build_root).absolute()
        if self.dataset_root.is_relative_to(self.build_root) or self.build_root.is_relative_to(self.dataset_root):
            raise TransactionError("Dataset and build roots must be disjoint")
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size
        self.roots = {"D": self.dataset_root, "B": self.build_root}
        self.marker = self.dataset_root / MAINTENANCE_MARKER
        self.control = self.build_root / _CONTROL
        self.journal = self.control / _JOURNAL

    @contextmanager
    def _filesystem(self, *, shared: bool = False):
        descriptors = []
        try:
            for path in (self.dataset_root, self.build_root):
                if path.resolve(strict=True) != path:
                    raise TransactionError(f"Root must be an existing canonical directory: {path}")
                descriptors.append(os.open(path, _DIRECTORY_FLAGS))
            dataset_fd, build_fd = descriptors
            if os.fstat(dataset_fd).st_dev != os.fstat(build_fd).st_dev:
                raise TransactionError("Dataset and build must use the same filesystem")
            try:
                fcntl.flock(dataset_fd, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise TransactionError(f"Dataset maintenance lock is held: {self.dataset_root}") from error
            with closing(_Filesystem(dataset_fd, build_fd, self.roots)) as filesystem:
                yield filesystem
        finally:
            for descriptor in reversed(descriptors):
                os.close(descriptor)

    def _root_identity(self, fs: _Filesystem) -> str:
        identities = {}
        for label, root in self.roots.items():
            info = os.fstat(fs.root_fds[label])
            identities[label] = [str(root), info.st_dev, info.st_ino]
        return json.dumps(identities, sort_keys=True)

    def _key(self, path: Path) -> str:
        path = Path(path)
        if not path.is_absolute() or ".." in path.parts or "\0" in str(path):
            raise TransactionError(f"Move path must be absolute and canonical: {path}")
        for label, root in self.roots.items():
            if path.is_relative_to(root) and path != root:
                relative = path.relative_to(root)
                reserved = MAINTENANCE_MARKER if label == "D" else _CONTROL
                if relative.parts[0] == reserved:
                    raise TransactionError(f"Move path is reserved for transaction state: {path}")
                return f"{label}/{relative.as_posix()}"
        raise TransactionError(f"Move path is outside dataset and build roots: {path}")

    def _freeze_rows(self, operations: Iterable[Move]):
        for sequence, operation in enumerate(operations, 1):
            source, destination = self._key(operation.source), self._key(operation.destination)
            identity, digest = operation.identity, operation.sha256
            if source == destination or (source[0] == destination[0] == "B"):
                raise TransactionError(f"Invalid move: {operation.source} to {operation.destination}")
            if identity.size < 0 or identity.ino <= 0:
                raise TransactionError(f"Invalid frozen identity: {operation.source}")
            if digest is None and source[0] == "B":
                raise TransactionError(f"Build candidate requires SHA-256: {operation.source}")
            if digest is not None and not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise TransactionError(f"Invalid SHA-256: {operation.source}")
            yield sequence, source, destination, identity.dev, identity.ino, identity.size, identity.mtime_ns, digest

    def freeze(self, operations: Iterable[Move]) -> dict:
        """Atomically save a streamed operation plan without changing the dataset."""
        with self._filesystem() as fs:
            if self._marker_payload(fs) is not None:
                raise TransactionError(f"Dataset already has a maintenance marker: {self.marker}")
            self.control.mkdir(exist_ok=True)
            if self.control.resolve(strict=True) != self.control:
                raise TransactionError(f"Transaction control directory is a symlink: {self.control}")
            if os.path.lexists(self.journal):
                raise TransactionError(f"Frozen plan already exists: {self.journal}")

            descriptor, temporary = tempfile.mkstemp(prefix=".plan-", dir=self.control)
            os.close(descriptor)
            try:
                with closing(sqlite3.connect(temporary)) as database:
                    database.execute("PRAGMA synchronous = FULL")
                    database.executescript(_SCHEMA)
                    with database:
                        try:
                            database.executemany(
                                "INSERT INTO moves VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)", self._freeze_rows(operations),
                            )
                        except sqlite3.IntegrityError as error:
                            raise TransactionError(f"Duplicate source or destination in frozen plan: {error}") from error
                        invalid = database.execute("""
                            SELECT original.source FROM moves AS original
                            JOIN moves AS incoming ON incoming.destination = original.source
                            WHERE original.seq >= incoming.seq OR
                                (original.dev = incoming.dev AND original.ino = incoming.ino)
                            LIMIT 1
                        """).fetchone()
                        if invalid:
                            raise TransactionError(f"Conflicting plan order or hardlink at {fs.display(invalid[0])}")
                        invalid = database.execute("""
                            SELECT archive.destination FROM moves AS archive
                            WHERE archive.destination >= 'B/' AND archive.destination < 'B0' AND EXISTS (
                                SELECT 1 FROM moves AS nested
                                WHERE nested.destination >= archive.destination || '/'
                                    AND nested.destination < archive.destination || '0'
                            ) LIMIT 1
                        """).fetchone()
                        if invalid:
                            raise TransactionError(f"Archive file would be a directory: {fs.display(invalid[0])}")
                        total, = database.execute("SELECT count(*) FROM moves").fetchone()
                        database.execute(
                            "INSERT INTO run (id, roots, state, total, applied, updated_at) VALUES (?, ?, 'frozen', ?, 0, ?)",
                            (uuid.uuid4().hex, self._root_identity(fs), total, time.time()),
                        )
                os.link(temporary, self.journal, follow_symlinks=False)
            finally:
                os.unlink(temporary)
            descriptor = os.open(self.control, _DIRECTORY_FLAGS)
            try:
                os.fsync(descriptor)
                os.fsync(fs.root_fds["B"])
            finally:
                os.close(descriptor)
        return self.status()

    def _connect(self, *, readonly: bool = False) -> sqlite3.Connection:
        if not stat.S_ISREG(self.journal.lstat().st_mode) or self.control.is_symlink():
            raise TransactionError(f"Invalid transaction journal: {self.journal}")
        mode = "ro" if readonly else "rw"
        database = sqlite3.connect(f"{self.journal.as_uri()}?mode={mode}", uri=True, timeout=30)
        if not readonly:
            database.execute("PRAGMA synchronous = FULL")
        database.row_factory = sqlite3.Row
        return database

    def _run(self, database: sqlite3.Connection, fs: _Filesystem | None = None) -> sqlite3.Row:
        run = database.execute("SELECT * FROM run").fetchone()
        if run is None or (fs is not None and run["roots"] != self._root_identity(fs)):
            raise TransactionError(f"Frozen plan belongs to different roots: {self.journal}")
        return run

    def _marker_payload(self, fs: _Filesystem):
        try:
            descriptor = os.open(MAINTENANCE_MARKER, _FILE_FLAGS, dir_fd=fs.root_fds["D"])
        except FileNotFoundError:
            return None
        except OSError as error:
            raise TransactionError(f"Cannot read dataset maintenance marker: {self.marker}") from error
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                raise TransactionError(f"Maintenance marker must be a regular file: {self.marker}")
            try:
                payload = json.loads(handle.read(65536))
                if not isinstance(payload, dict):
                    raise ValueError("Marker must be an object")
                return payload
            except ValueError as error:
                raise TransactionError(f"Invalid dataset maintenance marker: {self.marker}") from error

    def _expected_marker(self, run: sqlite3.Row) -> dict:
        return {"transaction_id": run["id"], "journal": str(self.journal)}

    def _maintenance(self, fs: _Filesystem, run: sqlite3.Row, *, active: bool) -> None:
        dataset_fd = fs.root_fds["D"]
        actual = self._marker_payload(fs)
        expected = self._expected_marker(run)
        if actual is not None and actual != expected:
            raise TransactionError(f"Dataset is maintained by another transaction: {self.marker}")
        if active and actual is None:
            descriptor, temporary = tempfile.mkstemp(prefix=".marker-", dir=self.control)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(json.dumps(expected, sort_keys=True).encode() + b"\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, MAINTENANCE_MARKER, dst_dir_fd=dataset_fd, follow_symlinks=False)
                os.fsync(dataset_fd)
            finally:
                os.unlink(temporary)
        elif not active and actual is not None:
            os.unlink(MAINTENANCE_MARKER, dir_fd=dataset_fd)
            os.fsync(dataset_fd)

    def _update(self, database: sqlite3.Connection, **changes) -> None:
        changes["updated_at"] = time.time()
        columns = ", ".join(f"{name} = ?" for name in changes)
        database.execute(f"UPDATE run SET {columns}", tuple(changes.values()))

    def status(self) -> dict:
        """Return committed counts and outstanding intent while a writer is active."""
        try:
            with closing(self._connect(readonly=True)) as database:
                status = dict(self._run(database))
            del status["roots"]
        except FileNotFoundError:
            status = {"state": "not_frozen", "total": 0, "applied": 0}
        status["maintenance"] = os.path.lexists(self.marker)
        status["journal"] = str(self.journal)
        return status

    def _verify(self, fs: _Filesystem, database: sqlite3.Connection) -> None:
        # Evaluate each distinct path in its current state, including paths where
        # publishing a candidate replaces the original file moved to the archive.
        rows = database.execute("""
            WITH expected AS (
                SELECT op.source AS path,
                    CASE WHEN op.applied = 0 THEN op.seq WHEN replacement.applied = 1 THEN replacement.seq END AS occupant
                FROM moves AS op LEFT JOIN moves AS replacement ON replacement.destination = op.source
                UNION ALL
                SELECT op.destination AS path, CASE WHEN op.applied = 1 THEN op.seq END AS occupant
                FROM moves AS op LEFT JOIN moves AS original ON original.source = op.destination
                WHERE original.seq IS NULL
            )
            SELECT expected.path, file.dev, file.ino, file.size, file.mtime_ns, file.sha256
            FROM expected LEFT JOIN moves AS file ON file.seq = expected.occupant
        """)
        for row in rows:
            identity = None if row["ino"] is None else _identity(row)
            fs.check(row["path"], identity)
            if row["sha256"] is not None:
                fs.check_hash(row["path"], identity, row["sha256"])

    def verify(self) -> dict:
        """Check that every planned path matches the last committed filesystem state."""
        with self._filesystem(shared=True) as fs, closing(self._connect(readonly=True)) as database:
            run = self._run(database, fs)
            if run["pending_low"] is not None:
                raise TransactionError("Uncommitted batch requires resume or rollback before verification")
            self._verify(fs, database)
            return {**self.status(), "verified": True}

    def _checkpoint(self, database: sqlite3.Connection, run: sqlite3.Row, rows: list[sqlite3.Row], *, forward: bool):
        with database:
            database.executemany("UPDATE moves SET applied = ? WHERE seq = ?",
                                 ((int(forward), row["seq"]) for row in rows))
            count = run["applied"] + (len(rows) if forward else -len(rows))
            self._update(database, applied=count, pending_low=None, pending_high=None)

    def _recover(self, fs: _Filesystem, database: sqlite3.Connection, run: sqlite3.Row) -> None:
        if run["pending_low"] is None:
            return
        forward = run["state"] == "applying"
        before, after = ("source", "destination") if forward else ("destination", "source")
        rows = database.execute("""
            SELECT * FROM moves WHERE applied = ? AND seq BETWEEN ? AND ?
        """, (int(not forward), run["pending_low"], run["pending_high"]))
        recovered = [row for row in rows if fs.identity(row[after]) == _identity(row)]
        recovered_ids = {row["seq"] for row in recovered}

        # The output inode identifies each completed move, even if a crash
        # persisted a subset of the batch. Confirm the other endpoint as well.
        for row in recovered:
            other = database.execute(f"SELECT * FROM moves WHERE {after} = ?", (row[before],)).fetchone()
            expected = None
            if other is not None:
                other_applied = forward if other["seq"] in recovered_ids else bool(other["applied"])
                if other_applied == forward:
                    expected = _identity(other)
            fs.check(row[before], expected)
            if row["sha256"] is not None:
                fs.check_hash(row[after], _identity(row), row["sha256"])
        fs.sync_parents(recovered)
        self._checkpoint(database, run, recovered, forward=forward)

    def _execute(self, operation: str, verifier: Callable[[], object] | None) -> dict:
        with self._filesystem() as fs, closing(self._connect()) as database:
            run = self._run(database, fs)
            marker = self._marker_payload(fs)
            if marker is not None and marker != self._expected_marker(run):
                raise TransactionError(f"Dataset is maintained by another transaction: {self.marker}")
            if operation == "apply" and run["state"] == "rolling_back":
                raise TransactionError("Rollback is in progress. Resume or finish rollback first")
            forward = operation == "apply" or (
                operation == "resume" and run["state"] not in {"rolling_back", "rolled_back"}
            )
            final_state = "applied" if forward else "rolled_back"
            if run["state"] == final_state or not forward and run["state"] == "frozen":
                self._maintenance(fs, run, active=False)
                return self.status()

            phase = "applying" if forward else "rolling_back"
            if run["state"] == phase and run["verification_required"] and verifier is None:
                raise TransactionError("Continuing this transaction requires its verification callback")
            if run["state"] in {"frozen", "rolled_back"}:
                self._verify(fs, database)
            self._maintenance(fs, run, active=True)
            self._recover(fs, database, run)
            with database:
                self._update(database, state=phase, verification_required=int(verifier is not None))

            before, after = ("source", "destination") if forward else ("destination", "source")
            order = "ASC" if forward else "DESC"
            while True:
                run = self._run(database)
                batch = database.execute(f"""
                    SELECT * FROM moves WHERE applied = ? ORDER BY seq {order} LIMIT ?
                """, (int(not forward), self.batch_size)).fetchall()
                if not batch:
                    break
                bounds = sorted((batch[0]["seq"], batch[-1]["seq"]))
                with database:
                    self._update(database, pending_low=bounds[0], pending_high=bounds[1])
                for row in batch:
                    fs.move(row[before], row[after], _identity(row), row["sha256"])
                fs.sync_parents(batch)
                self._checkpoint(database, run, batch, forward=forward)

            if verifier is not None and verifier() is False:
                raise TransactionError("Transaction verification callback returned False")
            with database:
                self._update(database, state=final_state, verification_required=0)
            self._maintenance(fs, run, active=False)
        return self.status()

    def apply(self, *, verify: Callable[[], object] | None = None) -> dict:
        """Apply a frozen plan, or continue an interrupted apply."""
        return self._execute("apply", verify)

    def resume(self, *, verify: Callable[[], object] | None = None) -> dict:
        """Continue the operation in the journal's last direction."""
        return self._execute("resume", verify)

    def rollback(self, *, verify: Callable[[], object] | None = None) -> dict:
        """Restore renamed and archived files in reverse plan order."""
        return self._execute("rollback", verify)
