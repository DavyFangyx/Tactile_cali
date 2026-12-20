"""Shared discovery, output and compute helpers for preprocessing entry points.

The current canonical raw layout is represented by S1--S4.  Future groups are
accepted when they use the same relative layout.  The single BVH file inside a
session directory is the authoritative active-skeleton declaration.
"""

from __future__ import annotations

import re
import hashlib
import subprocess
from dataclasses import dataclass
from pathlib import Path

from Data_Process.common.timeline import SYNC_CSV_DIRECTORY_NAME


DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION_PATTERN = re.compile(r"^S\d{4,}$")
GROUP_PATTERN = re.compile(r"^S\d+$")
SKELETON_PATTERN = re.compile(r"_Skeleton(\d+)\.bvh$", re.IGNORECASE)


@dataclass(frozen=True)
class SessionIdentity:
    session_id: str
    group_id: str
    date: str
    align_path: Path
    session_dir: Path

    def manifest_payload(self) -> dict[str, str]:
        return {
            "session_id": self.session_id,
            "group_id": self.group_id,
            "date": self.date,
            "align_path": str(self.align_path),
            "align_sha256": file_sha256(self.align_path) if self.align_path.is_file() else "missing",
            "session_dir": str(self.session_dir),
        }


@dataclass(frozen=True)
class SessionSource(SessionIdentity):
    skeleton_id: str
    bvh_path: Path
    trc_path: Path

    def manifest_payload(self) -> dict[str, str]:
        payload = super().manifest_payload()
        payload.update({
            "skeleton_id": self.skeleton_id,
            "bvh_path": str(self.bvh_path),
            "trc_path": str(self.trc_path),
            "bvh_sha256": file_sha256(self.bvh_path),
            "trc_sha256": file_sha256(self.trc_path),
        })
        return payload


def resolve_target_sessions(project_root: Path, target: str, *, require_alignment: bool = True) -> list[str]:
    """Resolve a session, a group, ``all``, or a ``+`` joined target."""

    project_root = Path(project_root)
    parts = [part.strip() for part in target.split("+") if part.strip()]
    if not parts:
        raise ValueError("target must not be empty")

    sessions: list[str] = []
    seen: set[str] = set()
    for part in parts:
        if part.lower() == "all":
            matches = sorted(
                set(path.stem for path in (project_root / SYNC_CSV_DIRECTORY_NAME).glob("S*.csv"))
                | set(_discover_raw_sessions(project_root))
            )
        elif SESSION_PATTERN.fullmatch(part):
            align_path = project_root / SYNC_CSV_DIRECTORY_NAME / f"{part}.csv"
            if require_alignment and not align_path.is_file():
                raise FileNotFoundError(f"Missing reviewed alignment CSV: {align_path}")
            matches = [part]
        elif GROUP_PATTERN.fullmatch(part):
            # The extra digit prevents S1 from accidentally matching future S10.
            aligned = {
                path.stem
                for path in (project_root / SYNC_CSV_DIRECTORY_NAME).glob(f"{part}[0-9][0-9][0-9].csv")
            }
            matches = sorted(aligned | set(_discover_raw_sessions(project_root, part)))
            if not matches:
                raise FileNotFoundError(f"No raw or aligned sessions found for group {part!r}")
        else:
            raise ValueError(f"Invalid target {part!r}; use S1, S1011, all, or a + joined list")
        for session in matches:
            if session not in seen:
                sessions.append(session)
                seen.add(session)
    return sessions


def resolve_session_identity(project_root: Path, session: str) -> SessionIdentity:
    project_root = Path(project_root)
    if not SESSION_PATTERN.fullmatch(session):
        raise ValueError(f"Invalid session id {session!r}")
    align_path = project_root / SYNC_CSV_DIRECTORY_NAME / f"{session}.csv"
    if not align_path.is_file():
        raise FileNotFoundError(f"Missing reviewed alignment CSV: {align_path}")
    candidates = _recording_candidates(project_root, session)
    if len(candidates) != 1:
        raise ValueError(
            f"Expected exactly one raw camera recording directory for {session}, found {len(candidates)}: "
            f"{[path for path, _, _ in candidates]}"
        )
    session_dir, group_id, date = candidates[0]
    return SessionIdentity(session, group_id, date, align_path, session_dir)


def resolve_session_source(project_root: Path, session: str) -> SessionSource:
    """Resolve one canonical session and its unique active Skeleton BVH."""

    project_root = Path(project_root)
    identity = resolve_session_identity(project_root, session)

    bvh_dirs = sorted(
        path
        for path in (project_root / "1_Data").glob(f"*/mocap_ori_bvh/{session}")
        if path.is_dir()
    )
    if len(bvh_dirs) != 1:
        raise ValueError(
            f"Expected exactly one raw BVH session directory for {session}, found {len(bvh_dirs)}: {bvh_dirs}"
        )
    bvh_dir = bvh_dirs[0]
    date = bvh_dir.parents[1].name
    if date != identity.date:
        raise ValueError(
            f"Raw camera/BVH date mismatch for {session}: camera={identity.date}, bvh={date}"
        )
    bvh_paths = sorted(path for path in bvh_dir.glob(f"{session}_Skeleton*.bvh") if path.is_file())
    if len(bvh_paths) != 1:
        raise ValueError(
            f"Expected exactly one active Skeleton BVH for {session}, found {len(bvh_paths)}: {bvh_paths}"
        )
    match = SKELETON_PATTERN.search(bvh_paths[0].name)
    if match is None:
        raise ValueError(f"Could not parse SkeletonN from {bvh_paths[0]}")
    skeleton_id = match.group(1)

    trc_path = project_root / "1_Data" / date / "mocap_ori_trc" / f"{session}.trc"
    if not trc_path.is_file():
        raise FileNotFoundError(f"Missing session TRC: {trc_path}")
    return SessionSource(
        session_id=identity.session_id,
        group_id=identity.group_id,
        date=identity.date,
        align_path=identity.align_path,
        session_dir=identity.session_dir,
        skeleton_id=skeleton_id,
        bvh_path=bvh_paths[0],
        trc_path=trc_path,
    )


def resolve_target_sources(
    project_root: Path,
    target: str,
    *,
    limit: int | None = None,
    require_alignment: bool = True,
) -> list[SessionSource]:
    sessions = resolve_target_sessions(project_root, target, require_alignment=require_alignment)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        sessions = sessions[:limit]
    return [resolve_session_source(project_root, session) for session in sessions]


def resolve_target_identities(
    project_root: Path,
    target: str,
    *,
    limit: int | None = None,
) -> list[SessionIdentity]:
    sessions = resolve_target_sessions(project_root, target)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        sessions = sessions[:limit]
    return [resolve_session_identity(project_root, session) for session in sessions]


def stage_output_root(project_root: Path, run_dir: Path | None, *legacy_parts: str) -> Path:
    """Return an isolated run path, or the old output path for compatibility."""

    if run_dir is not None:
        return Path(run_dir).resolve().joinpath(*legacy_parts)
    return Path(project_root) / "3_Result" / "processed" / Path(*legacy_parts)


def resolve_run_dir(project_root: Path, value: str | Path | None) -> Path | None:
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = Path(project_root) / path
    return path.resolve()


from Data_Process.common.runtime import resolve_compute_devices, find_idle_cuda_devices, _normalize_device


def _recording_candidates(project_root: Path, session: str) -> list[tuple[Path, str, str]]:
    subject = session[:-1]
    take = session[-1]
    candidates: list[tuple[Path, str, str]] = []
    for date_dir in sorted(path for path in (project_root / "1_Data").glob("[0-9]*") if path.is_dir()):
        for group_dir in sorted(path for path in date_dir.glob("S*") if path.is_dir()):
            for pattern in (f"*_{subject}_{take}", f"*{subject}_{take}"):
                for session_dir in sorted(group_dir.glob(pattern)):
                    candidate = (session_dir, group_dir.name, date_dir.name)
                    if session_dir.is_dir() and candidate not in candidates:
                        candidates.append(candidate)
    return candidates


def _discover_raw_sessions(project_root: Path, group_id: str | None = None) -> list[str]:
    sessions = set()
    group_pattern = group_id if group_id is not None else "S*"
    for group_dir in (project_root / "1_Data").glob(f"*/{group_pattern}"):
        if not group_dir.is_dir() or not GROUP_PATTERN.fullmatch(group_dir.name):
            continue
        for recording_dir in group_dir.iterdir():
            if not recording_dir.is_dir():
                continue
            match = re.search(r"(S\d{3,})_(\d+)$", recording_dir.name)
            if match is not None:
                sessions.add(f"{match.group(1)}{match.group(2)}")
    return sorted(sessions)


from Data_Process.common.storage import file_sha256


def resolve_pressure_identity(project_root: Path, session: str) -> SessionIdentity:
    """Resolve raw identity without requiring reviewed CSV, BVH, or calibration."""
    candidates = _recording_candidates(Path(project_root), session)
    if len(candidates) != 1:
        raise ValueError(f"Expected one dated recording for {session}, found {candidates}")
    directory, group, date = candidates[0]
    return SessionIdentity(session, group, date, Path(project_root) / SYNC_CSV_DIRECTORY_NAME / f"{session}.csv", directory)
