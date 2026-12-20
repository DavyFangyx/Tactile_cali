"""Read native BVH hierarchy/channels and reconstruct 23 skeleton joints."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


JOINT_ORDER = [
    "Hips",
    "Spine",
    "Spine1",
    "Spine2",
    "Spine3",
    "Neck",
    "Head",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "LeftUpLeg",
    "LeftLeg",
    "LeftFoot",
    "LeftToeBase",
    "RightUpLeg",
    "RightLeg",
    "RightFoot",
    "RightToeBase",
]

SKELETON_EDGES = [
    ("Hips", "Spine"),
    ("Spine", "Spine1"),
    ("Spine1", "Spine2"),
    ("Spine2", "Spine3"),
    ("Spine3", "Neck"),
    ("Neck", "Head"),
    ("Spine3", "LeftShoulder"),
    ("LeftShoulder", "LeftArm"),
    ("LeftArm", "LeftForeArm"),
    ("LeftForeArm", "LeftHand"),
    ("Spine3", "RightShoulder"),
    ("RightShoulder", "RightArm"),
    ("RightArm", "RightForeArm"),
    ("RightForeArm", "RightHand"),
    ("Hips", "LeftUpLeg"),
    ("LeftUpLeg", "LeftLeg"),
    ("LeftLeg", "LeftFoot"),
    ("LeftFoot", "LeftToeBase"),
    ("Hips", "RightUpLeg"),
    ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightFoot"),
    ("RightFoot", "RightToeBase"),
]


@dataclass(frozen=True)
class BvhJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: tuple[str, ...]
    channel_indices: tuple[int, ...]


@dataclass
class BvhMotion:
    frames: np.ndarray
    frame_time: float
    joints: tuple[BvhJoint, ...]
    source_path: Path

    @property
    def joint_names(self) -> list[str]:
        return JOINT_ORDER

    def frame_positions_interpolated(self, frame_position: float) -> dict[str, np.ndarray]:
        if frame_position <= 0:
            return self.frame_positions(0)
        last_index = len(self.frames) - 1
        if frame_position >= last_index:
            return self.frame_positions(last_index)
        before_index = int(np.floor(frame_position))
        after_index = before_index + 1
        weight = float(frame_position - before_index)
        before = self.frame_positions(before_index)
        after = self.frame_positions(after_index)
        return {
            joint: (1.0 - weight) * before[joint] + weight * after[joint]
            for joint in JOINT_ORDER
        }

    def frame_positions(self, frame_index: int) -> dict[str, np.ndarray]:
        frame_index = min(max(frame_index, 0), len(self.frames) - 1)
        frame = self.frames[frame_index]
        positions = np.zeros((len(self.joints), 3), dtype=float)
        rotations: list[np.ndarray] = []
        for joint_index, joint in enumerate(self.joints):
            translation = joint.offset.astype(float).copy()
            local_rotation = np.eye(3, dtype=float)
            for channel, channel_index in zip(joint.channels, joint.channel_indices, strict=True):
                value = float(frame[channel_index])
                if channel.endswith("position"):
                    translation[{"X": 0, "Y": 1, "Z": 2}[channel[0]]] += value
                elif channel.endswith("rotation"):
                    local_rotation = local_rotation @ _axis_rotation(channel[0], value)
            if joint.parent < 0:
                positions[joint_index] = translation
                rotations.append(local_rotation)
            else:
                parent_rotation = rotations[joint.parent]
                positions[joint_index] = positions[joint.parent] + parent_rotation @ translation
                rotations.append(parent_rotation @ local_rotation)
        by_name = {joint.name: positions[index] for index, joint in enumerate(self.joints)}
        return {name: by_name[name] for name in JOINT_ORDER}


class SkeletonMotion(Protocol):
    @property
    def joint_names(self) -> list[str]: ...

    def frame_positions_interpolated(self, frame_position: float) -> dict[str, np.ndarray]: ...


def load_bvh_motion(path: str | Path) -> BvhMotion:
    """Read an untrimmed session BVH using its native hierarchy and channels."""

    source_path = Path(path)
    text = _read_bvh_text(source_path)
    motion_position = text.find("MOTION")
    if motion_position < 0:
        raise ValueError(f"BVH file has no MOTION section: {source_path}")
    joints, channel_count = _parse_bvh_hierarchy(text[:motion_position], source_path)
    names = {joint.name for joint in joints}
    missing = [name for name in JOINT_ORDER if name not in names]
    if missing:
        raise ValueError(f"BVH is missing required 23-joint names {missing}: {source_path}")

    motion_text = text[motion_position:]
    frame_match = re.search(r"Frames:\s*(\d+)", motion_text)
    time_match = re.search(r"Frame Time:\s*([\d.eE+\-]+)", motion_text)
    if frame_match is None or time_match is None:
        raise ValueError(f"BVH is missing Frames/Frame Time metadata: {source_path}")
    declared_frames = int(frame_match.group(1))
    frame_time = float(time_match.group(1))
    if not np.isfinite(frame_time) or frame_time <= 0:
        raise ValueError(f"BVH Frame Time must be positive: {source_path}")
    frame_lines = motion_text[time_match.end():].strip().splitlines()
    frames = np.asarray(
        [[float(value) for value in line.split()] for line in frame_lines if line.strip()],
        dtype=float,
    )
    if frames.ndim != 2 or frames.shape[1] != channel_count:
        raise ValueError(
            f"BVH channel count mismatch: expected {channel_count}, got shape={frames.shape}: {source_path}"
        )
    if len(frames) != declared_frames:
        raise ValueError(
            f"BVH frame count mismatch: declared {declared_frames}, parsed {len(frames)}: {source_path}"
        )
    if not np.all(np.isfinite(frames)):
        raise ValueError(f"BVH motion contains non-finite channels: {source_path}")
    return BvhMotion(frames=frames, frame_time=frame_time, joints=joints, source_path=source_path)


def _read_bvh_text(path: Path) -> str:
    last_error: UnicodeDecodeError | None = None
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    return path.read_text()


def _parse_bvh_hierarchy(hierarchy: str, path: Path) -> tuple[tuple[BvhJoint, ...], int]:
    joints: list[dict[str, object]] = []
    stack: list[int] = []
    pending_name: str | None = None
    channel_cursor = 0
    end_site_count = 0
    for raw_line in hierarchy.splitlines():
        line = raw_line.strip()
        if line.startswith(("ROOT ", "JOINT ")):
            pending_name = line.split(None, 1)[1]
        elif line.startswith("End Site"):
            parent_name = str(joints[stack[-1]]["name"]) if stack else "End"
            pending_name = f"{parent_name}_EndSite{end_site_count}"
            end_site_count += 1
        elif line == "{":
            if pending_name is None:
                continue
            joints.append(
                {
                    "name": pending_name,
                    "parent": stack[-1] if stack else -1,
                    "offset": np.zeros(3, dtype=float),
                    "channels": (),
                    "channel_indices": (),
                }
            )
            stack.append(len(joints) - 1)
            pending_name = None
        elif line == "}":
            if stack:
                stack.pop()
        elif line.startswith("OFFSET") and stack:
            joints[stack[-1]]["offset"] = np.asarray(line.split()[1:4], dtype=float)
        elif line.startswith("CHANNELS") and stack:
            parts = line.split()
            count = int(parts[1])
            channels = tuple(parts[2:2 + count])
            if len(channels) != count:
                raise ValueError(f"Malformed CHANNELS line in {path}: {line}")
            joints[stack[-1]]["channels"] = channels
            joints[stack[-1]]["channel_indices"] = tuple(range(channel_cursor, channel_cursor + count))
            channel_cursor += count
    parsed = tuple(
        BvhJoint(
            name=str(joint["name"]),
            parent=int(joint["parent"]),
            offset=np.asarray(joint["offset"], dtype=float),
            channels=tuple(joint["channels"]),
            channel_indices=tuple(joint["channel_indices"]),
        )
        for joint in joints
    )
    if not parsed or channel_cursor <= 0:
        raise ValueError(f"Could not parse BVH hierarchy/channels: {path}")
    return parsed, channel_cursor


def _axis_rotation(axis: str, degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    if axis == "X":
        rvec = np.asarray([angle, 0.0, 0.0])
    elif axis == "Y":
        rvec = np.asarray([0.0, angle, 0.0])
    elif axis == "Z":
        rvec = np.asarray([0.0, 0.0, angle])
    else:
        raise ValueError(f"Unsupported rotation axis: {axis}")
    matrix, _ = cv2.Rodrigues(rvec)
    return matrix
