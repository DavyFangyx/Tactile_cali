"""Read physical RGB and its available annotations from a relocated dataset root."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .metadata import (
    BBOX_SCHEMA,
    BVH23_SCHEMA,
    CAMERAS,
    CLOCK_FLOAT_TOLERANCE_MS,
    RECORDING_SCHEMA,
    CameraClock,
    check_bbox,
    dataset_file,
    dataset_path,
    load_json,
    recording_parts,
)


@dataclass(frozen=True)
class Frame:
    camera: int
    source_frame_key: str
    image_path: Path
    visual_time_s: float
    human_mask_path: Path | None
    bbox_xyxy_normalized: list[float] | None
    bvh23: dict | None


class RecordingReader:
    """Enumerate actual image files and join annotations by capture identity."""

    def __init__(
        self, root: Path | str, recording_rel: Path | str, *, allow_maintenance: bool = False,
    ):
        self.root = Path(root).resolve(strict=True)
        marker = self.root / ".dataset-maintenance.json"
        if not allow_maintenance and (marker.exists() or marker.is_symlink()):
            raise RuntimeError(f"Dataset maintenance is active: {marker}")
        self.relative = Path(recording_rel)
        self.date, self.group, self.recording = recording_parts(self.root, self.relative)
        self.path = dataset_path(self.root, self.relative)
        self.meta = load_json(dataset_file(self.root, self.relative / "meta.json"))
        if self.meta.get("schema") != RECORDING_SCHEMA:
            raise ValueError(f"Expected {RECORDING_SCHEMA}: {self.relative}")
        if (
            "frames" in self.meta
            or self.meta.get("path_root") != "dataset"
            or (self.meta["date"], self.meta["group"], self.meta["recording"])
            != (self.date, self.group, self.recording)
        ):
            raise ValueError(f"Invalid recording metadata: {self.relative}")
        self.session = self.meta["session"]
        self.source_prefix = f"{self.date}/{self.group}/{self.recording}/"
        camera_meta = self.meta["clock"]["cameras"]
        self.clocks = {camera: CameraClock(camera, camera_meta[str(camera)]["origin_ms"]) for camera in CAMERAS}
        if any(type(clock.origin_ms) is not int for clock in self.clocks.values()):
            raise ValueError(f"Invalid camera origins: {self.relative}")
        if (
            self.meta["sync"]["reviewed_path"] != f"config/time_alignment/{self.date}/{self.session}.csv"
            or self.meta["sync"]["mocap_time_shift_s"] != 0.4
        ):
            raise ValueError(f"Invalid recording sync reference: {self.relative}")
        self.resources = {
            "calibration_path": dataset_file(self.root, self.meta["calibration_path"]),
            "reviewed_path": dataset_file(self.root, self.meta["sync"]["reviewed_path"]),
            "bvh_path": dataset_file(self.root, self.meta["bvh_path"]),
        }
        for field in ("bbox_path", "joints_3d_world_path"):
            if self.meta.get(field) is not None:
                self.resources[field] = dataset_file(self.root, self.meta[field])
        self.boxes = self._load_boxes()
        self.labels = self._load_labels()

    def _checked_annotation_time(self, key: str) -> int:
        camera, separator, filename = key.partition("/")
        if not separator or camera not in ("1", "2", "3", "4"):
            raise ValueError(f"Invalid recording-relative annotation key: {key}")
        return self.clocks[int(camera)].visual_time_ms(filename)

    def _load_boxes(self) -> dict[str, list[float]]:
        path = self.resources.get("bbox_path")
        if path is None:
            return {}
        data = load_json(path)
        if data.get("schema") != BBOX_SCHEMA:
            raise ValueError(f"Expected {BBOX_SCHEMA}: {path}")
        boxes = data["bbox_xyxy_normalized"]
        for key, box in boxes.items():
            self._checked_annotation_time(key)
            check_bbox(box, key)
        return boxes

    def _load_labels(self) -> dict[str, dict]:
        path = self.resources.get("joints_3d_world_path")
        if path is None:
            return {}
        data = load_json(path)
        if data.get("schema") != BVH23_SCHEMA:
            raise ValueError(f"Expected {BVH23_SCHEMA}: {path}")
        joint_order = set(self.meta["label_semantics"]["bvh23"]["joint_order"])
        if len(joint_order) != 23:
            raise ValueError(f"Expected 23 distinct BVH names: {self.relative}")
        labels = {}
        for row in data["frames"]:
            source = row["source_frame_key"]
            if not source.startswith(self.source_prefix):
                raise ValueError(f"BVH23 source is outside this recording: {source}")
            key = source[len(self.source_prefix):]
            expected_ms = self._checked_annotation_time(key)
            if (
                key in labels
                or row["camera"] != int(key[0])
                or not _finite(row["visual_time_s"])
                or abs(row["visual_time_s"] * 1000 - expected_ms) > CLOCK_FLOAT_TOLERANCE_MS
                or not _finite(row["bvh_frame_float0"])
                or set(row["joints"]) != joint_order
                or any(
                    len(point) != 3 or not all(_finite(coordinate) for coordinate in point)
                    for point in row["joints"].values()
                )
            ):
                raise ValueError(f"Invalid BVH23 row: {source}")
            labels[key] = row
        return labels

    def _annotated_frame(self, camera: int, image: Path, elapsed_ms: int, mask: Path | None) -> Frame:
        key = f"{camera}/{image.name}"
        return Frame(
            camera,
            self.source_prefix + key,
            image,
            elapsed_ms / 1000,
            mask,
            self.boxes.get(key),
            self.labels.get(key),
        )

    def frame(self, camera: int, filename: str) -> Frame:
        elapsed_ms = self.clocks[camera].visual_time_ms(filename)
        image = dataset_file(self.root, self.relative / str(camera) / filename)
        mask = dataset_path(self.root, self.relative / "human_masks" / str(camera) / (image.stem + ".png"))
        if image.is_symlink() or mask.is_symlink():
            raise ValueError(f"Expected regular dataset media files: {image}")
        return self._annotated_frame(camera, image, elapsed_ms, mask if mask.is_file() else None)

    def iter_frames(self, camera: int | None = None) -> Iterator[Frame]:
        """Yield files in camera order and then ascending acquisition time."""
        for camera in CAMERAS if camera is None else (camera,):
            clock = self.clocks[camera]
            images_dir = dataset_path(self.root, self.relative / str(camera))
            masks_dir = dataset_path(self.root, self.relative / "human_masks" / str(camera))
            masks = {path.stem: path for path in _media_files(masks_dir, ".png")} if masks_dir.exists() else {}
            images = sorted(
                (clock.visual_time_ms(path.name), path) for path in _media_files(images_dir, ".jpg")
            )
            for elapsed_ms, image in images:
                yield self._annotated_frame(camera, image, elapsed_ms, masks.get(image.stem))


def _media_files(directory: Path, suffix: str) -> Iterator[Path]:
    for path in directory.iterdir():
        if path.suffix != suffix:
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular dataset media file: {path}")
        yield path


def _finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("recording", help="dataset-relative rgb/<date>/<group>/<recording>")
    args = parser.parse_args()
    reader = RecordingReader(args.dataset_root, args.recording)
    counts = {"rgb": 0, "human_masks": 0, "bbox": 0, "bvh23": 0}
    for frame in reader.iter_frames():
        counts["rgb"] += 1
        counts["human_masks"] += frame.human_mask_path is not None
        counts["bbox"] += frame.bbox_xyxy_normalized is not None
        counts["bvh23"] += frame.bvh23 is not None
    if counts["bbox"] != len(reader.boxes) or counts["bvh23"] != len(reader.labels):
        raise ValueError(f"Annotations reference absent RGB: {reader.relative}")
    print(json.dumps({"session": reader.session, **counts}, ensure_ascii=False))


if __name__ == "__main__":
    main()
