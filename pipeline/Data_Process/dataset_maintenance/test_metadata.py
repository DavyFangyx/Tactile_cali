"""Tests for preserving camera clocks and joining only existing annotations."""

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from Data_Process.dataset_maintenance.metadata import (
    BVH23_SCHEMA,
    DAY_MS,
    OLD_SCHEMA,
    RECORDING_SCHEMA,
    prepare_recording,
)
from Data_Process.dataset_maintenance.reader import RecordingReader
from Data_Process.vision.mocap_camera_alignment.bvh_motion import JOINT_ORDER


PROJECT = Path(__file__).resolve().parents[2]
DATE = "20260419"
SESSION = "S1011"
RECORDING = Path("rgb") / DATE / "S1" / "rec20260419_235959_fixture"
BOX = [0.125, 0.25, 0.72512694190671, 0.8]


def _write(root: Path, relative: Path | str, data: bytes):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_json(root: Path, relative: Path | str, data: dict):
    _write(root, relative, json.dumps(data, ensure_ascii=False).encode())


@pytest.fixture
def old_recording(tmp_path):
    root = tmp_path / "original"
    flat_sync = f"config/time_alignment/{SESSION}.csv"
    dated_sync = f"config/time_alignment/{DATE}/{SESSION}.csv"
    calibration = f"config/calibration/{DATE}.json"
    bvh = f"bvh/{DATE}/mocap_ori_bvh/{SESSION}/{SESSION}_Skeleton1.bvh"
    label = f"mocap/{DATE}/{SESSION}/physical_joints_3d_world.json"
    sync_data = b"archived sync bytes"
    for path, contents in ((flat_sync, sync_data), (dated_sync, sync_data), (calibration, b"{}"), (bvh, b"BVH")):
        _write(root, path, contents)
    frames = []
    labels = []
    for camera, filename, elapsed_ms in (
        (1, "1_235959.950.jpg", 150),
        (1, "1_000000.150.jpg", 350),
        (2, "2_000000.250.jpg", 150),
        (3, "3_235959.850.jpg", 150),
        (4, "4_235959.750.jpg", 150),
    ):
        image = RECORDING / str(camera) / filename
        mask = RECORDING / "human_masks" / str(camera) / (image.stem + ".png")
        _write(root, image, b"JPEG")
        _write(root, mask, b"PNG")
        row = {
            "camera": camera,
            "source_frame_key": Path(*image.parts[1:]).as_posix(),
            "visual_time_s": elapsed_ms / 1000,
            "bvh_frame_float0": 123.45678987654,
        }
        labels.append({**row, "joints": {name: [0.0101, -.22002, 0.33333] for name in JOINT_ORDER}})
        frames.append(
            {**row, "image_path": image.as_posix(), "human_mask_path": mask.as_posix(), "bbox_xyxy_normalized": BOX}
        )
    _write(root, RECORDING / "1/1_000000.350.jpg", b"previously repaired legacy JPEG")
    _write_json(root, label, {"schema": BVH23_SCHEMA, "frames": labels})
    old = {
        "schema": OLD_SCHEMA,
        "path_root": "snapshot",
        "date": DATE,
        "session": SESSION,
        "repair_method": "method_1_offset",
        "rgb": "repaired",
        "bvh_path": bvh,
        "calibration_path": calibration,
        "joints_3d_world_path": label,
        "sync": {
            "reviewed_path": flat_sync,
            "reviewed_sha256": hashlib.sha256(sync_data).hexdigest(),
            "mocap_time_shift_s": 0.4,
            "time_contract": "per_camera_actual_source_time/v1",
        },
        "frames": frames,
    }
    _write_json(root, RECORDING / "meta.json", old)
    return root, old, labels


def test_new_recording_wraps_only_at_camera_midnight_and_joins_existing_labels(old_recording, tmp_path):
    root, old, labels = old_recording
    with pytest.raises(ValueError, match=RECORDING_SCHEMA):
        RecordingReader(root, RECORDING)
    meta, boxes, clocks = prepare_recording(root, RECORDING)
    assert "frames" not in meta and meta["sync"]["mocap_time_shift_s"] == 0.4
    assert "reviewed_sha256" not in meta["sync"]
    assert clocks[1].origin_ms == DAY_MS - 200
    assert clocks[2].origin_ms == DAY_MS + 100
    assert meta["clock"]["cameras"]["2"]["origin_local"] == "2026-04-20T00:00:00.100"
    assert set(boxes["bbox_xyxy_normalized"]) == {
        frame["source_frame_key"].rsplit("/", 2)[-2] + "/" + Path(frame["source_frame_key"]).name
        for frame in old["frames"]
    }
    _write_json(root, RECORDING / "meta.json", meta)
    _write_json(root, meta["bbox_path"], boxes)
    (root / old["sync"]["reviewed_path"]).unlink()
    relocated = tmp_path / "relocated"
    root.rename(relocated)

    reader = RecordingReader(relocated, RECORDING)
    first, midnight, legacy = list(reader.iter_frames(1))
    assert [frame.visual_time_s for frame in (first, midnight, legacy)] == [0.150, 0.350, 0.550]
    assert first.human_mask_path.read_bytes() == b"PNG"
    assert first.bbox_xyxy_normalized == BOX
    assert first.bvh23 == labels[0]
    assert reader.frame(1, first.image_path.name) == first
    assert legacy.human_mask_path is None and legacy.bbox_xyxy_normalized is None and legacy.bvh23 is None
    assert len(list(reader.iter_frames())) == len(old["frames"]) + 1
    assert reader.resources["reviewed_path"] == relocated / meta["sync"]["reviewed_path"]

    result = subprocess.run(
        [sys.executable, "-m", "Data_Process.dataset_maintenance.reader", str(relocated), str(RECORDING)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(PROJECT)},
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(result.stdout) == {"session": SESSION, "rgb": 6, "human_masks": 5, "bbox": 5, "bvh23": 5}

    old_reader_path = PROJECT / (
        "3_Result/processed/dataset_builds/20261107_rgb_overlap_backfill_v1/tools/reader.py"
    )
    if old_reader_path.is_file():
        spec = importlib.util.spec_from_file_location("old_physical_snapshot_reader", old_reader_path)
        old_reader = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old_reader)
        with pytest.raises(AssertionError):
            old_reader.check(relocated, relocated / RECORDING / "meta.json")


def test_every_clock_row_must_agree(old_recording):
    root, old, _ = old_recording
    old["frames"][1]["visual_time_s"] += 0.001
    _write_json(root, RECORDING / "meta.json", old)
    with pytest.raises(ValueError, match="Inconsistent camera origin"):
        prepare_recording(root, RECORDING)


def test_sync_copies_must_agree_with_the_old_receipt(old_recording):
    root, old, _ = old_recording
    _write(root, old["sync"]["reviewed_path"], b"changed")
    with pytest.raises(ValueError, match="Flat/dated sync copies differ"):
        prepare_recording(root, RECORDING)
    _write(root, f"config/time_alignment/{DATE}/{SESSION}.csv", b"changed")
    with pytest.raises(ValueError, match="old metadata receipt"):
        prepare_recording(root, RECORDING)


def test_runtime_rejects_external_annotation_links(old_recording, tmp_path):
    root, _, _ = old_recording
    meta, boxes, _ = prepare_recording(root, RECORDING)
    _write_json(root, RECORDING / "meta.json", meta)
    _write_json(tmp_path, "external.json", boxes)
    (root / meta["bbox_path"]).symlink_to(tmp_path / "external.json")
    with pytest.raises(ValueError, match="escapes root"):
        RecordingReader(root, RECORDING)


def test_reader_requires_explicit_maintenance_override(old_recording):
    root, _, labels = old_recording
    meta, boxes, _ = prepare_recording(root, RECORDING)
    _write_json(root, RECORDING / "meta.json", meta)
    _write_json(root, meta["bbox_path"], boxes)
    marker = ".dataset-maintenance.json"
    _write_json(root, marker, {"status": "applying"})
    with pytest.raises(RuntimeError, match="Dataset maintenance is active"):
        RecordingReader(root, RECORDING)
    reader = RecordingReader(root, RECORDING, allow_maintenance=True)
    assert reader.frame(1, "1_235959.950.jpg").bvh23 == labels[0]
    (root / marker).unlink()
    assert RecordingReader(root, RECORDING).session == SESSION


@pytest.mark.skipif(
    os.environ.get("TACTILE_DATASET_MAINTENANCE_REAL") != "1", reason="uses the unmigrated published S1011"
)
def test_real_s1011_in_isolated_dataset(tmp_path, monkeypatch):
    from PIL import Image

    raw_format = Path("rgb") / DATE / "S1" / "rec20260419_162851_万山_S101_1"
    source = PROJECT / "4_Dataset"
    isolated = tmp_path / "isolated"
    old = json.loads((source / raw_format / "meta.json").read_bytes())
    meta, bbox, clocks = prepare_recording(source, raw_format)
    bvh_labels = json.loads((source / meta["joints_3d_world_path"]).read_bytes())
    assets = [meta["calibration_path"], meta["bvh_path"], meta["joints_3d_world_path"], meta["sync"]["reviewed_path"]]
    for frame in old["frames"]:
        assets.extend((frame["image_path"], frame["human_mask_path"]))
    for relative in assets:
        target = isolated / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, target)
    _write_json(isolated, raw_format / "meta.json", meta)
    _write_json(isolated, raw_format / "bbox.json", bbox)

    legacy = sorted((source / raw_format / "1").glob("frame*"))[0]
    legacy_name = legacy.name.split("_", 1)[1]
    shutil.copyfile(legacy, isolated / raw_format / "1" / legacy_name)
    monkeypatch.chdir(tmp_path)
    reader = RecordingReader(isolated, raw_format)
    frames = list(reader.iter_frames())
    seen = {frame.source_frame_key: frame for frame in frames}
    assert clocks[1].origin_ms == 59_331_677
    assert min(frame.visual_time_s for frame in frames if frame.camera == 1) == 1.245
    assert len(frames) == len(old["frames"]) + 1
    for frame in old["frames"]:
        actual = seen[frame["source_frame_key"]]
        assert actual.bbox_xyxy_normalized == frame["bbox_xyxy_normalized"]
        assert abs(actual.visual_time_s - frame["visual_time_s"]) < 1e-9
        assert actual.human_mask_path == isolated / frame["human_mask_path"]
    assert all(seen[row["source_frame_key"]].bvh23 == row for row in bvh_labels["frames"])
    assert reader.frame(1, legacy_name).bvh23 is None
    first = frames[0]
    with Image.open(first.image_path) as image, Image.open(first.human_mask_path) as mask:
        image.load()
        mask.load()
        assert image.size == mask.size == (1624, 1240)
    assert (isolated / meta["joints_3d_world_path"]).read_bytes() == (source / meta["joints_3d_world_path"]).read_bytes()
    shutil.rmtree(isolated)
