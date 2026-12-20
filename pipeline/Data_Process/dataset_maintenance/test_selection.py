from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from Data_Process.dataset_maintenance.metadata import CameraClock
from Data_Process.dataset_maintenance.selection import plan_recording, read_boundary_sources


def make_recording(root: Path, session: str, *, old_manifest: bool = False):
    date = "20260419"
    group = "S1"
    name = f"rec{date}_235959_{session[:-1]}_{session[-1]}"
    recording = Path("rgb", date, group, name)
    clocks = {}
    for camera in range(1, 5):
        folder = root / recording / str(camera)
        folder.mkdir(parents=True)
        for filename, content in (
            (f"frame10_{camera}_000000.997.jpg", b"first logical output"),
            (f"frame11_{camera}_000000.997.jpg", b"second logical output"),
            (f"frame12_{camera}_000001.001.jpg", b"single logical output"),
            (f"{camera}_000001.002.jpg", b"physical-time output"),
        ):
            (folder / filename).write_bytes(content)
        clocks[camera] = CameraClock(camera, 86_399_995)
    sync = root / "config" / "time_alignment" / date / f"{session}.csv"
    sync.parent.mkdir(parents=True, exist_ok=True)
    with sync.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["标记", "视觉时间(s)", "视觉帧", "会话编号", *[f"cam{n}_路径" for n in range(1, 5)]])
        cameras = [f"E:/Data/1_Data/{date}/{group}/{name}/{n}" for n in range(1, 5)]
        writer.writerow(["start", "1.001", 10, session, *cameras])
        writer.writerow(["end", "1.005", 12, session, *cameras])
    manifest = root / f"{session}_manifest.json"
    manifest.write_text(json.dumps({
        "session": session,
        "date": date,
        "pipeline": "deepfillv2_marker_removal",
        "command": "remove",
        "method": "deepfillv2" if old_manifest else {"id": "method_1_offset"},
        "parameters": {"output_variant": "method_1_offset"},
        "time_alignment": {"source": "AlignReviews_csv", "csv_path": f"/AlignReviews_csv/{session}.csv"},
        "frame_count": 3,
        "frame_pairs": [
            {"visual_frame": 10, "visual_time_s": 1.001},
            {"visual_frame": 11, "visual_time_s": 1.003},
            {"visual_frame": 12, "visual_time_s": 1.005},
        ],
    }), encoding="utf-8")
    return recording, clocks, manifest


def test_millisecond_clock_tie_break_source_conservation_and_boundary(tmp_path):
    recording, clocks, manifest = make_recording(tmp_path, "S1011")
    folder = tmp_path / recording / "1"
    (folder / "frame010_1_000000.997.jpg").write_bytes(b"third picture with the same frame number")
    boundary = (recording / "1" / "1_000001.001.jpg").as_posix().removeprefix("rgb/")
    plan = plan_recording(tmp_path, recording, clocks, manifest, boundary_sources=frozenset({boundary}))

    assert plan["counts"] == {"legacy": 13, "new": 4, "selected": 12, "removed": 5, "boundary": 1, "renamed": 8}
    rows = {Path(row["old_path"]).name: row for row in plan["observations"]}
    assert rows["frame010_1_000000.997.jpg"]["action"] == "rename"
    assert rows["frame10_1_000000.997.jpg"]["action"] == "archive"
    assert rows["frame11_1_000000.997.jpg"]["action"] == "archive"
    assert rows["frame010_1_000000.997.jpg"]["actual_time_s"] == "1.002000000000"
    assert rows["frame010_1_000000.997.jpg"]["error_s"] == rows["frame11_1_000000.997.jpg"]["error_s"] == "0.001000000000"
    assert rows["frame12_1_000001.001.jpg"]["boundary"] is True
    assert rows["frame12_1_000001.001.jpg"]["action"] == "rename"
    assert rows["1_000001.002.jpg"]["action"] == "keep"
    assert rows["1_000001.002.jpg"]["target_time_s"] is None
    assert (folder / "frame010_1_000000.997.jpg").read_bytes() != (folder / "frame11_1_000000.997.jpg").read_bytes()
    selected = {row["source_key"] for row in rows.values() if row["action"] != "archive"}
    assert selected == {row["source_key"] for row in rows.values()}


def test_closest_target_and_identical_basenames_across_recordings(tmp_path):
    one = make_recording(tmp_path, "S1011")
    two = make_recording(tmp_path, "S1021", old_manifest=True)
    for camera in one[1]:
        one[1][camera] = CameraClock(camera, 86_399_994)
    first = plan_recording(tmp_path, *one)
    second = plan_recording(tmp_path, *two)
    assert next(row for row in first["observations"] if row["old_path"].endswith("/1/frame11_1_000000.997.jpg"))["action"] == "rename"
    first_keys = {row["source_key"] for row in first["observations"]}
    second_keys = {row["source_key"] for row in second["observations"]}
    assert first_keys.isdisjoint(second_keys)
    assert {Path(key).name for key in first_keys} == {Path(key).name for key in second_keys}


def test_rejects_old_and_new_destination_conflict(tmp_path):
    recording, clocks, manifest = make_recording(tmp_path, "S1011")
    (tmp_path / recording / "1" / "1_000000.997.jpg").write_bytes(b"unexpected direct result")
    with pytest.raises(ValueError, match="same physical destination"):
        plan_recording(tmp_path, recording, clocks, manifest)


def test_rejects_unverified_old_target(tmp_path):
    recording, clocks, manifest = make_recording(tmp_path, "S1011")
    old_manifest = json.loads(manifest.read_text())
    old_manifest["frame_pairs"][1]["visual_time_s"] = 1.0031
    manifest.write_text(json.dumps(old_manifest))
    with pytest.raises(ValueError, match="disagrees with actual method1 manifest"):
        plan_recording(tmp_path, recording, clocks, manifest)


def test_earliest_manifest_has_method1_parameters_and_canonical_identity(tmp_path):
    recording, clocks, manifest = make_recording(tmp_path, "S1011", old_manifest=True)
    old_manifest = json.loads(manifest.read_text())
    old_manifest["parameters"] = {
        "radius_px": 5,
        "bright_expand_px": 5,
        "experimental_offset_bright_search_radius_px": 25,
        "experimental_offset_bright_expand_px": 5,
        "experimental_head_projection_radius_px": None,
    }
    old_manifest["outputs"] = {"root": "results/method_1_offset/deepfillv2/S1011"}
    manifest.write_text(json.dumps(old_manifest))
    assert plan_recording(tmp_path, recording, clocks, manifest)["counts"]["selected"] == 12
    old_manifest["parameters"]["radius_px"] = 20
    manifest.write_text(json.dumps(old_manifest))
    with pytest.raises(ValueError, match="manifest identity mismatch"):
        plan_recording(tmp_path, recording, clocks, manifest)


def test_boundary_definition_uses_physical_time_not_old_target(tmp_path):
    path = tmp_path / "boundaries.csv"
    key = "20260419/S1/recording/1/1_000000.997.jpg"
    path.write_text(
        "source_key,source_valid,logical_valid\n"
        f"{key},False,True\n"
        f"{key},False,False\n"
        "20260419/S1/recording/1/1_000001.002.jpg,True,False\n"
    )
    assert read_boundary_sources(path) == frozenset({key})
