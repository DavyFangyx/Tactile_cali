#!/usr/bin/env python3
"""Copy a validated RGB/BVH run to a fresh, self-contained hf-raw-style snapshot.

Only rgb/, bvh/, mocap/ (BVH23 labels), and config/calibration/ are emitted.
One rgb/<date>/<group>/<recording>/meta.json combines timing, bbox and asset
references; frames.csv, projection/QC tables and source manifests stay outside
this snapshot. All runtime paths are relative to the snapshot root. Raw mode
still requires complete labels/masks/offset-repair outputs for joint validation.
Evidence (report.json + files.jsonl, including SHA-256) belongs in dataset_builds.
No move, overwrite, resume, pressure/SMPL placeholders or historical jobs.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
import hashlib
import json
import shutil
from pathlib import Path
import sys

import cv2
import numpy as np

from Data_Process.vision.alignment_review import load_selection
from Data_Process.vision.calibration.date_config import validate_date_payload
from Data_Process.common.sources import DEFAULT_PROJECT_ROOT, resolve_target_sources
from Data_Process.vision.mocap_camera_alignment.bvh_motion import JOINT_ORDER, load_bvh_motion
from Data_Process.vision.mocap_camera_alignment.sync import load_sync_marks
from Data_Process.pipeline.validation import validate_stage_outputs


METHOD = "method_1_offset"
SCHEMA = "tactile_multimodal_snapshot/v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def within(path, root):
    return path.resolve().is_relative_to(root.resolve())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def number(value):
    result = float(value)
    require(np.isfinite(result), f"Non-finite value: {value}")
    return result


def close(left, right, message):
    require(abs(number(left) - number(right)) <= 1e-6, message)


@dataclass
class Plan:
    copies: dict[Path, Path] = field(default_factory=dict)  # dataset-relative -> source
    generated: dict[Path, bytes] = field(default_factory=dict)
    inputs: set[Path] = field(default_factory=set)
    sessions: list[str] = field(default_factory=list)

    def copy(self, source, destination):
        source = source.resolve()
        require(source.is_file() and source.stat().st_size > 0, f"Missing/empty asset: {source}")
        require(destination not in self.generated, f"Destination collision: {destination}")
        require(destination not in self.copies or self.copies[destination] == source,
                f"Destination collision: {destination}")
        self.copies[destination] = source
        self.inputs.add(source)
        return destination.as_posix()

    def generate(self, destination, payload):
        data = json_bytes(payload)
        require(destination not in self.copies, f"Destination collision: {destination}")
        require(destination not in self.generated or self.generated[destination] == data,
                f"Conflicting shared metadata: {destination}")
        self.generated[destination] = data
        return destination.as_posix()


def calibration_payload(path, date):
    """Reuse the runtime contract and strip source paths/audit metadata."""
    source = validate_date_payload(read_json(path), date)
    result = {key: source[key] for key in (
        "checkerboard_inner_corners", "checkerboard_square_size", "image_size_px",
        "pixel_coordinates", "world_to_camera")}
    result["cameras"] = {name: {key: values[key] for key in ("K", "D", "R", "t")}
                         for name, values in source["cameras"].items()}
    result["mocap_raw_to_checkerboard_world"] = {
        key: source["mocap_raw_to_checkerboard_world"][key] for key in ("input_scale", "equation", "R", "t")}
    return result


def validate_projections(path, frames, labels, parameters, project_root):
    """Verify the copied date parameters reproduce the existing BVH23 projection."""
    rows = read_csv(path)
    keys = [(int(r["camera"]), int(r["visual_frame"]), r["joint"]) for r in rows]
    expected = {(int(r["camera"]), int(r["visual_frame"]), j) for r in frames for j in JOINT_ORDER}
    require(len(rows) == len(set(keys)) and set(keys) == expected, f"Incomplete/duplicate projections: {path}")
    indexed = dict(zip(keys, rows))
    xyz = {(int(r["visual_frame"]), r["joint"]): [number(r[k]) for k in ("x_world", "y_world", "z_world")]
           for r in labels}
    for frame in frames:
        camera, visual = int(frame["camera"]), int(frame["visual_frame"])
        values = parameters["cameras"][f"cam{camera}"]
        rvec, _ = cv2.Rodrigues(np.asarray(values["R"], dtype=float))
        points, _ = cv2.projectPoints(np.array([xyz[visual, j] for j in JOINT_ORDER]), rvec,
            np.asarray(values["t"], dtype=float), np.asarray(values["K"], dtype=float),
            np.asarray(values["D"], dtype=float))
        for joint, projected in zip(JOINT_ORDER, points.reshape(-1, 2)):
            row = indexed[camera, visual, joint]
            require(row["session"] == frame["session"] and
                    (project_root / row["image_path"]).resolve() == (project_root / frame["image_path"]).resolve(),
                    f"Projection identity/image mismatch: {path}")
            for key in ("visual_time_s", "mocap_frame"):
                close(row[key], frame[key], f"Projection time mismatch: {path}")
            require(np.allclose([number(row["u"]), number(row["v"])], projected, atol=1e-4, rtol=0),
                    f"Run/date camera parameters disagree with projection: {path}")


def selected_calibration_root(project_root, run_dir, calibration_root=None, *, sessions=None):
    selection = load_selection(project_root, run_dir, sessions=sessions)
    explicit = (project_root / calibration_root).resolve() if calibration_root is not None else None
    if selection is not None:
        selected = Path(selection["calibration_root"]).resolve()
        require(explicit is None or explicit == selected, "--calibration-root conflicts with the alignment selection")
        return selected, selection
    return explicit or (project_root / "4_Dataset").resolve(), None


def build_plan(project_root, run_dir, target, rgb, calibration_root=None, *, modalities="rgb"):
    """Read and validate only; no directory creation or copy."""
    project_root, run_dir = Path(project_root).resolve(), Path(run_dir).resolve()
    require(rgb in ("raw", "repaired"), "Choose raw or repaired RGB")
    sources = resolve_target_sources(project_root, target)
    require(bool(sources), "No sessions selected")
    calibration_root, selection = selected_calibration_root(
        project_root, run_dir, calibration_root, sessions=[source.session_id for source in sources])
    plan = Plan()
    pressure_summaries = None
    sampling = {}
    if modalities == "full":
        from Data_Process.pipeline.pressure_stages import validate_pressure, verify_run_identity
        state = read_json(run_dir / "RUN_MANIFEST.json")
        require(state.get("requested_modalities") == "full", "Run did not request full modalities")
        verify_run_identity(run_dir, state)
        for stage in ("bvh", "masks", "removal", "pressure_native", "pressure_aligned", "validate"):
            require(state.get("stages", {}).get(stage, {}).get("status") == "COMPLETE",
                    f"Full publication requires completed stage: {stage}")
        require(state.get("coverage_complete") and state.get("status") == "COMPLETE", "Run is incomplete")
        pressure_summaries = validate_pressure("pressure_aligned", sources, run_dir)
        sampling = {(s["date"], s["session_id"]): s for s in read_json(run_dir/"SAMPLING_PLAN.json")["sessions"]}
        plan.inputs.update((run_dir/"RUN_MANIFEST.json", run_dir/"SAMPLING_PLAN.json"))
    if selection is not None:
        plan.inputs.add(run_dir / "alignment_selection.json")
    for stage in ("bvh", "masks", "removal"):
        validate_stage_outputs(stage, sources, run_dir, project_root=project_root)
    for source in sources:
        session, date = source.session_id, source.date
        base = run_dir / "mocap_camera_alignment" / session / "from_bvh"
        masks = run_dir / "rgb_human_masks" / session
        repair = run_dir / "marker_removal" / METHOD / "deepfillv2" / session
        train_path, removal_path = base / "train_manifest.json", repair / "manifest.json"
        train, removal = read_json(train_path), read_json(removal_path)
        require(train.get("pipeline") == "flipped180_alignment_pnp", f"Unsupported label pipeline: {session}")
        require(removal["method"]["id"] == METHOD, f"Unsupported repair method: {session}")
        shift = number(train["mocap_time_shift_s"])
        if selection is not None:
            close(shift, selection["mocap_time_shift"], f"Manifest time shift conflicts with alignment selection: {session}")
        close(shift, removal["alignment"]["mocap_time_shift_s"], f"Time shift mismatch: {session}")
        require(str(removal["skeleton_id"]) == source.skeleton_id, f"Repair Skeleton mismatch: {session}")
        pairs = {int(p["visual_frame"]): p for p in train["frame_pairs"]}
        for pair in removal["frame_pairs"]:
            close(pair["visual_time_s"], pairs[int(pair["visual_frame"])]["visual_time_s"],
                  f"Repair visual time mismatch: {session}")
        sync = load_sync_marks(project_root, session, expected_date=date)
        motion = load_bvh_motion(source.bvh_path)
        for frame, pair in pairs.items():
            require(sync.visual_start_frame <= frame <= sync.visual_end_frame, f"Frame outside reviewed range: {session}")
            close(pair["visual_time_s"], sync.visual_time_from_frame(frame), f"Reviewed time mismatch: {session}")
            close(pair["mocap_frame"], sync.mocap_frame_float_from_visual_frame(frame, motion.frame_time, shift),
                  f"BVH time mismatch: {session}")
        frames_path, joints_path = base / "training_data/frames.csv", base / "training_data/joints_3d_world.csv"
        frames = read_csv(frames_path)
        label_rows = read_csv(joints_path)
        label_fields = {"session", "visual_frame", "visual_time_s", "mocap_frame", "joint", "x_world", "y_world", "z_world"}
        require(label_rows and set(label_rows[0]) == label_fields, f"Unexpected BVH23 label schema: {joints_path}")
        label_keys = {(int(r["visual_frame"]), r["joint"]) for r in label_rows}
        require(len(label_rows) == len(label_keys) and label_keys == {(f, j) for f in pairs for j in JOINT_ORDER},
                f"Incomplete/duplicate BVH23 labels: {session}")
        for row in label_rows + frames:
            require(row["session"] == session, f"Label session mismatch: {session}")
            pair = pairs[int(row["visual_frame"])]
            for key in ("visual_time_s", "mocap_frame"):
                close(row[key], pair[key], f"Label/frame time mismatch: {session}")
            for key in ("x_world", "y_world", "z_world"):
                if key in row:
                    number(row[key])
        parameter_path = calibration_root / date / f"{date}.json"
        parameters = calibration_payload(parameter_path, date)
        spatial = train["spatial_transform"]
        bridge = parameters["mocap_raw_to_checkerboard_world"]
        for key, train_key in (("R", "rotation_mocap_raw_to_world"), ("t", "translation_mocap_raw_to_world")):
            require(np.allclose(bridge[key], spatial[train_key], atol=1e-6, rtol=0), f"Run/date bridge mismatch: {session}")
        projection_path = base / "training_data/projections_2d.csv"
        validate_projections(projection_path, frames, label_rows, parameters, project_root)
        calibration_ref = plan.generate(Path("config/calibration") / f"{date}.json", parameters)
        bvh_ref = plan.copy(source.bvh_path, Path("bvh") / date / "mocap_ori_bvh" / session / source.bvh_path.name)
        labels_ref = plan.copy(joints_path, Path("mocap") / date / session / joints_path.name)
        rgb_root = Path("rgb") / date / source.group_id / source.session_dir.name
        mask_rows = {(int(r["camera"]), int(r["visual_frame"])): r for r in read_csv(masks / "masks_index.csv")}
        qc_rows = {(int(r["camera"]), int(r["visual_frame"])): r for r in read_csv(repair / "qc_metrics.csv")}
        observations = []
        pressure_meta = {}
        pressure_rows = {}
        if modalities == "full":
            from Data_Process.pipeline.pressure_stages import session_root
            pressure_file = session_root(run_dir, source) / "aligned/aligned_pressure.npz"
            pressure_ref = plan.copy(pressure_file, Path("pressure") / date / source.group_id / session / pressure_file.name)
            for side in ("left", "right"):
                plan.copy(session_root(run_dir, source) / "native" / f"{side}.npz",
                          Path("pressure") / date / source.group_id / session / f"{side}.npz")
            plan.inputs.add(session_root(run_dir, source) / "native_manifest.json")
            with np.load(pressure_file, allow_pickle=False) as aligned:
                pressure_rows = {(int(c),int(f)):i for i,(c,f) in enumerate(zip(aligned["camera"],aligned["visual_frame"]))}
            pressure_meta = {"pressure_path": pressure_ref, "pressure": {
                "schema": "aligned_pressure/v1", "units": "source_sensor_units", "channels": 48,
                "time_contract": "reviewed_per_camera_origin/v1", "index": ["camera","visual_frame"],
                "quality": "historical valid/fake preserved; usable excludes out_of_span/source ineligible",
                "coverage": pressure_summaries[session]}}
            plan.inputs.add(session_root(run_dir, source)/"aligned/aligned_manifest.json")
        for row in frames:
            camera, frame = int(row["camera"]), int(row["visual_frame"])
            mask_row, qc = mask_rows[camera, frame], qc_rows[camera, frame]
            require(mask_row["date"] == date and mask_row["status"] in ("ok", "skipped_existing"), f"Invalid mask row: {session}")
            close(mask_row["visual_time_s"], row["visual_time_s"], f"Mask visual time mismatch: {session}")
            original = (project_root / row["image_path"]).resolve()
            require(within(original, source.session_dir / str(camera)), f"RGB outside recording/camera: {original}")
            human = (project_root / mask_row["mask_path"]).resolve()
            require(within(human, masks), f"Human mask outside selected run: {human}")
            stem = f"frame{frame}_{original.stem}"
            repair_mask = repair / f"camera_{camera}/masks/{stem}.png"
            repaired = repair / f"camera_{camera}/deepfillv2/{stem}.jpg"
            encoded = cv2.imread(str(repair_mask), cv2.IMREAD_GRAYSCALE)
            area = int(np.count_nonzero(encoded))
            require(area == int(qc["mask_area_px"]), f"Repair QC/actual area mismatch: {repair_mask}")
            if area == 0:
                require("empty_repair_mask" in qc["qc_flag"].split(";")
                        and int(qc["valid_projected_marker_count"]) == 0
                        and int(qc["markers_inside_human_mask_count"]) == 0,
                        f"Unsupported empty repair mask: {repair_mask}")
            else:
                require("empty_repair_mask" not in qc["qc_flag"].split(";"), f"False empty-mask flag: {repair_mask}")
            source_image = cv2.imread(str(original))
            require([source_image.shape[1], source_image.shape[0]] == parameters["image_size_px"],
                    f"Image/calibration resolution mismatch: {original}")
            selected = original if rgb == "raw" else repaired
            image_ref = plan.copy(selected, rgb_root / str(camera) / selected.name)
            human_ref = plan.copy(human, rgb_root / "human_masks" / str(camera) / human.name)
            plan.inputs.update((original, repaired, repair_mask))  # attest validation inputs without publishing repair masks
            pressure_observation = {}
            if modalities == "full":
                pressure_observation = {"pressure_row": pressure_rows[camera,frame]}
                time_row = sampling[date, session]["observations"][pressure_rows[camera,frame]]
                require(Path(time_row["image_path"]).resolve() == original, "Shared plan RGB selection mismatch")
                pressure_observation.update({key:time_row[key] for key in
                    ("target_wall_time_s", "image_wall_time_s", "image_delta_s", "camera_wall_origin_s")})
            observations.append({"camera": camera, "visual_frame": frame, **pressure_observation,
                "visual_time_s": number(row["visual_time_s"]), "bvh_frame_float0": number(row["mocap_frame"]),
                "image_path": image_ref, "human_mask_path": human_ref,
                "bbox_xyxy_normalized": [number(mask_row[f"bbox_{k}"]) for k in ("x1", "y1", "x2", "y2")]})
        recording_time = {}
        capture_meta = source.session_dir / "meta.json"
        if capture_meta.is_file():
            capture = read_json(capture_meta)
            recording_time = {key: capture[key] for key in (
                "started_at_iso", "epoch_wall_utc_iso", "epoch_monotonic_us", "timebase") if key in capture}
            plan.inputs.add(capture_meta)
        plan.generate(rgb_root / "meta.json", {"schema": SCHEMA, "date": date, "session": session,
            "rgb": rgb, "repair_method": METHOD, "path_root": "snapshot", "label_semantics": "BVH 3D joints (23)",
            "calibration_path": calibration_ref, "bvh_path": bvh_ref, "joints_3d_world_path": labels_ref,
            "sync": {**asdict(sync), "mocap_time_shift_s": shift, "bvh_frame_time_s": motion.frame_time},
            "recording_time": recording_time, "requested_modalities": modalities, **pressure_meta, "frames": observations})
        plan.inputs.update((train_path, removal_path, frames_path, projection_path, parameter_path, source.align_path,
                            masks / "masks_index.csv", masks / "segmentation_manifest.json", repair / "qc_metrics.csv"))
        plan.sessions.append(session)
    return plan


def resolve_publish_paths(args):
    root = args.project_root.resolve()
    resolve = lambda path: (root / path).resolve()
    run_dir = resolve(args.run_dir)
    build_dir = root / "3_Result/processed/dataset_builds" / run_dir.name
    if within(build_dir, run_dir) or within(run_dir, build_dir):
        build_dir = build_dir.with_name(f"{run_dir.name}_publish")
    from Data_Process.common.storage import validate_output_path
    snapshot_entry = root / args.snapshot_dir if args.snapshot_dir is not None else build_dir / "dataset"
    snapshot = validate_output_path(snapshot_entry, root, explicit=args.snapshot_dir is not None)
    evidence_name = "publish_dryrun" if args.dry_run else "publish_final"
    evidence_entry = root / args.evidence_dir if args.evidence_dir is not None else build_dir / evidence_name
    evidence = validate_output_path(evidence_entry, root)
    return root, run_dir, snapshot, evidence


def publish(args):
    root, run_dir, snapshot, evidence = resolve_publish_paths(args)
    resolve = lambda path: (root / path).resolve()
    calibration_root, _ = selected_calibration_root(root, run_dir, args.calibration_root)
    print(f"[publish] snapshot={snapshot} evidence={evidence}", file=sys.stderr)
    require(within(snapshot, root) and snapshot != root, "Snapshot must be a new directory inside the workspace")
    from Data_Process.common.storage import validate_output_path
    validate_output_path(snapshot, root, explicit=args.snapshot_dir is not None)
    validate_output_path(evidence, root)
    for protected in (root / "0_Calibration", run_dir, calibration_root):
        require(not within(snapshot, protected) and not within(protected, snapshot), f"Snapshot overlaps input: {protected}")
    builds = root / "3_Result/processed/dataset_builds"
    require(evidence != builds, "Evidence must be a named output directory")
    require(not within(evidence, calibration_root), "Evidence overlaps calibration inputs")
    require(not within(evidence, snapshot) and not within(evidence, run_dir)
            and not within(run_dir, evidence), "Evidence overlaps snapshot/run inputs")
    require(not snapshot.exists() and not snapshot.is_symlink(), f"Snapshot already exists: {snapshot}")
    require(not evidence.exists() and not evidence.is_symlink(), f"Evidence already exists: {evidence}")
    evidence.mkdir(parents=True, exist_ok=False)
    report = {"schema": SCHEMA, "status": "FAILED", "snapshot": str(snapshot), "evidence": str(evidence), "run_dir": str(run_dir),
              "rgb": args.rgb, "dry_run": args.dry_run}
    try:
        plan = build_plan(root, run_dir, args.target, args.rgb,
                          resolve(args.calibration_root) if args.calibration_root else None,
                          modalities=getattr(args, "modalities", "rgb"))
        require(not any(within(p, snapshot) or within(p, evidence) for p in plan.inputs), "Output overlaps source assets")
        report.update(sessions=plan.sessions, copied_files=len(plan.copies), generated_files=len(plan.generated))
        hashes = {source: sha256(source) for source in sorted(plan.inputs)}
        if not args.dry_run:
            snapshot.mkdir(parents=True, exist_ok=False)
        with (evidence / "files.jsonl").open("x", encoding="utf-8") as records:
            for source, digest in hashes.items():
                records.write(json.dumps({"source": str(source), "sha256": digest, "kind": "input"}) + "\n")
            for relative, source in sorted(plan.copies.items()):
                destination = snapshot / relative
                if not args.dry_run:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with source.open("rb") as src, destination.open("xb") as dst:
                        shutil.copyfileobj(src, dst)
                    require(sha256(destination) == hashes[source], f"Copy hash mismatch: {destination}")
                records.write(json.dumps({"source": str(source), "path": relative.as_posix(),
                    "sha256": hashes[source], "kind": "planned_copy" if args.dry_run else "copied"}) + "\n")
            for relative, data in sorted(plan.generated.items()):
                if not args.dry_run:
                    destination = snapshot / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with destination.open("xb") as handle:
                        handle.write(data)
                records.write(json.dumps({"path": relative.as_posix(), "sha256": hashlib.sha256(data).hexdigest(),
                    "kind": "planned_metadata" if args.dry_run else "metadata"}) + "\n")
        report["status"] = "DRY_RUN" if args.dry_run else "COMPLETE"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        (evidence / "report.json").write_bytes(json_bytes(report))
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT_ROOT)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--target", required=True, help="S13051, S13, all or + joined sessions")
    parser.add_argument("--calibration-root", type=Path, help="Existing <date>/<date>.json root; defaults to the alignment selection, otherwise 4_Dataset")
    parser.add_argument("--snapshot-dir", type=Path, help="Fresh workspace directory; default: dataset_builds/<run-name>/dataset (uses <run-name>_publish when overlapping the run)")
    parser.add_argument("--evidence-dir", type=Path, help="Fresh directory below dataset_builds; default: the same run-derived build directory, with publish_dryrun or publish_final")
    parser.add_argument("--rgb", choices=("raw", "repaired"), required=True)
    parser.add_argument("--modalities", choices=("full", "rgb"), default="full")
    parser.add_argument("--dry-run", action="store_true", help="Validate/hash inputs and write evidence; do not create snapshot")
    return parser.parse_args(argv)


def main(argv=None):
    try:
        print(json.dumps(publish(parse_args(argv)), ensure_ascii=False))
        return 0
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        print(f"publish_dataset: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
