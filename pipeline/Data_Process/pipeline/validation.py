"""Checks on generated artifacts; no model execution."""
from pathlib import Path
import csv
import json
import math
import numpy as np
import cv2
from Data_Process.vision.marker_removal.config import DEFAULT_METHOD_ID, INPAINTING_BACKEND
from Data_Process.common.sources import SessionIdentity, SessionSource

def validate_stage_outputs(
    stage: str,
    sources: list[SessionIdentity],
    run_dir: Path,
    marker_removal_method: str = DEFAULT_METHOD_ID,
    project_root: Path | None = None,
) -> dict[str, object]:
    if stage in {"pressure_native", "pressure_aligned"}:
        from Data_Process.pipeline.pressure_stages import validate_pressure
        return validate_pressure(stage, sources, run_dir)
    if stage == "validate" and (run_dir / "RUN_MANIFEST.json").is_file():
        state = json.loads((run_dir / "RUN_MANIFEST.json").read_text())
        if state.get("requested_modalities") == "full":
            from Data_Process.pipeline.pressure_stages import validate_pressure, verify_run_identity
            verify_run_identity(run_dir, state)
            validate_pressure("pressure_aligned", sources, run_dir)
    summaries: dict[str, object] = {}
    for source in sources:
        session = source.session_id
        if stage == "bvh":
            root = run_dir / "mocap_camera_alignment" / session / "from_bvh"
            manifest_path = root / "train_manifest.json"
            frame_path = root / "training_data" / "frames.csv"
            payload = _read_required_json(manifest_path)
            _validate_alignment_manifest(payload, source, "bvh")
            rows = _read_required_csv(frame_path)
            _observation_keys(rows, session, payload["frame_pairs"])
            observations = len(rows)
            _validate_four_camera_coverage(observations, len(payload["frame_pairs"]), "bvh", session)
            summaries[session] = {"observations": observations, "manifest": str(manifest_path)}
        elif stage == "markers":
            root = run_dir / "mocap_camera_alignment" / session / "from_marker"
            manifest_path = root / "train_manifest.json"
            frame_path = root / "training_data" / "frames.csv"
            payload = _read_required_json(manifest_path)
            _validate_alignment_manifest(payload, source, "markers")
            rows = _read_required_csv(frame_path)
            _observation_keys(rows, session, payload["frame_pairs"])
            observations = len(rows)
            _validate_four_camera_coverage(observations, len(payload["frame_pairs"]), "markers", session)
            summaries[session] = {"observations": observations, "manifest": str(manifest_path)}
        elif stage == "masks":
            root = run_dir / "rgb_human_masks" / session
            manifest_path = root / "segmentation_manifest.json"
            payload = _read_required_json(manifest_path)
            if payload.get("session") != session or payload.get("date") != source.date:
                raise RuntimeError(f"Human-mask manifest identity mismatch for {session}")
            failures = int(payload.get("failure_records", -1))
            empty_masks = int(payload.get("empty_masks", -1))
            frame_records = int(payload.get("frame_records", -1))
            ok_records = int(payload.get("ok_records", -1))
            if failures or empty_masks or frame_records <= 0 or ok_records != frame_records or frame_records % 4:
                raise RuntimeError(
                    f"Human-mask output is not formal-valid for {session}: failures={failures}, "
                    f"empty_masks={empty_masks}, frame_records={frame_records}, ok_records={ok_records}"
                )
            rows = _read_required_csv(root / "masks_index.csv")
            keys = _observation_keys(rows, session)
            if len(rows) != frame_records:
                raise RuntimeError(f"Mask index/manifest coverage mismatch for {session}")
            _compare_bvh_keys(run_dir, session, keys, rows)
            if project_root is not None:
                _validate_mask_media(rows, project_root)
            summaries[session] = {
                "observations": frame_records,
                "manifest": str(manifest_path),
            }
        elif stage == "removal":
            root = run_dir / "marker_removal" / marker_removal_method / INPAINTING_BACKEND / session
            manifest_path = root / "manifest.json"
            payload = _read_required_json(manifest_path)
            if payload.get("session") != session or payload.get("date") != source.date:
                raise RuntimeError(f"Marker-removal manifest identity mismatch for {session}")
            qc_path = root / "qc_metrics.csv"
            qc_rows = _read_required_csv(qc_path)
            keys = _observation_keys(qc_rows, session, payload.get("frame_pairs"))
            _compare_bvh_keys(run_dir, session, keys)
            fatal_flags = {"missing_human_mask"}
            invalid = [
                row
                for row in qc_rows
                if fatal_flags.intersection(row.get("qc_flag", "").split(";"))
            ]
            if invalid:
                raise RuntimeError(
                    f"Marker removal has unusable camera observations for {session}: rows={len(invalid)}"
                )
            empty_rows = [
                row for row in qc_rows if "empty_repair_mask" in row.get("qc_flag", "").split(";")
            ]
            unsupported_empty_rows = [
                row
                for row in empty_rows
                if _csv_int(row, "valid_projected_marker_count") != 0
                or _csv_int(row, "markers_inside_human_mask_count") != 0
            ]
            if unsupported_empty_rows:
                raise RuntimeError(
                    f"Marker removal has empty masks despite projected markers for {session}: "
                    f"rows={len(unsupported_empty_rows)}"
                )
            expected_observations = int(payload["frame_count"]) * 4
            if len(qc_rows) != expected_observations:
                raise RuntimeError(
                    f"Marker-removal QC coverage mismatch for {session}: "
                    f"expected={expected_observations}, actual={len(qc_rows)}"
                )
            if project_root is not None:
                _validate_repair_media(run_dir, root, session, keys, project_root)
            summaries[session] = {
                "visual_frames": int(payload["frame_count"]),
                "camera_observations": len(qc_rows),
                "empty_repair_mask_rows": len(empty_rows),
                "manifest": str(manifest_path),
            }
        elif stage in {"alignment", "validate"}:
            required = [
                run_dir / "mocap_camera_alignment" / session / "from_bvh" / "validation_manifest.json",
                run_dir / "mocap_camera_alignment" / session / "from_marker" / "validation_manifest.json",
                run_dir / "marker_removal" / marker_removal_method / INPAINTING_BACKEND / session / "validation_manifest.json",
            ]
            if stage == "alignment":
                required = required[:2]
            for path in required:
                payload = _read_required_json(path)
                if payload.get("session") != session or payload.get("date") != source.date:
                    raise RuntimeError(f"Validation manifest identity mismatch for {session}: {path}")
                if int(payload.get("frame_count", len(payload.get("frame_pairs", [])))) <= 0:
                    raise RuntimeError(f"Validation manifest has no frames for {session}: {path}")
            if project_root is not None:
                for path in required[:2]:
                    payload = _read_required_json(path)
                    count = len(payload.get("frame_pairs", []))
                    if count <= 0:
                        raise RuntimeError(f"Alignment validation missing frame_pairs: {path}")
                    _video_frames(project_root / payload["dynamic_output"], count)
                    if cv2.imread(str(project_root / payload["static_output"])) is None:
                        raise RuntimeError(f"Alignment validation static image cannot decode: {path}")
            if stage == "alignment":
                summaries[session] = {"manifests": [str(path) for path in required]}
                continue
            human_path = run_dir / "rgb_human_masks" / session / "validation_manifest.json"
            human = _read_required_json(human_path)
            if human.get("session") != session or human.get("date") != source.date or int(human.get("frame_count", 0)) <= 0:
                raise RuntimeError(f"Invalid human validation for {session}")
            if project_root is not None:
                _video_frames(project_root / human["outputs"]["video"], int(human["frame_count"]))
            marker_validation = _read_required_json(required[-1])
            outputs = marker_validation.get("outputs")
            if not isinstance(outputs, dict):
                raise RuntimeError(f"Marker-removal validation manifest has no outputs for {session}")
            for key in ("validation_video", "mask_overlay_vs_inpaint_preview"):
                value = outputs.get(key)
                if not isinstance(value, str) or not value:
                    raise RuntimeError(f"Marker-removal validation manifest lacks outputs.{key} for {session}")
                if project_root is not None:
                    output_path = project_root / value
                    if not output_path.is_file() or output_path.stat().st_size == 0:
                        raise RuntimeError(f"Missing marker-removal validation output for {session}: {output_path}")
            if project_root is not None:
                video_path = project_root / str(outputs["validation_video"])
                capture = cv2.VideoCapture(str(video_path))
                try:
                    actual_video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) if capture.isOpened() else 0
                    expected_video_frames = int(marker_validation["frame_count"])
                    if actual_video_frames != expected_video_frames:
                        raise RuntimeError(
                            f"Marker-removal validation video coverage mismatch for {session}: "
                            f"expected={expected_video_frames}, actual={actual_video_frames}, path={video_path}"
                        )
                finally:
                    capture.release()
            summaries[session] = {"manifests": [str(path) for path in required]}
    return summaries


def _validate_alignment_manifest(
    payload: dict[str, object],
    source: SessionIdentity,
    stage: str,
) -> None:
    if payload.get("session") != source.session_id or payload.get("date") != source.date:
        raise RuntimeError(
            f"{stage} manifest identity mismatch for {source.session_id}: "
            f"session={payload.get('session')}, date={payload.get('date')}"
        )
    if isinstance(source, SessionSource) and payload.get("skeleton_id") != source.skeleton_id:
        raise RuntimeError(
            f"{stage} manifest Skeleton mismatch for {source.session_id}: "
            f"expected={source.skeleton_id}, actual={payload.get('skeleton_id')}"
        )
    frame_pairs = payload.get("frame_pairs")
    if not isinstance(frame_pairs, list) or not frame_pairs:
        raise RuntimeError(f"{stage} manifest has no frame_pairs for {source.session_id}")


def _validate_four_camera_coverage(
    observations: int,
    visual_frames: int,
    stage: str,
    session: str,
) -> None:
    expected = visual_frames * 4
    if observations != expected:
        raise RuntimeError(
            f"{stage} four-camera coverage mismatch for {session}: expected={expected}, actual={observations}"
        )


def _read_required_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _read_required_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _csv_int(row: dict[str, str], key: str) -> int:
    try:
        return int(row.get(key, ""))
    except (TypeError, ValueError):
        return -1


def _csv_row_count(path: Path) -> int:
    rows = _read_required_csv(path)
    if not rows:
        raise RuntimeError(f"Expected at least one data row: {path}")
    return len(rows)



def _observation_keys(rows, session, frame_pairs=None):
    keys = [(int(row["camera"]), int(row["visual_frame"])) for row in rows]
    if not keys or len(keys) != len(set(keys)):
        raise RuntimeError(f"Empty or duplicate observation keys for {session}")
    if any(row.get("session") != session for row in rows):
        raise RuntimeError(f"Observation session mismatch for {session}")
    frames = {key[1] for key in keys}
    if frame_pairs is not None:
        expected_frames = [int(pair["visual_frame"]) for pair in frame_pairs]
        if len(expected_frames) != len(set(expected_frames)) or frames != set(expected_frames):
            raise RuntimeError(f"Manifest/frame-key mismatch for {session}")
    if set(keys) != {(camera, frame) for camera in (1, 2, 3, 4) for frame in frames}:
        raise RuntimeError(f"Incomplete four-camera keys for {session}")
    return set(keys)


def _compare_bvh_keys(run_dir, session, keys, rows=None):
    path = run_dir / "mocap_camera_alignment" / session / "from_bvh" / "training_data" / "frames.csv"
    if not path.exists():
        return  # Standalone masks/repair are supported.
    bvh_rows = _read_required_csv(path)
    if _observation_keys(bvh_rows, session) != keys:
        raise RuntimeError(f"Cross-stage frame-key mismatch for {session}")
    if rows is not None:
        images = {(int(r["camera"]), int(r["visual_frame"])): r["image_path"] for r in bvh_rows}
        if any(Path(r["image_path"]) != Path(images[(int(r["camera"]), int(r["visual_frame"]))]) for r in rows):
            raise RuntimeError(f"Cross-stage RGB selection mismatch for {session}")


def _validate_mask_media(rows, project_root):
    for row in rows:
        mask = cv2.imread(str(project_root / row["mask_path"]), cv2.IMREAD_GRAYSCALE)
        image = cv2.imread(str(project_root / row["image_path"]))
        if mask is None or image is None or mask.shape != image.shape[:2]:
            raise RuntimeError(f"Unreadable or wrong-sized mask/RGB: {row['mask_path']}")
        if not np.isin(mask, [0, 255]).all() or np.count_nonzero(mask) != int(row["mask_area"]) or not mask.any():
            raise RuntimeError(f"Invalid mask values/area: {row['mask_path']}")
        box = [float(row[f"bbox_{axis}"]) for axis in ("x1", "y1", "x2", "y2")]
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise RuntimeError(f"Invalid normalized bbox: {row['mask_path']}")


def _validate_repair_media(run_dir, root, session, keys, project_root):
    index = run_dir / "rgb_human_masks" / session / "masks_index.csv"
    if not index.exists():
        raise FileNotFoundError(f"Run-local masks index required for joint validation: {index}")
    rows = _read_required_csv(index)
    if _observation_keys(rows, session) != keys:
        raise RuntimeError(f"Mask/repair frame-key mismatch for {session}")
    for row in rows:
        stem = f"frame{row['visual_frame']}_{Path(row['image_path']).stem}"
        camera = root / f"camera_{row['camera']}"
        mask = cv2.imread(str(camera / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        repaired = cv2.imread(str(camera / INPAINTING_BACKEND / f"{stem}.jpg"))
        original = cv2.imread(str(project_root / row["image_path"]))
        if mask is None or repaired is None or original is None or mask.shape != original.shape[:2] or repaired.shape != original.shape:
            raise RuntimeError(f"Missing or wrong-sized repair output: {camera / stem}")
        if not np.isin(mask, [0, 128, 255]).all():
            raise RuntimeError(f"Invalid repair-mask encoding: {camera / stem}")


def _video_frames(path, expected):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != expected:
            raise RuntimeError(f"Validation video missing/incomplete: {path}")
        ok, _ = cap.read()
        if not ok:
            raise RuntimeError(f"Validation video cannot decode: {path}")
    finally:
        cap.release()
