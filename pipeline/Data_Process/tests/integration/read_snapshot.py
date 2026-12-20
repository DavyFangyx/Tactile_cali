"""Read a relocated multimodal snapshot without importing production code.

python /absolute/path/read_snapshot.py /relocated/snapshot --report /report.json
The default requires pressure; --allow-rgb-only is for historical fixtures.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def read_snapshot(root, require_pressure=True):
    root = Path(root).resolve(strict=True)
    errors, records, hashes = [], [], {}

    def resolve(value):
        path = Path(value)
        if path.is_absolute() or "\\" in value or "://" in value:
            raise ValueError("external/nonportable reference: " + value)
        result = (root / path).resolve(strict=True)
        if not result.is_relative_to(root):
            raise ValueError("escaping reference: " + value)
        if not result.is_file():
            raise ValueError("reference is not a file: " + value)
        return result

    def paths(value):
        if isinstance(value, dict):
            for key, val in value.items():
                if key.endswith("_path") and isinstance(val, str):
                    resolve(val)
                elif key.endswith("_paths") and isinstance(val, (dict, list)):
                    for item in (val.values() if isinstance(val, dict) else val):
                        if isinstance(item, str):
                            resolve(item)
                else:
                    paths(val)
        elif isinstance(value, list):
            for item in value:
                paths(item)

    for metafile in sorted(root.glob("rgb/**/meta.json")):
        label = str(metafile.relative_to(root))
        try:
            meta = json.loads(metafile.read_text())
            paths(meta)
            calibration = json.loads(resolve(meta['calibration_path']).read_text())
            for camera in ('cam1', 'cam2', 'cam3', 'cam4'):
                values = calibration['cameras'][camera]
                for field, shape in (('K', (3, 3)), ('R', (3, 3)), ('t', (3,))):
                    array = np.asarray(values[field])
                    if array.shape != shape or not np.isfinite(array).all():
                        raise ValueError('invalid camera calibration ' + camera + '/' + field)
                if not np.isfinite(np.asarray(values['D'])).all():
                    raise ValueError('invalid camera distortion')
            bridge = calibration['mocap_raw_to_checkerboard_world']
            if np.asarray(bridge['R']).shape != (3, 3) or np.asarray(bridge['t']).shape != (3,):
                raise ValueError('invalid raw-to-world bridge')
            bvh = resolve(meta['bvh_path'])
            header = bvh.read_text().split('MOTION', 1)
            if len(header) != 2 or len(re.findall(r'^\s*(?:ROOT|JOINT)\s+', header[0], re.MULTILINE)) != 23:
                raise ValueError('BVH source does not contain 23 named joints')
            if not re.search(r'Frame Time:\s*[0-9.eE+-]+', header[1]):
                raise ValueError('missing BVH motion frame time')
            frames = meta["frames"]
            keys = [(int(f["camera"]), int(f["visual_frame"])) for f in frames]
            if len(set(keys)) != len(keys):
                raise ValueError("duplicate observation keys")
            by_frame = {}
            for camera, frame in keys:
                by_frame.setdefault(frame, set()).add(camera)
            if any(cameras != {1, 2, 3, 4} for cameras in by_frame.values()):
                raise ValueError("incomplete four-camera observation group")
            for frame in frames:
                dimensions = []
                for field in ("image_path", "human_mask_path"):
                    image_path = resolve(frame[field])
                    with Image.open(image_path) as im:
                        im.load()
                        dimensions.append(im.size)
                        if field != "image_path":
                            values = np.unique(np.asarray(im))
                            if not set(values.tolist()).issubset({0, 1, 128, 255}):
                                raise ValueError(f"invalid mask encoding {field}: {values[:12]}")
                if len(set(dimensions)) != 1:
                    raise ValueError("RGB/mask dimension mismatch")
                if dimensions[0] != tuple(calibration['image_size_px']):
                    raise ValueError('RGB/calibration image-size mismatch')
            with resolve(meta["joints_3d_world_path"]).open(encoding="utf-8-sig", newline="") as f:
                joint_rows = list(csv.DictReader(f))
            joints = {}
            for row in joint_rows:
                vf = int(row["visual_frame"])
                if row["session"] != meta["session"]:
                    raise ValueError("joint session mismatch")
                point = [float(row[k]) for k in ("x_world", "y_world", "z_world")]
                if not np.isfinite(point).all():
                    raise ValueError("nonfinite BVH23 point")
                if row["joint"] in joints.setdefault(vf, set()):
                    raise ValueError("duplicate joint")
                joints[vf].add(row["joint"])
            if set(joints) != set(by_frame) or any(len(v) != 23 for v in joints.values()):
                raise ValueError("BVH23 frame/joint coverage mismatch")
            pressure_candidates = list(root.glob(f"pressure/{meta['date']}/*/{meta['session']}/aligned_pressure.npz"))
            if require_pressure and len(pressure_candidates) != 1:
                raise ValueError("expected exactly one aligned pressure file")
            pressure_result = None
            if pressure_candidates:
                p = pressure_candidates[0]
                if require_pressure and resolve(meta.get('pressure_path', '')) != p.resolve():
                    raise ValueError('meta pressure reference does not identify session aligned file')
                with np.load(p, allow_pickle=False) as z:
                    required = {"camera", "visual_frame", "target_wall_time_s", "left48", "right48", "valid", "fake"}
                    required |= {'units', 'schema_version', 'out_of_span', 'usable'}
                    for side in ('left', 'right'):
                        required |= {side + '_' + suffix for suffix in ('value_row0', 'quality_row0', 'selected_value_time_s', 'selected_quality_time_s', 'value_time_residual_s', 'quality_time_residual_s', 'valid', 'fake', 'value_out_of_span', 'quality_out_of_span', 'out_of_span', 'source_usable', 'usable', 'row_quality_flags', 'cell_valid', 'cell_review_flags')}
                    if not required.issubset(z.files):
                        raise ValueError("missing aligned fields: " + str(sorted(required - set(z.files))))
                    pkeys = list(zip(z["camera"].astype(int).tolist(), z["visual_frame"].astype(int).tolist()))
                    if len(set(pkeys)) != len(pkeys) or set(pkeys) != set(keys):
                        raise ValueError("pressure observation keys mismatch")
                    if require_pressure:
                        for frame in frames:
                            row = frame.get('pressure_row')
                            if not isinstance(row, int) or not 0 <= row < len(pkeys) or pkeys[row] != (int(frame['camera']), int(frame['visual_frame'])):
                                raise ValueError('meta pressure_row index/key mismatch')
                    n = len(keys)
                    for field in z.files:
                        arr = z[field]
                        if arr.ndim and arr.shape[0] != n:
                            raise ValueError(f"pressure first dimension mismatch: {field} {arr.shape}")
                    for field in ("left48", "right48"):
                        if z[field].shape != (n, 48) or not np.isfinite(z[field]).all():
                            raise ValueError("invalid pressure shape/values: " + field)
                    if not np.isfinite(z["target_wall_time_s"]).all():
                        raise ValueError("nonfinite pressure targets")
                    for field in ("valid", "fake"):
                        if not set(np.unique(z[field]).tolist()).issubset({0, 1}):
                            raise ValueError("invalid pressure flags")
                    if str(z['units']) != 'source_sensor_units':
                        raise ValueError('unexpected pressure units')
                    for side in ('left', 'right'):
                        for suffix in ('cell_valid', 'cell_review_flags'):
                            if z[side + '_' + suffix].shape != (n, 48):
                                raise ValueError('pressure cell-quality dimension mismatch')
                        for suffix in ('value_row0', 'quality_row0'):
                            if z[side + '_' + suffix].shape != (n,) or np.any(z[side + '_' + suffix] < 0):
                                raise ValueError('invalid pressure source-row indices')
                        for kind in ('value', 'quality'):
                            selected = z[side + '_selected_' + kind + '_time_s']
                            if not np.array_equal(z[side + '_' + kind + '_time_residual_s'], selected - z['target_wall_time_s']):
                                raise ValueError('pressure residual does not match selected source time')
                        usable = z[side + '_source_usable'].astype(bool) & ~z[side + '_out_of_span'].astype(bool) & z[side + '_valid'].astype(bool) & ~z[side + '_fake'].astype(bool)
                        if not np.array_equal(z[side + '_usable'], usable):
                            raise ValueError('pressure usable flag is inconsistent')
                    expected_fake = np.maximum(z['left_fake'], z['right_fake'])
                    expected_valid = np.minimum(np.minimum(z['left_valid'], z['right_valid']), 1 - expected_fake)
                    if not np.array_equal(z['fake'], expected_fake) or not np.array_equal(z['valid'], expected_valid):
                        raise ValueError('combined pressure valid/fake rules differ')
                    if not np.array_equal(z['usable'], z['left_usable'] & z['right_usable']):
                        raise ValueError('combined pressure usable rule differs')
                    pressure_result = {"path": str(p.relative_to(root)), "keys": z.files, "observations": n, "valid": int(z["valid"].sum()), "fake": int(z["fake"].sum())}
            hashes[label] = hashlib.sha256(metafile.read_bytes()).hexdigest()
            records.append({"date": meta["date"], "session": meta["session"], "observations": len(keys), "logical_frames": len(by_frame), "joint_rows": len(joint_rows), "pressure": pressure_result})
        except Exception as error:
            errors.append({"meta": label, "error": f"{type(error).__name__}: {error}"})
    if not records and not errors:
        errors.append({"error": "no recording meta.json found"})
    return {"status": "PASS" if not errors else "FAIL", "snapshot_root": str(root), "independent_reader": True, "production_imports": False, "require_pressure": require_pressure, "sessions": records, "errors": errors, "meta_sha256": hashes, "external_references": 0 if not errors else None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--allow-rgb-only", action="store_true")
    args = parser.parse_args()
    report = read_snapshot(args.snapshot, not args.allow_rgb_only)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "sessions": len(report["sessions"]), "errors": report["errors"]}, ensure_ascii=False))
    raise SystemExit(report["status"] != "PASS")
