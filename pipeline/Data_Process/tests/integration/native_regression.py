"""Independent raw inventory and exact historical native-array regression.

Run with Tactile Python, PYTHONDONTWRITEBYTECODE=1. Freeze never imports the
implementation under test; rebuild reads only raw/config/quality inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def schema(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: {"shape": list(z[k].shape), "dtype": str(z[k].dtype),
                    "nan_count": int(np.isnan(z[k]).sum()) if z[k].dtype.kind in "fc" else 0}
                for k in z.files}


def compare(expected, actual):
    """Exact shape/dtype/NaN/value comparison; bounded, actionable differences."""
    differences = []
    with np.load(expected, allow_pickle=False) as a, np.load(actual, allow_pickle=False) as b:
        for key in sorted(set(a.files) | set(b.files)):
            if key not in a.files or key not in b.files:
                differences.append({"field": key, "reason": "missing_field", "expected": key in a.files, "actual": key in b.files})
                continue
            x, y = a[key], b[key]
            if x.shape != y.shape or x.dtype != y.dtype:
                differences.append({"field": key, "reason": "shape_or_dtype", "expected_shape": list(x.shape), "actual_shape": list(y.shape), "expected_dtype": str(x.dtype), "actual_dtype": str(y.dtype)})
                continue
            mask = (x != y)
            if x.dtype.kind in "fc":
                xn, yn = np.isnan(x), np.isnan(y)
                if not np.array_equal(xn, yn):
                    differences.append({"field": key, "reason": "nan_positions", "count": int(np.count_nonzero(xn != yn)), "first_indices": np.argwhere(xn != yn)[:8].tolist()})
                mask &= ~(xn & yn)
            if np.any(mask):
                positions = np.argwhere(mask)[:8]
                examples = [{"index": p.tolist(), "expected": str(x[tuple(p)]), "actual": str(y[tuple(p)])} for p in positions]
                differences.append({"field": key, "reason": "values", "count": int(np.count_nonzero(mask)), "examples": examples})
    return differences


def freeze(root, output):
    """Find real raw by original recording identity, then verify frozen hashes."""
    root, output = Path(root).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    old = root / "tactile_pipeline"
    with (old / "inputs/raw_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        inventory = list(csv.DictReader(f))
    records, counts = [], {}
    for r in inventory:
        rec = Path(r["original_source_csv"]).parent.name
        folder = root / "1_Data" / r["date"] / r["subject"] / rec
        source = folder / Path(r["original_source_csv"]).name
        if not source.exists():
            candidates = list(folder.glob("*" + r["side"] + "*.csv"))
            source = candidates[0] if len(candidates) == 1 else source
        ref = old / "data/dataset" / r["date"] / r["subject"] / r["session"] / (r["side"] + ".npz")
        item = {"historical": r, "raw_path": str(source), "reference_path": str(ref), "recording": rec, "errors": []}
        if source.is_file():
            item["raw_sha256"] = sha(source)
            with source.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                item["raw_columns"] = reader.fieldnames
                item["raw_rows"] = sum(1 for _ in reader)
            if item["raw_sha256"] != r["raw_csv_sha256"]:
                item["errors"].append("raw_hash_mismatch")
            if item["raw_rows"] != int(r["rows"]):
                item["errors"].append("raw_rows_mismatch")
        else:
            item["errors"].append("raw_missing")
        metas = [p for p in (folder / "meta.json", folder / "metadata.json") if p.is_file()]
        metadata = metas[0] if len(metas) == 1 else None
        item["metadata_path"] = str(metadata) if metadata else None
        item["metadata_sha256"] = sha(metadata) if metadata else None
        if r["relative_metadata"] and item["metadata_sha256"] != r["metadata_sha256"]:
            item["errors"].append("metadata_missing_or_hash_mismatch")
        quality = old / "data/quality_rows" / r["date"] / r["subject"] / (rec + ".npz")
        item["quality_path"] = str(quality) if quality.is_file() else None
        item["quality_sha256"] = sha(quality) if quality.is_file() else None
        item["reference_sha256"] = sha(ref)
        item["reference_schema"] = schema(ref)
        with np.load(ref, allow_pickle=False) as z:
            item["branch_cells"] = {
                "fault": int(np.count_nonzero(z["original48"] != z["fault_repaired48"])),
                "impulse": int(np.count_nonzero(z["fault_repaired48"] != z["impulse_only48"])),
                "baseline": int(np.count_nonzero(z["impulse_only48"] != z["processed48"])),
                "nonconstant_baseline": int(np.count_nonzero(z["estimated_baseline48"] != z["constant_baseline48"]))}
            item["has_quality"] = r["side"] + "_valid" in z.files
            item["has_wall_clock"] = bool(np.isfinite(z["wall_time_day_s"]).any())
        for error in item["errors"]:
            counts[error] = counts.get(error, 0) + 1
        records.append(item)
    result = {"schema_version": 1, "python": platform.python_version(), "numpy": np.__version__, "project_root": str(root), "inventory_sha256": sha(old / "inputs/raw_manifest.csv"), "anchors_sha256": sha(old / "configs/calibration_anchors.json"), "records": records, "summary": {"feet": len(records), "sessions": len({(r["historical"]["date"], r["historical"]["session"]) for r in records}), "errors": counts, "with_quality": sum(r["has_quality"] for r in records), "with_wall_clock": sum(r["has_wall_clock"] for r in records)}}
    dump(output, result)
    print(json.dumps(result["summary"]))


def rebuild(manifest, output, sessions=None):
    manifest, output = Path(manifest), Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    frozen = json.loads(manifest.read_text())
    root = Path(frozen["project_root"])
    code_files = [p for module in ('common', 'pipeline', 'vision', 'pressure') for p in (root / 'Data_Process' / module).rglob('*.py')]
    code_files.append(root / 'Data_Process/run_pipeline.py')
    code_start = {str(p.relative_to(root)): sha(p) for p in sorted(code_files)}
    dump(output / 'code_identity_start.json', code_start)
    sys.path.insert(0, str(root))
    from Data_Process.pressure.processing import process_side
    results = []
    for record in frozen["records"]:
        r = record["historical"]
        if sessions and r["session"] not in sessions:
            continue
        result = {"date": r["date"], "session": r["session"], "side": r["side"], "reference_sha256": record["reference_sha256"], "branch_cells": record["branch_cells"], "has_quality": record["has_quality"], "has_wall_clock": record["has_wall_clock"]}
        try:
            if record["errors"]:
                raise ValueError(record["errors"])
            for field in ("raw", "metadata", "quality", "reference"):
                path = record.get(field + "_path")
                if path and sha(path) != record[field + "_sha256"]:
                    raise ValueError("frozen input changed: " + field)
            dest = output / "native" / r["date"] / r["subject"] / r["session"] / (r["side"] + ".npz")
            result["processing_manifest"] = process_side(record["raw_path"], session_id=r["session"], side=r["side"], output_path=dest, metadata_path=record["metadata_path"] if r["relative_metadata"] else None, quality_path=record["quality_path"], anchors_path=root / "Data_Process/pressure/configs/calibration_anchors.json", raw_manifest_path=root / "tactile_pipeline/inputs/raw_manifest.csv", expected_raw_sha256=record["raw_sha256"], expected_metadata_sha256=r["metadata_sha256"] or None, legacy_advisory_channels0=json.loads(r["legacy_advisory_channels0"]), date=r["date"], project_root=root)
            result["differences"] = compare(record["reference_path"], dest)
            result["status"] = "PASS" if not result["differences"] else "FAIL"
            result["actual_sha256"] = sha(dest)
        except Exception as error:
            result.update(status="ERROR", error=f"{type(error).__name__}: {error}")
        results.append(result)
        with (output / "results.jsonl").open("a") as f:
            f.write(json.dumps(result, ensure_ascii=False, default=str) + "\n")
        if len(results) % 50 == 0:
            print("completed", len(results), flush=True)
    code_end = {str(p.relative_to(root)): sha(p) for p in sorted(code_files)}
    dump(output / 'code_identity_end.json', code_end)
    summary = {"feet": len(results), "pass": sum(r["status"] == "PASS" for r in results), "fail": sum(r["status"] == "FAIL" for r in results), "error": sum(r["status"] == "ERROR" for r in results), "numpy": np.__version__, "code_changed_during_run": code_start != code_end, "manifest_sha256": sha(manifest), "comparison": "field sets, shape, dtype, NaN positions and values exact; NPZ archive bytes reported separately"}
    dump(output / "summary.json", summary)
    print(json.dumps(summary))
    return 0 if summary["pass"] == len(results) and results and not summary['code_changed_during_run'] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("freeze")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = sub.add_parser("rebuild")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sessions", help="optional comma-separated subset")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze(args.root, args.output)
    else:
        raise SystemExit(rebuild(args.manifest, args.output, set(args.sessions.split(",")) if args.sessions else None))
