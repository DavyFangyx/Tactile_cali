"""Native pressure replay from explicit raw CSV, preserving all source rows.

The numerical order is frozen: fault repair -> audit -> isolated impulse;
baseline is fitted on fault-repaired values, then subtracted from impulse-only.
Quality is a frozen input from the retired PressureWasher chain, never inferred.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from Data_Process.pressure.fault_cell import repair as repair_fault_bursts
from Data_Process.pressure.quality_rules import analyze
from Data_Process.pressure.noise_model import process
from Data_Process.pressure.baseline_core import make_baseline
from Data_Process.pressure.quality_rows import load_quality_file

CONFIG_ROOT = Path(__file__).resolve().parent / "configs"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _json_values(values):
    """Non-finite malformed-source values remain NaN in NPZ, null in JSON audit."""
    return [float(v) if np.isfinite(v) else None for v in np.asarray(values)]


def _protect(path, project_root=None):
    from Data_Process.common.storage import ensure_new_output
    path = Path(path)
    return ensure_new_output(path, project_root=project_root)


def _manifest_record(path, session_id, side, date):
    if path is None:
        return None
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["session"] == session_id
                and r["side"] == side and (date is None or r["date"] == date)]
    if len(rows) > 1:
        raise ValueError("ambiguous raw manifest identity")
    return rows[0] if rows else None


def process_side(csv_path, *, session_id, side, output_path, metadata_path=None,
                 quality_path=None, anchors_path=None, raw_manifest_path=None,
                 expected_raw_sha256=None, expected_metadata_sha256=None,
                 legacy_advisory_channels0=(), date=None, project_root=None):
    """Build one native NPZ. Missing quality/clock permits numeric replay only.

    An anchor needs raw identity proof: a matching manifest raw hash, an
    anchor raw_csv_sha256, or the caller's explicit expected_raw_sha256.
    No rows are sorted, dropped, interpolated or deduplicated. Changes and
    provenance are returned to the run owner, and do not alter native schema.
    """
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    src = Path(csv_path).resolve()
    out = _protect(output_path, project_root)
    if out.suffix != ".npz":
        raise ValueError("native output must end in .npz")
    raw_hash = sha(src)
    record = _manifest_record(raw_manifest_path, session_id, side, date)
    if record:
        if raw_hash != record["raw_csv_sha256"]:
            raise ValueError("raw CSV hash does not match frozen manifest")
        if not legacy_advisory_channels0:
            legacy_advisory_channels0 = json.loads(record["legacy_advisory_channels0"])
    if expected_raw_sha256 is not None and raw_hash != expected_raw_sha256:
        raise ValueError("raw CSV hash does not match expected hash")
    with src.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or not all(str(c) in fields for c in range(1,49)):
        raise ValueError("pressure schema needs channels 1..48")
    xraw = np.array([[float(a[str(c)]) for c in range(1,49)] for a in rows], dtype=float).reshape(-1,48)
    n = len(xraw)
    if record and n != int(record["rows"]):
        raise ValueError("raw row count does not match frozen manifest")
    x, burstmask, (fr,fc,fb,fa) = repair_fault_bursts(xraw)
    native = np.array([float(a["t_us"])/1e6 for a in rows],float) if "t_us" in fields else np.full(n,np.nan)
    epoch = np.nan
    metadata_hash = None
    if metadata_path is not None:
        metadata_hash = sha(metadata_path)
        expected_meta = expected_metadata_sha256 or (record.get("metadata_sha256") if record else None)
        if expected_meta and metadata_hash != expected_meta:
            raise ValueError("metadata hash does not match expected hash")
        meta = json.loads(Path(metadata_path).read_text(encoding="utf-8-sig"))
        iso = meta.get("started_at_iso", "")
        if iso:
            dt = datetime.datetime.fromisoformat(iso)
            if date is not None and dt.strftime("%Y%m%d") != date:
                raise ValueError("metadata date disagrees with session date")
            epoch = dt.hour*3600+dt.minute*60+dt.second+dt.microsecond/1e6
    wall = native+epoch if np.isfinite(epoch) else np.full(n,np.nan)
    legacy = np.zeros(48,bool)
    ids = list(legacy_advisory_channels0)
    if not all(isinstance(c,int) and 0 <= c < 48 for c in ids):
        raise ValueError("legacy advisory channel out of range")
    legacy[ids] = True
    q = analyze(x,native,wall,legacy)
    a = process(x,q["temporal_segment_id"])
    den = a["impulse_only"]
    aa = [] if anchors_path is None else [a for a in json.loads(Path(anchors_path).read_text())
                                         if a["session"] == session_id and a["side"] == side]
    for anchor in aa:
        bound_hash = anchor.get("raw_csv_sha256")
        if bound_hash and bound_hash != raw_hash:
            raise ValueError("anchor raw hash mismatch")
        if record is None and expected_raw_sha256 is None and bound_hash is None:
            raise ValueError("anchor source rows need frozen raw hash binding")
        for key in ("fit_rows", "holdout_rows"):
            rr = np.asarray(anchor.get(key,[]),int)
            if np.any((rr<0)|(rr>=n)):
                raise ValueError("anchor rows out of bounds")
        fit = np.asarray(anchor["fit_rows"],int)
        if not q["row_alignment_eligible"][fit].all():
            raise ValueError("anchor fit rows are not alignment eligible")
    constant,b,applied,b0,fit = make_baseline(x,q["temporal_segment_id"],q["row_alignment_eligible"],aa,[])
    fixed = np.maximum(den-constant,0)
    processed = np.maximum(den-b,0)
    # Preserve invalid raw values and expose the failure as a capability limit;
    # finite historic inputs follow the original rebuild assertions exactly.
    if np.isfinite(xraw).all() and (xraw>=0).all():
        if not (np.isfinite(processed).all() and (processed>=0).all()):
            raise ValueError("non-finite or negative processed values")
        if not np.array_equal(processed[~q["row_alignment_eligible"]],den[~q["row_alignment_eligible"]]):
            raise ValueError("ineligible rows changed by baseline")
    payload = dict(original48=xraw,fault_repaired48=x,impulse_only48=den,denoised48=den,
        constant_corrected48=fixed,processed48=processed,estimated_baseline48=b,
        constant_baseline48=constant,source_row0=np.arange(n),native_receive_time_s=native,
        wall_time_day_s=wall,row_alignment_eligible=q["row_alignment_eligible"],
        row_temporal_eligible=q["row_temporal_eligible"],temporal_segment_id=q["temporal_segment_id"],
        cell_valid=q["cell_valid"],cell_review_flags=q["cell_review_flags"],
        row_quality_flags=q["row_quality_flags"],
        schema_version=np.asarray("native_faultrepair_impulse_airborne_baseline_step.v3"))
    quality_hash = None
    if quality_path is not None:
        if record is None and expected_raw_sha256 is None:
            raise ValueError("quality source rows need frozen raw hash binding")
        pack = load_quality_file(quality_path)[side]
        for key,value in zip(("t_us","raw_t_us","valid","fake"),pack):
            payload[f"{side}_{key}"] = value
        quality_hash = sha(quality_path)
    out.parent.mkdir(parents=True,exist_ok=True)
    # xb avoids truncation even if a competing process creates the path.
    with out.open("xb") as f:
        np.savez_compressed(f,**payload)
    ir,ic = np.nonzero(den!=x)
    rr,cc = np.nonzero(processed!=den)
    limits = []
    if quality_path is None: limits.append("missing_quality_rows")
    if not n: limits.append("empty_pressure")
    if not np.isfinite(wall).all() or not n: limits.append("missing_wall_clock")
    if not np.isfinite(xraw).all() or (xraw<0).any(): limits.append("invalid_raw_values")
    if n>1 and np.any(np.diff(wall)<0): limits.append("nonmonotonic_wall_clock")
    return dict(schema_version=1,status="LIMITED" if limits else "COMPLETE",session_id=session_id,
        side=side,date=date,rows=n,native_path=str(out),npz_sha256=sha(out),
        csv_path=str(src),raw_csv_sha256=raw_hash,metadata_path=str(metadata_path) if metadata_path else None,
        metadata_sha256=metadata_hash,quality_path=str(quality_path) if quality_path else None,
        quality_sha256=quality_hash,pressure_epoch_day_s=float(epoch) if np.isfinite(epoch) else None,
        anchors_path=str(anchors_path) if anchors_path else None,anchors_sha256=sha(anchors_path) if anchors_path else None,
        anchor_ids=[a["anchor_id"] for a in aa],raw_manifest_sha256=sha(raw_manifest_path) if raw_manifest_path else None,
        source_row_order="unmodified",units="source_sensor_units",limitations=limits,
        baseline_channels=int((b0>0).sum()),applied_step_models=applied,
        fault_burst_values=len(fr),impulse_changed_values=len(ir),baseline_changed_values=len(rr),
        config_hashes={p.name:sha(p) for p in sorted(CONFIG_ROOT.glob("*.json"))},
        code_hashes={p.name:sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
        changes=dict(fault_cell=dict(row0=fr.tolist(),channel=fc.tolist(),before=_json_values(fb),after=_json_values(fa)),
            impulse=dict(row0=ir.tolist(),channel=(ic+1).tolist(),before=_json_values(x[ir,ic]),after=_json_values(den[ir,ic])),
            baseline=dict(row0=rr.tolist(),channel=(cc+1).tolist(),before=_json_values(den[rr,cc]),
                          after=_json_values(processed[rr,cc]),baseline=_json_values(b[rr,cc]))))


def discover_session_inputs(identity, *, quality_root):
    """Discover CSVs only within this identity's raw recording, never old data."""
    directory = Path(identity.session_dir)
    sides = {}
    metadata = directory/"meta.json"
    if not metadata.is_file(): metadata = None
    quality = None if quality_root is None else Path(quality_root)/identity.date/identity.group_id/(directory.name+".npz")
    if quality is not None and not quality.is_file(): quality = None
    for side in ("left","right"):
        paths = sorted(p for p in directory.glob("*.csv") if "pressure" in p.name.lower() and side in p.name.lower())
        if len(paths) != 1:
            raise ValueError(f"{identity.session_id}/{side}: expected one raw pressure CSV, found {len(paths)}")
        sides[side] = dict(csv_path=paths[0],metadata_path=metadata,quality_path=quality)
    return sides


def process_session(identity, output_dir, *, quality_root, anchors_path, raw_manifest_path=None, project_root=None):
    """Process both feet; no reviewed/BVH/TRC or old calibration dependency."""
    out = _protect(output_dir,project_root)
    sources = discover_session_inputs(identity,quality_root=quality_root)
    # Precheck both leaves before creating either, avoiding predictable partial runs.
    for side in sources: _protect(out/(side+".npz"),project_root)
    result = {}
    for side,kwargs in sources.items():
        quality_unbound = kwargs["quality_path"] is not None and _manifest_record(raw_manifest_path,identity.session_id,side,identity.date) is None
        if quality_unbound:
            kwargs = dict(kwargs,quality_path=None)
        result[side] = process_side(**kwargs,session_id=identity.session_id,side=side,
            date=identity.date,output_path=out/(side+".npz"),anchors_path=anchors_path,
            raw_manifest_path=raw_manifest_path,project_root=project_root)
        if quality_unbound:
            result[side]["limitations"].append("quality_binding_missing")
    return dict(schema_version=1,session_id=identity.session_id,date=identity.date,
        group_id=identity.group_id,recording=Path(identity.session_dir).name,sides=result,
        native_paths={side:r["native_path"] for side,r in result.items()},
        status="COMPLETE" if all(r["status"]=="COMPLETE" for r in result.values()) else "LIMITED")
