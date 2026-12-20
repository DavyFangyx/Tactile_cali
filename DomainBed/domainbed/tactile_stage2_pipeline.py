"""Stage-2 component x treatment comparison pipeline skeleton.

Mainline assumptions (following the updated experimental design):

* Treatments act on already derived components (``apply_treatment``), with
  explicit static references / region masks and explicit applicability status.
* For every outer LOSO fold, both the before and after encoders are retrained
  with the *same* encoder template using only source-domain training/validation
  splits (the outer test environment is excluded from encoder fitting and
  readout training; no test-subject leakage).
* Results compare before/after U_Q, delta U_Q(i,a), cross-subject action
  B_cross, physical/encoded restoration of removed reference quantities,
  combination-increment changes and optional explicit reference-feature
  controls.  A treated output plus removed reference quantity is never
  silently concatenated into the treated prediction head; recovery/combination
  controls are explicitly labelled.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import shutil
import time

# Deterministic cuBLAS workspace must be configured before CUDA cuBLAS
# initialization when torch.use_deterministic_algorithms(True) is enabled.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from domainbed import tactile_components as TC
from domainbed import tactile_treatments as TT
from domainbed import tactile_static_reference as SR
from domainbed import component_analysis as CA
from domainbed import networks
from domainbed.lib import splits
from domainbed.scripts import pretrain_component_encoder as PT


def _save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def _write_csv(path, rows, fieldnames=None):
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        if rows:
            for r in rows:
                w.writerow({k: r.get(k, "") for k in fieldnames})
    return fieldnames


def _cap_indices(idx, cap):
    idx = np.asarray(idx, dtype=np.int64)
    if cap is None or len(idx) <= cap:
        return idx
    sel = np.unique(np.linspace(0, len(idx) - 1, cap).round().astype(int))
    return idx[sel]


def component_sample_validity_mask(cache, component_id):
    """Return bool [N] whether each sample has any valid V element.

    Uses the cache's memory-mapped V array in chunks so full large caches do
    not need to be materialized in memory.
    """
    _, vm = cache._load_mm(component_id)
    n = int(vm.shape[0])
    out = np.zeros((n,), dtype=bool)
    if n == 0:
        return out
    chunk = 256
    for start in range(0, n, chunk):
        block = np.asarray(vm[start:start + chunk]).astype(bool)
        out[start:start + len(block)] = TT.sample_validity_mask(block)
    return out


def _coverage_fraction(num, den):
    return float(num) / float(den) if den else None


def _coverage_fields(common_all, train_raw, train_used, eval_raw, eval_used):
    common_b = np.asarray(common_all, dtype=bool)
    return {
        "n_total": int(len(common_b)),
        "n_evaluable": int(common_b.sum()),
        "n_train_total": int(len(train_raw)),
        "n_train_evaluable": int(len(train_used)),
        "n_eval_total": int(len(eval_raw)),
        "n_eval_evaluable": int(len(eval_used)),
        "coverage": _coverage_fraction(int(common_b.sum()), len(common_b)),
        "coverage_train": _coverage_fraction(len(train_used),
                                              len(train_raw)),
        "coverage_eval": _coverage_fraction(len(eval_used), len(eval_raw)),
    }


def _encoder_subset_metadata(evaluability_all, fold, train_raw, val_raw,
                             train_used, val_used, partner_component=None):
    """Build shared before/after encoder subset metadata (source fold only)."""
    train_used = np.asarray(train_used, dtype=np.int64)
    val_used = np.asarray(val_used, dtype=np.int64)
    train_raw = np.asarray(train_raw, dtype=np.int64)
    val_raw = np.asarray(val_raw, dtype=np.int64)
    return {
        "rule": evaluability_all["rule"],
        "common_evaluable_subset": True,
        "source_domain_only": True,
        "test_env_excluded": True,
        "partner_component": partner_component,
        "partner_valid_mask_required": bool(partner_component is not None),
        "n_train_source_fold_total": int(len(fold["train"])),
        "n_val_source_fold_total": int(len(fold["val"])),
        "n_train_total": int(len(train_raw)),
        "n_train_evaluable": int(len(train_used)),
        "n_train_encoder": int(len(train_used)),
        "n_val_total": int(len(val_raw)),
        "n_val_evaluable": int(len(val_used)),
        "n_val_encoder": int(len(val_used)),
        "coverage_train_encoder": _coverage_fraction(
            len(train_used), len(train_raw)),
        "coverage_val_encoder": _coverage_fraction(
            len(val_used), len(val_raw)),
        "train_indices_hash": _hash_indices(train_used),
        "val_indices_hash": _hash_indices(val_used),
        "encoder_train_indices_hash": _hash_indices(train_used),
        "encoder_val_indices_hash": _hash_indices(val_used),
        "sample_indices_shared_before_after": True,
    }


def _encoder_subset_fields(meta):
    return {
        "n_train_encoder": int(meta["n_train_encoder"]),
        "n_val_encoder": int(meta["n_val_encoder"]),
        "encoder_train_indices_hash": meta["encoder_train_indices_hash"],
        "encoder_val_indices_hash": meta["encoder_val_indices_hash"],
        "coverage_train_encoder": meta["coverage_train_encoder"],
        "coverage_val_encoder": meta["coverage_val_encoder"],
    }


# ---------------------------------------------------------------------------
# Source raw-field / event helpers for treatment context
# ---------------------------------------------------------------------------
def load_source_raw_field(cache):
    """Load original raw window tensor and convert to unified F/validity.

    Uses ``manifest['source_cache']['dir']`` and ``meta['src_index']`` when
    available.  Returns ``(raw_X, F, V_field)`` or ``None`` if the source raw
    cache is unavailable (never fabricates fields).
    """
    sc = cache.manifest.get("source_cache") or {}
    src_dir = sc.get("dir")
    if not src_dir or not os.path.isdir(src_dir):
        return None
    xp = os.path.join(src_dir, "X.npy")
    if not os.path.exists(xp):
        return None
    if "src_index" not in cache.meta:
        # cache rows may directly match source rows only if equal length
        return None
    idx = np.asarray(cache.meta["src_index"], dtype=np.int64)
    mm = np.load(xp, mmap_mode="r")
    raw = np.asarray(mm[idx], dtype=np.float32)
    sensor = cache.sensor
    finite = np.isfinite(raw)
    cell_valid = np.asarray(sensor["active_mask"], dtype=bool)
    V_field = finite & cell_valid[None, None]
    ca = np.asarray(sensor["cell_area"], dtype=np.float32)
    if ca.ndim == 3:
        area = ca[None, None]
    else:
        # per-sample area already aligned to cache rows (sensor arrays stored
        # full aligned when prepare writes cache; re-index via meta if needed)
        if ca.shape[0] == raw.shape[0]:
            area = ca[:, None]
        else:
            area = ca[None, None]
    F = np.where(V_field, raw * area, 0.0).astype(np.float32)
    return raw, F, V_field


def load_source_raw_X(cache, sample_indices=None):
    """Load original raw pressure/ADC windows (not converted field)."""
    sc = cache.manifest.get("source_cache") or {}
    src_dir = sc.get("dir")
    if not src_dir or not os.path.isdir(src_dir):
        return None
    xp = os.path.join(src_dir, "X.npy")
    if not os.path.exists(xp) or "src_index" not in cache.meta:
        return None
    idx = np.asarray(cache.meta["src_index"], dtype=np.int64)
    if sample_indices is not None:
        si = np.asarray(sample_indices, dtype=np.int64)
        idx = idx[si]
        if idx.ndim == 0:
            idx = idx[None]
    mm = np.load(xp, mmap_mode="r")
    return np.asarray(mm[idx], dtype=np.float32)


def compute_event_intervals_for_cache(cache, raw_X=None, sample_indices=None):
    """Compute complete single-event intervals from raw contact mask."""
    if raw_X is None:
        raw_X = load_source_raw_X(cache, sample_indices=sample_indices)
        if raw_X is None:
            loaded = load_source_raw_field(cache)
            if loaded is None:
                return None
            raw_X = loaded[0]
            if sample_indices is not None:
                raw_X = raw_X[np.asarray(sample_indices, dtype=np.int64)]
    hz = float(cache.manifest.get("config", {}).get("hz", 1.0))
    sensor = dict(cache.sensor)
    sensor["hz"] = hz
    H, W = raw_X.shape[-2], raw_X.shape[-1]
    # event intervals need only raw-input contact threshold/active cells; use
    # static unit cell area so per-sample cache metadata does not constrain a
    # subset raw selection and no area conversion is implied
    sensor["cell_area"] = np.ones((2, H, W), dtype=np.float32)
    sensor.pop("reference_weight_by_sample", None)
    sensor["per_sample_metadata_selection_applied"] = False
    sensor["per_sample_metadata_selected_indices"] = None
    comp_cfg = dict(cache.manifest.get("config", {}).get(
        "component_config", {}))
    comp_cfg["hz"] = hz
    ctx = TC.ComponentContext(raw_X, sensor, comp_cfg)
    return TT.event_intervals_from_component_context(ctx)


def build_treatment_context_for_cache(
        cache, component_id, X, reference=None, references_by_sample=None,
        reference_by_subject=None, region_mask=None, region_name=None,
        coordinate_params=None, treatment_params=None, raw_field_F=None,
        raw_field_V=None, frame_total_L=None, weight_by_sample=None,
        weight_unit=None, event_intervals=None, reference_features=None,
        shared_split_id=None, reference_protocol=None,
        sample_indices=None, treatment_id=None):
    """Assemble a TreatmentContext for one component cache/selection.

    References may be supplied explicitly (single, per sample, or mapped from
    subject ``meta['domain']``/``meta['subject']``).  Absent references remain
    absent and lead to ``missing_reference`` rather than fabricated zeros.
    """
    N = int(X.shape[0])
    sensor = dict(cache.sensor)
    hz = float(cache.manifest.get("config", {}).get("hz", 1.0))
    sensor["hz"] = hz
    meta = cache.meta
    if sample_indices is not None:
        si = np.asarray(sample_indices, dtype=np.int64)
    else:
        si = None
    ref_list = None
    if references_by_sample is not None:
        ref_list = list(references_by_sample)
        if si is not None:
            ref_list = [ref_list[int(i)] for i in si]
        # Validate each per-sample reference against actual sample metadata
        # when metadata is present (strict subject/wear; mismatch -> None).
        sample_positions = (list(map(int, si)) if si is not None
                            else list(range(len(ref_list))))
        subj_arr = meta.get("subject")
        if subj_arr is None:
            subj_arr = meta.get("domain")
        subj_arr = np.asarray(subj_arr) if subj_arr is not None else None
        wear_arr = None
        for wk in ("wear_condition", "wear", "date"):
            if wk in meta:
                wear_arr = np.asarray(meta[wk])
                break
        sess_arr = np.asarray(meta.get("session", [])) \
            if "session" in meta else None
        for pos_i, ref in enumerate(ref_list):
            if ref is None or not isinstance(ref, dict) or \
                    not (SR.reference_subject(ref) is not None or
                         SR.reference_wear_condition(ref) is not None):
                continue
            sample_i = sample_positions[pos_i] if pos_i < len(
                sample_positions) else pos_i
            s_subj = (SR._clean_id_token(subj_arr[sample_i])
                      if subj_arr is not None and
                      sample_i < len(subj_arr) else None)
            s_wear = (SR._clean_id_token(wear_arr[sample_i])
                      if wear_arr is not None and
                      sample_i < len(wear_arr) else None)
            if s_subj is None:
                continue
            wear_source = "sample_meta"
            ref_wear = SR.reference_wear_condition(ref)
            if s_wear is None and ref_wear is not None:
                sess = (sess_arr[sample_i]
                        if sess_arr is not None and
                        sample_i < len(sess_arr) else None)
                cond = {"subject": s_subj}
                s_ident = SR.parse_recording_identity(
                    sess, condition=cond, subject=s_subj)
                r_ident = SR.reference_recording_identity(ref)
                if SR.recording_identities_match(r_ident, s_ident):
                    wear_source = "matched_recording_id"
            v = SR.validate_reference_sample_binding(
                ref, s_subj, s_wear, wear_condition_source=wear_source)
            if not v["ok"]:
                ref_list[pos_i] = None
    elif reference_by_subject is not None:
        subj = meta.get("subject")
        if subj is None:
            subj = meta.get("domain")
        subj = np.asarray(subj)
        wear_arr = None
        for wk in ("wear_condition", "wear", "date"):
            if wk in meta:
                wear_arr = np.asarray(meta[wk])
                break
        if si is not None:
            subj = subj[si]
            if wear_arr is not None:
                wear_arr = wear_arr[si]
        ref_list = []
        for pos, s in enumerate(subj.tolist()):
            wear = None
            if wear_arr is not None and pos < len(wear_arr):
                wear = SR._clean_id_token(wear_arr[pos])
            r = None
            if isinstance(reference_by_subject, dict):
                # strict (subject, wear_condition) tuple key first
                r = reference_by_subject.get((str(s), wear))
                if r is None:
                    cand = reference_by_subject.get(str(s))
                    if cand is not None:
                        rw = SR.reference_wear_condition(cand)
                        rs = SR.reference_subject(cand)
                        if (rs is None or rs == str(s)) and rw == wear:
                            r = cand
            ref_list.append(r)
    raw_F = raw_field_F
    raw_V = raw_field_V
    if raw_F is None and component_id in (
            "field.full", "load.total", "load.region", "load.peak",
            "dist.cop", "dist.relative") and frame_total_L is None:
        loaded = load_source_raw_field(cache)
        if loaded is not None:
            _, F_all, V_all = loaded
            if si is not None:
                raw_F = F_all[si]
                raw_V = V_all[si]
            else:
                raw_F = F_all
                raw_V = V_all
    elif raw_F is not None and si is not None:
        raw_F = np.asarray(raw_F)[si]
        if raw_V is not None:
            raw_V = np.asarray(raw_V)[si]
    if frame_total_L is not None and si is not None:
        frame_total_L = np.asarray(frame_total_L)[si]
    L_use = frame_total_L
    if L_use is None and raw_F is not None:
        L_use = np.asarray(raw_F, dtype=np.float64).sum(axis=(-2, -1))
        if raw_V is not None:
            L_use = np.where(np.asarray(raw_V, bool),
                             np.asarray(raw_F, float), 0.0).sum(
                axis=(-2, -1))
    ev = event_intervals
    if ev is None and (treatment_id in ("N_tau", "N_time_rel") or
                       component_id in ("N_tau", "N_time_rel")):
        ev = compute_event_intervals_for_cache(
            cache, raw_X=None, sample_indices=si)
    # region mask from named layout region if needed
    if region_mask is None and region_name is not None:
        rn = list(sensor.get("region_names", []))
        if region_name in rn:
            region_mask = np.asarray(sensor["region_masks"])[rn.index(
                region_name)]
    if reference is not None:
        ref = reference
    elif ref_list is not None:
        ref = None
    else:
        ref = None
    ctx = TT.TreatmentContext(
        sensor=sensor, reference=ref, references_by_sample=ref_list,
        region_mask=region_mask, region_name=region_name,
        coordinate_params=coordinate_params,
        frame_total_L=L_use, raw_field_F=raw_F, raw_field_V=raw_V,
        weight_by_sample=weight_by_sample, weight_unit=weight_unit,
        event_intervals=ev, reference_features=reference_features,
        shared_split_id=shared_split_id, reference_protocol=reference_protocol,
        hz=hz, extra={"T_frames": int(X.shape[1]) if X.ndim >= 2 else None})
    return ctx


# ---------------------------------------------------------------------------
# Treated component cache generation / adapter
# ---------------------------------------------------------------------------
def _save_treatment_refs(treatment_refs, removed, out_dir, cid, tid):
    """Save serializable arrays from refs/removed for cache recovery."""
    ref_dir = os.path.join(out_dir, "treatment_references")
    os.makedirs(ref_dir, exist_ok=True)
    saved_refs = {}
    for k, v in (treatment_refs or {}).items():
        if isinstance(v, dict):
            _save_json(os.path.join(ref_dir, f"{k}.json"), v)
            saved_refs[k + "__json"] = f"{k}.json"
            continue
        arr = np.asarray(v)
        if arr.dtype == object:
            saved_refs[k] = str(arr)
            continue
        saved_refs[k] = "treatment_references.npz"
    npz_path = os.path.join(out_dir, "treatment_references.npz")
    payload = {}
    for k, v in (treatment_refs or {}).items():
        if isinstance(v, dict):
            continue
        try:
            payload[f"refs__{k}"] = np.asarray(v)
        except Exception:
            pass
    for k, v in (removed or {}).items():
        try:
            payload[f"removed__{k}"] = np.asarray(v)
        except Exception:
            pass
    np.savez_compressed(npz_path, **payload)
    # also save removed arrays as individual .npy for schema clarity
    rem_dir = os.path.join(out_dir, "removed_quantities")
    os.makedirs(rem_dir, exist_ok=True)
    rem_index = {}
    for k, v in (removed or {}).items():
        safe = str(k).replace("/", "_")
        p = os.path.join(rem_dir, f"{safe}.npy")
        np.save(p, np.asarray(v))
        rem_index[k] = os.path.relpath(p, out_dir)
    return {
        "npz_file": os.path.relpath(npz_path, out_dir),
        "removed_dir": os.path.relpath(rem_dir, out_dir),
        "removed_files": rem_index,
        "saved_keys": sorted(saved_refs.keys()),
    }


def load_treated_result_from_cache(treated_cache, component_id=None):
    """Reconstruct refs/removed/status/meta saved for a treated cache."""
    m = treated_cache.manifest
    tinfo = m.get("treatment")
    if tinfo is None:
        return None
    cid = component_id or tinfo.get("component_id")
    npz_path = os.path.join(treated_cache.cache_dir, "treatment_references.npz")
    refs, removed = {}, {}
    if os.path.exists(npz_path):
        z = np.load(npz_path, allow_pickle=True)
        for k in z.files:
            if k.startswith("refs__"):
                refs[k[len("refs__"):]] = z[k]
            elif k.startswith("removed__"):
                removed[k[len("removed__"):]] = z[k]
    meta = tinfo.get("metadata", {})
    return {
        "treatment_id": tinfo.get("treatment_id"),
        "component_id": cid,
        "status": tinfo.get("status"),
        "meta": meta,
        "refs": refs,
        "removed": removed,
        "removed_files": m.get("schema", {}).get("removed_quantity_files", {}),
        "sku": tinfo.get("shared_split_id"),
    }


def generate_treated_component_cache(
        source_cache, component_id, treatment_id, out_dir,
        reference=None, references_by_sample=None, reference_by_subject=None,
        region_mask=None, region_name=None, coordinate_params=None,
        treatment_params=None, raw_field_F=None, raw_field_V=None,
        frame_total_L=None, weight_by_sample=None, weight_unit=None,
        event_intervals=None, reference_features=None,
        shared_split_id=None, reference_protocol=None,
        sample_indices=None, allow_skip_write=True):
    """Apply one treatment to one component and write a treated cache dir.

    Returns a dict with ``result`` (apply_treatment output), ``cache_dir``,
    ``written`` flag and tracking metadata.  When the status is
    ``not_applicable``/``missing_reference`` the treated cache is skipped
    locally (recorded), never filled with fabricated zeros.
    """
    tid = TT.normalize_treatment_id(treatment_id)
    X, V = source_cache.get_component(component_id, sample_indices,
                                      with_valid=True)
    spec = dict(source_cache.spec(component_id))
    spec.setdefault("unit", spec.get("unit_field"))
    ctx = build_treatment_context_for_cache(
        source_cache, component_id, X, reference=reference,
        references_by_sample=references_by_sample,
        reference_by_subject=reference_by_subject,
        region_mask=region_mask, region_name=region_name,
        coordinate_params=coordinate_params,
        treatment_params=treatment_params, raw_field_F=raw_field_F,
        raw_field_V=raw_field_V, frame_total_L=frame_total_L,
        weight_by_sample=weight_by_sample, weight_unit=weight_unit,
        event_intervals=event_intervals,
        reference_features=reference_features,
        shared_split_id=shared_split_id,
        reference_protocol=reference_protocol,
        sample_indices=sample_indices, treatment_id=tid)
    res = TT.apply_treatment(tid, component_id, X, V, spec, ctx,
                             params=treatment_params,
                             shared_split_id=shared_split_id)
    written = False
    cache_dir = out_dir
    if not res["applied"]:
        return {
            "result": res, "cache_dir": None, "written": False,
            "status": res["status"],
            "skipped_reason": res["reason"],
            "treatment_id": tid, "component_id": component_id,
        }
    os.makedirs(out_dir, exist_ok=True)
    # copy source meta/sensor/refs so ComponentCache can read treated dir
    for fn in ("meta.npz", "sensor.npz", "refs.npz"):
        sp = os.path.join(source_cache.cache_dir, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(out_dir, fn))
    comp_root = os.path.join(out_dir, "components")
    safe = component_id.replace("/", "_")
    cdir = os.path.join(comp_root, safe)
    os.makedirs(cdir, exist_ok=True)
    np.save(os.path.join(cdir, "X.npy"), res["X_tilde"])
    np.save(os.path.join(cdir, "V.npy"), res["V_tilde"].astype(np.uint8))
    # copy sensor/meta if source files missing? ComponentCache requires them
    if not os.path.exists(os.path.join(out_dir, "meta.npz")):
        np.savez(os.path.join(out_dir, "meta.npz"), **{
            k: np.asarray(v) for k, v in source_cache.meta.items()})
    if not os.path.exists(os.path.join(out_dir, "sensor.npz")):
        TC.save_sensor_meta_npz(os.path.join(out_dir, "sensor.npz"),
                                source_cache.sensor)
    if not os.path.exists(os.path.join(out_dir, "refs.npz")):
        np.savez(os.path.join(out_dir, "refs.npz"), **{
            k: np.asarray(v) for k, v in source_cache.refs.items()
            if not isinstance(v, str)})
    saved = _save_treatment_refs(res["refs"], res["removed"], out_dir,
                                 component_id, tid)
    tspec = dict(spec)
    tspec.update({
        "component_id": component_id,
        "shape": list(res["X_tilde"].shape[1:]),
        "dtype": str(res["X_tilde"].dtype),
        "n_samples": int(res["X_tilde"].shape[0]),
        "path": os.path.join("components", safe),
        "X_file": "X.npy", "V_file": "V.npy",
        "n_valid": int(res["V_tilde"].sum()),
        "n_elements": int(res["V_tilde"].size),
        "is_treatment_result": True,
        "treatment_id": tid,
        "treatment_status": res["status"],
        "source_component_id": component_id,
        "source_component_spec": {
            k: spec.get(k) for k in (
                "component_id", "physical_group", "output_config", "kind",
                "unit", "operator_chain", "params")},
        "unit": (res["meta"].get("extra", {}) or {}).get("output_unit",
                                                         spec.get("unit")),
        "source_unit": spec.get("unit"),
        "recovery_relation": res["restore"],
        "treatment_formula": res["formula"],
        "treatment_reason": res["reason"],
        "shared_split_id": shared_split_id,
        "amplitude_degree": res["meta"].get("amplitude_degree"),
        "reference_mapping_note": "reference objects are stored separately; "
                                  "copies mapped to windows are not "
                                  "independent static observations",
    })
    manifest = {
        "cache_version": 2,
        "schema": {
            "version": 2,
            "meta_file": "meta.npz",
            "sensor_file": "sensor.npz",
            "refs_file": "refs.npz",
            "component_files": "components/<id>/{X.npy,V.npy}",
            "validity": "V_k same shape as X_k; values stored 0 where invalid",
            "stage2_treatment_objects": {
                "treatment": "treatment metadata / status / formula / "
                             "reference / restore / shared_split_id",
                "treated_component": "component spec extended with "
                                     "is_treatment_result, treatment_id, "
                                     "source_component_spec, recovery_relation, "
                                     "unit, amplitude_degree",
                "removed_quantities": "removed_quantities/<key>.npy plus "
                                      "treatment_references.npz "
                                      "(removed__* keys)",
                "treatment_refs": "treatment_references.npz (refs__* keys)",
                "reference_mapping": "static_references block: source, "
                                     "recording id, time/frame indices, "
                                     "validity, unit, mapping; independent "
                                     "static objects are not duplicated as "
                                     "independent observations",
                "reference_objects": ["B[2,H,W]", "s", "F_over_s", "q_B",
                                      "c_B", "K_B", "b_k", "R_k=X_k-b_k",
                                      "F_H", "F_not_H", "L_H", "L_not_H"],
                "unit_recovery": "unit fields distinguish source and "
                                 "treatment output; recovery stored under "
                                 "component spec recovery_relation",
            },
            "removed_quantity_files": saved["removed_files"],
        },
        "dataset": source_cache.dataset,
        "base_dataset": source_cache.manifest.get("base_dataset"),
        "task_type": "tactile_components_treated",
        "source_cache": source_cache.manifest.get("source_cache"),
        "source_component_cache": os.path.abspath(source_cache.cache_dir),
        "n_windows": int(res["X_tilde"].shape[0]),
        "config": source_cache.manifest.get("config", {}),
        "sensor_layout": source_cache.manifest.get("sensor_layout", {}),
        "treatment": {
            "treatment_id": tid,
            "component_id": component_id,
            "status": res["status"],
            "source_component_cache": os.path.abspath(source_cache.cache_dir),
            "reference": {
                "source": res["meta"].get("reference_source"),
                "units": res["meta"].get("reference_units"),
                "available_conditions": res["meta"].get(
                    "reference_available_conditions"),
                "metadata": res["meta"].get("reference"),
                "independent_static_units_note": "reference fragment saved "
                                                 "once per condition; window "
                                                 "mappings do not create "
                                                 "independent static samples",
            },
            "reference_protocol": reference_protocol,
            "region_name": region_name,
            "region_mask_source": "explicit/config fixed layout mask; kept "
                                  "separate from missing/contact validity",
            "configuration": TT._safe_meta_scalar(treatment_params or {}),
            "shared_split_id": shared_split_id,
            "metadata": res["meta"],
            "restore": res["restore"],
            "removed_quantities": res["meta"].get("removed_quantities"),
            "removed_quantity_keys": res["meta"].get(
                "removed_quantity_keys"),
            "removed_quantity_files": saved["removed_files"],
            "treatment_references_file": saved["npz_file"],
            "reference_features_saved": reference_features is not None,
            "encoder_retrained": False,
        },
        "static_references": {
            "status": "explicit_reference_input" if (
                reference is not None or references_by_sample is not None or
                reference_by_subject is not None) else "not_supplied",
            "reference_source": res["meta"].get("reference_source"),
            "reference_units": res["meta"].get("reference_units"),
            "validity": res["meta"].get("reference_available_conditions"),
            "mapping_note": "one reference fragment maps to many dynamic "
                            "windows; duplicate copies are not independent "
                            "static observations",
            "objects": ["B", "s", "F_over_s", "q_B", "c_B", "K_B", "b_k",
                        "R_k=X_k-b_k", "F_H", "F_not_H", "L_H", "L_not_H"],
        },
        "components": {component_id: tspec},
        "selected_components": [component_id],
        "physical_groups": dict(
            source_cache.manifest.get("physical_groups", {})),
        "units_note": source_cache.manifest.get("units_note", ""),
    }
    # include original component metadata not selected in treated cache
    orig_comps = dict(source_cache.manifest.get("components", {}))
    # keep only selected to keep cache honest; ComponentCache.component_ids
    # returns manifest components keys
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    if reference_features is not None:
        np.save(os.path.join(out_dir, "reference_features.npy"),
                np.asarray(reference_features, dtype=np.float32))
    written = True
    return {
        "result": res, "cache_dir": out_dir, "written": True,
        "status": res["status"], "treatment_id": tid,
        "component_id": component_id, "manifest": manifest,
    }


# ---------------------------------------------------------------------------
# Determinism / strict-identity encoder reuse helpers
# ---------------------------------------------------------------------------
def configure_deterministic_training(seed=0, device="cpu"):
    """Configure explicit seeds and deterministic CUDA/algorithm flags.

    Both before and after encoder training calls re-apply the same seed and
    deterministic settings.  The returned record is saved in encoder
    index/config/checkpoints and the Stage-2 comparison manifest/config so
    the determinism context is traceable from results.
    """
    import random
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed = int(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dev = torch.device(device)
    cuda_active = False
    try:
        cuda_active = bool(dev.type == "cuda" and torch.cuda.is_available())
    except Exception:
        cuda_active = False
    if cuda_active:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    det_enabled = False
    det_warn_only = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        det_enabled = True
    except Exception:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            det_enabled = True
            det_warn_only = True
        except Exception:
            det_enabled = False
            det_warn_only = False
    return {
        "seed": seed,
        "device": str(device),
        "cuda_active": bool(cuda_active),
        "torch_manual_seed": True,
        "numpy_seed": True,
        "python_random_seed": True,
        "cuda_manual_seed_all": bool(cuda_active),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "torch_use_deterministic_algorithms": bool(det_enabled),
        "deterministic_algorithms_warn_only": bool(det_warn_only),
        "cublas_workspace_config": os.environ.get(
            "CUBLAS_WORKSPACE_CONFIG"),
        "data_order": "fixed numpy RandomState(seed+epoch).permutation("
                      "train_idx); same train/val indices before/after",
        "probe_seed_manual_seed": True,
    }


def _cache_inputs_equal_for_indices(original_cache, treated_cache,
                                    component_id, indices, chunk_size=256):
    """Exact raw-X and validity-V comparison on sample indices in chunks."""
    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    n_checked = 0
    n_elements = 0
    for start in range(0, len(idx), int(chunk_size)):
        chunk = idx[start:start + int(chunk_size)]
        Xo, Vo = original_cache.get_component(
            component_id, chunk, with_valid=True)
        Xt, Vt = treated_cache.get_component(
            component_id, chunk, with_valid=True)
        Xo = np.asarray(Xo)
        Xt = np.asarray(Xt)
        Vo = np.asarray(Vo)
        Vt = np.asarray(Vt)
        if Xo.shape != Xt.shape or Vo.shape != Vt.shape:
            return {
                "equal": False, "reason": "shape_mismatch",
                "n_checked": int(n_checked), "n_elements": int(n_elements),
                "first_checked_index": int(chunk[0]) if len(chunk) else None,
                "original_X_shape": list(Xo.shape),
                "treated_X_shape": list(Xt.shape),
            }
        try:
            x_equal = np.array_equal(Xo, Xt, equal_nan=True)
        except TypeError:
            x_equal = np.array_equal(Xo, Xt)
        v_equal = np.array_equal(Vo, Vt)
        if not x_equal or not v_equal:
            return {
                "equal": False,
                "reason": ("X_mismatch" if not x_equal else "V_mismatch"),
                "n_checked": int(n_checked), "n_elements": int(n_elements),
                "first_checked_index": int(chunk[0]) if len(chunk) else None,
                "X_equal_in_chunk": bool(x_equal),
                "V_equal_in_chunk": bool(v_equal),
            }
        n_checked += int(len(chunk))
        n_elements += int(Xo.size)
    return {
        "equal": True, "reason": None, "n_checked": int(n_checked),
        "n_elements": int(n_elements),
        "raw_X_and_V_exact_equal": True,
    }


def _load_torch_checkpoint_cpu(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def reuse_encoder_for_identity(before_info, before_dir, after_dir,
                               component_id):
    """Reuse one trained encoder checkpoint for strict identity/N0 after.

    Copies the complete before encoder directory to the after directory and
    updates JSON/checkpoint tracking to state explicitly that the after
    encoder was reused for the identity control (not an independent second
    training).  The copied weights are asserted bitwise equal.
    """
    before_dir = os.path.abspath(before_dir)
    after_dir = os.path.abspath(after_dir)
    os.makedirs(after_dir, exist_ok=True)
    shutil.copytree(before_dir, after_dir, dirs_exist_ok=True)
    reuse_meta = {
        "encoder_reused_for_identity": True,
        "reused_from_encoder_dir": before_dir,
        "independent_encoder_training": False,
        "encoder_training_kind": "reused_identical_encoder_for_identity",
        "identity_reuse_reason": (
            "strict N0 identity treatment with verified identical "
            "before/after raw X and validity V on all fold encoder/eval "
            "indices, identical split/indices/seed/config; one trained "
            "encoder checkpoint is reused instead of claiming two "
            "independent trainings are numerically identical"),
    }
    for fn in ("index.json", "config.json", "indices.json"):
        p = os.path.join(after_dir, fn)
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        d.update(reuse_meta)
        if fn == "index.json" and isinstance(d.get("components"), dict) and                 component_id in d["components"]:
            d["components"][component_id].update({
                "encoder_reused_for_identity": True,
                "reused_from_encoder_dir": before_dir,
                "independent_encoder_training": False,
            })
        if fn == "config.json":
            d["identity_inputs_equal"] = True
        _save_json(p, d)
    safe = component_id.replace("/", "_")
    before_ckpt_path = os.path.join(before_dir, f"encoder_{safe}.pt")
    after_ckpt_path = os.path.join(after_dir, f"encoder_{safe}.pt")
    for fn in (f"encoder_{safe}.pt", "encoders.pt"):
        p = os.path.join(after_dir, fn)
        if not os.path.exists(p):
            continue
        ck = _load_torch_checkpoint_cpu(p)
        ck.update({
            "encoder_reused_for_identity": True,
            "reused_from_encoder_dir": before_dir,
            "independent_encoder_training": False,
            "encoder_training_kind": "reused_identical_encoder_for_identity",
        })
        if isinstance(ck.get("tracking"), dict):
            ck["tracking"].update({
                "encoder_reused_for_identity": True,
                "reused_from_encoder_dir": before_dir,
                "independent_encoder_training": False,
                "encoder_training_kind":
                    "reused_identical_encoder_for_identity",
                "identity_inputs_equal": True,
            })
        if isinstance(ck.get("components"), dict) and                 component_id in ck["components"]:
            ck["components"][component_id].update({
                "encoder_reused_for_identity": True,
                "reused_from_encoder_dir": before_dir,
                "independent_encoder_training": False,
            })
        torch.save(ck, p)
    # assertion: after checkpoint weights are bitwise equal to before
    if os.path.exists(before_ckpt_path) and os.path.exists(after_ckpt_path):
        bck = _load_torch_checkpoint_cpu(before_ckpt_path)
        ack = _load_torch_checkpoint_cpu(after_ckpt_path)
        b_state = bck.get("encoder_state_dict", {})
        a_state = ack.get("encoder_state_dict", {})
        if set(b_state) != set(a_state):
            raise RuntimeError(
                "identity encoder reuse state_dict keys differ between "
                "before and after encoders")
        for k in b_state:
            if not torch.equal(b_state[k], a_state[k]):
                raise RuntimeError(
                    f"identity encoder reuse weight mismatch at {k}")
    after_info = copy.deepcopy(before_info)
    after_info["encoder_dir"] = after_dir
    after_info["indices_file"] = os.path.abspath(
        os.path.join(after_dir, "indices.json"))
    after_info.update({
        "encoder_reused_for_identity": True,
        "reused_from_encoder_dir": before_dir,
        "independent_encoder_training": False,
        "encoder_training_kind": "reused_identical_encoder_for_identity",
    })
    after_info["tracking"].update({
        "encoder_reused_for_identity": True,
        "reused_from_encoder_dir": before_dir,
        "independent_encoder_training": False,
        "encoder_training_kind": "reused_identical_encoder_for_identity",
        "identity_inputs_equal": True,
    })
    return after_info


# ---------------------------------------------------------------------------
# Per-fold encoder retraining (same template as pretraining, source only)
# ---------------------------------------------------------------------------
def train_component_encoder_fold(
        cache, component_id, split_spec, fold_id, out_dir,
        latent_dim=32, lowdim_encoder="mlp", epochs=1, max_steps=None,
        batch_size=32, lr=1e-3, seed=0, device="cpu", continuous_loss="huber",
        huber_delta=1.0, target_scale="none", max_train=None, max_val=None,
        allow_diagnostic=False, train_indices=None, val_indices=None,
        subset_metadata=None):
    """Retrain one component encoder/decoder for one outer fold.

    Training/validation indices come exclusively from non-test source
    environments (``splits.fold_reconstruction_indices``); test-environment
    subjects are excluded and leakage is asserted.  Optional explicit
    ``train_indices``/``val_indices`` (e.g. the shared before/after common
    evaluable subset) are still verified to be subsets of the source-domain
    fold train/val splits and disjoint from the test environment.  Saves the
    same checkpoint layout as ``pretrain_component_encoder.py`` plus explicit
    ``encoder_retrained`` tracking and recorded actual encoder indices.
    """
    fold = splits.get_fold(split_spec, int(fold_id))
    fold_train_raw, fold_val_raw, split_usage = \
        PT.resolve_train_val_indices(
            split_spec, fold=int(fold_id), all_data_diagnostic=False)
    splits.validate_no_group_leakage(split_spec, cache.meta)
    test_env = int(fold["test_env"])
    test_env_all = set(split_spec["envs"][test_env]["in_indices"]) | set(
        split_spec["envs"][test_env]["out_indices"])
    source_train_set = set(map(int, fold_train_raw))
    source_val_set = set(map(int, fold_val_raw))
    explicit_subset = (train_indices is not None or val_indices is not None)
    if explicit_subset:
        if train_indices is None or val_indices is None:
            raise ValueError(
                f"fold {fold_id}: train_indices and val_indices must be "
                "provided together")
        train_idx = np.asarray(train_indices, dtype=np.int64).reshape(-1)
        val_idx = np.asarray(val_indices, dtype=np.int64).reshape(-1)
        leak = (set(map(int, train_idx)) | set(map(int, val_idx))) & test_env_all
        if leak:
            raise ValueError(f"fold {fold_id}: test env indices leaked into "
                             f"encoder training ({len(leak)})")
        bad_tr = sorted(set(map(int, train_idx)) - source_train_set)
        if bad_tr:
            raise ValueError(
                f"fold {fold_id}: encoder train indices outside source-domain "
                f"fold train split: {bad_tr[:8]}")
        bad_va = sorted(set(map(int, val_idx)) - source_val_set)
        if bad_va:
            raise ValueError(
                f"fold {fold_id}: encoder val indices outside source-domain "
                f"fold val split: {bad_va[:8]}")
    else:
        train_idx = np.asarray(fold_train_raw, dtype=np.int64)
        val_idx = np.asarray(fold_val_raw, dtype=np.int64)
        leak = (set(map(int, train_idx)) | set(map(int, val_idx))) & test_env_all
        if leak:
            raise ValueError(f"fold {fold_id}: test env indices leaked into "
                             f"encoder training ({len(leak)})")
        if max_train is not None:
            train_idx = train_idx[:int(max_train)]
        if max_val is not None:
            val_idx = val_idx[:int(max_val)]
    subset_meta = dict(subset_metadata or {})
    subset_meta.setdefault("common_evaluable_subset", bool(explicit_subset))
    subset_meta.setdefault("rule", None)
    subset_meta.setdefault("source_domain_only", True)
    subset_meta.setdefault("test_env_excluded", True)
    n_train_total_for_coverage = int(subset_meta.get(
        "n_train_total", len(fold_train_raw)))
    n_val_total_for_coverage = int(subset_meta.get(
        "n_val_total", len(fold_val_raw)))
    encoder_subset_info = dict(subset_meta)
    encoder_subset_info.update({
        "source_fold_train_total": int(len(fold_train_raw)),
        "source_fold_val_total": int(len(fold_val_raw)),
        "n_train_total": n_train_total_for_coverage,
        "n_train_encoder": int(len(train_idx)),
        "n_val_total": n_val_total_for_coverage,
        "n_val_encoder": int(len(val_idx)),
        "coverage_train_encoder": _coverage_fraction(
            len(train_idx), n_train_total_for_coverage),
        "coverage_val_encoder": _coverage_fraction(
            len(val_idx), n_val_total_for_coverage),
        "train_indices_hash": _hash_indices(train_idx),
        "val_indices_hash": _hash_indices(val_idx),
        "indices_file": "indices.json",
    })
    os.makedirs(out_dir, exist_ok=True)
    spec = dict(cache.spec(component_id))
    spec["component_id"] = component_id
    spec["params"] = dict(spec.get("params", {}))
    if spec.get("output_config") == "low_dim":
        spec["params"]["encoder_type"] = lowdim_encoder
    kind = spec.get("kind", "continuous")
    hparams = {"tactile_component_latent_dim": latent_dim,
               "tactile_lowdim_encoder": lowdim_encoder}
    determinism = configure_deterministic_training(seed, device)
    dev = torch.device(device)
    enc = networks.build_component_encoder(spec, latent_dim=latent_dim,
                                           hparams=hparams).to(dev)
    dec = networks.ComponentDecoder(spec, latent_dim=latent_dim,
                                    hparams=hparams).to(dev)
    params = list(enc.parameters()) + list(dec.parameters())
    opt = torch.optim.Adam(params, lr=lr) if params else None

    def _batch(idx):
        X, V = cache.get_component(component_id, idx, with_valid=True)
        xt = torch.from_numpy(np.ascontiguousarray(X)).float().to(dev)
        vt = torch.from_numpy(np.ascontiguousarray(V)).to(dev)
        return xt, vt

    global_step = 0
    step_losses = []
    enc.train()
    dec.train()
    if len(train_idx) == 0:
        raise ValueError(f"fold {fold_id}: empty encoder training split")
    for epoch in range(int(epochs)):
        perm = np.random.RandomState(seed + epoch).permutation(train_idx)
        for s in range(0, len(perm), int(batch_size)):
            if max_steps is not None and global_step >= int(max_steps):
                break
            bidx = perm[s:s + int(batch_size)]
            xt, vt = _batch(bidx)
            if opt is not None:
                opt.zero_grad()
            pred = dec(enc(xt))
            loss, n_valid = PT.masked_reconstruction_loss(
                pred, xt, vt, kind, continuous_loss, huber_delta)
            if opt is not None and torch.is_tensor(loss) and \
                    loss.requires_grad:
                loss.backward()
                opt.step()
            global_step += 1
            step_losses.append(float(loss.detach().item()))
            if max_steps is not None and global_step >= int(max_steps):
                break
        if max_steps is not None and global_step >= int(max_steps):
            break

    @torch.no_grad()
    def _eval(indices):
        enc.eval()
        dec.eval()
        tot, n_tot = 0.0, 0
        for s in range(0, len(indices), int(batch_size)):
            bidx = indices[s:s + int(batch_size)]
            xt, vt = _batch(bidx)
            pred = dec(enc(xt))
            loss, n = PT.masked_reconstruction_loss(
                pred, xt, vt, kind, continuous_loss, huber_delta)
            if n > 0:
                tot += float(loss.item()) * n
                n_tot += n
        enc.train()
        dec.train()
        return (tot / n_tot if n_tot > 0 else float("nan")), n_tot

    val_loss, val_n = _eval(val_idx) if len(val_idx) else (float("nan"), 0)
    train_loss = float(np.mean(step_losses)) if step_losses else float("nan")
    safe = component_id.replace("/", "_")
    fname = f"encoder_{safe}.pt"
    test_env_name = split_spec["envs"][test_env]["env_name"]
    track = {
        "training_mode": "loso_fold",
        "formal_loso": True,
        "fold": int(fold_id),
        "test_env": test_env,
        "excluded_test_env_name": test_env_name,
        "test_env_name": test_env_name,
        "leaks_test_env": False,
        "split_hash": split_spec["hash"],
        "split_file": os.path.abspath(
            split_spec.get("_file", "")) if split_spec.get("_file") else None,
        "encoder_retrained": True,
        "determinism": determinism,
        "encoder_reused_for_identity": False,
        "independent_encoder_training": True,
        "encoder_training_kind": "independent_fold_training",
        "retrain_template": {
            "latent_dim": int(latent_dim),
            "lowdim_encoder": lowdim_encoder,
            "loss": continuous_loss,
            "epochs": int(epochs),
            "max_steps": max_steps,
            "lr": lr,
            "batch_size": int(batch_size),
            "seed": int(seed),
            "source_domain_only": True,
        },
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_train_encoder": int(len(train_idx)),
        "n_val_encoder": int(len(val_idx)),
        "n_train_total": int(encoder_subset_info["n_train_total"]),
        "n_val_total": int(encoder_subset_info["n_val_total"]),
        "coverage_train_encoder": encoder_subset_info[
            "coverage_train_encoder"],
        "coverage_val_encoder": encoder_subset_info["coverage_val_encoder"],
        "common_evaluable_subset": bool(
            encoder_subset_info.get("common_evaluable_subset", False)),
        "encoder_train_indices_hash": encoder_subset_info[
            "train_indices_hash"],
        "encoder_val_indices_hash": encoder_subset_info["val_indices_hash"],
        "train_indices_hash": encoder_subset_info["train_indices_hash"],
        "val_indices_hash": encoder_subset_info["val_indices_hash"],
        "indices_file": "indices.json",
        "encoder_subset": encoder_subset_info,
        "test_env_indices_excluded": sorted(test_env_all)[:8],
    }
    ckpt = {
        "component_id": component_id, "spec": spec,
        "latent_dim": int(latent_dim), "lowdim_encoder": lowdim_encoder,
        "input_shape": spec["shape"], "kind": kind,
        "encoder_state_dict": enc.state_dict(),
        "decoder_state_dict": dec.state_dict(),
        "split_hash": split_spec["hash"],
        "training_mode": "loso_fold", "formal_loso": True,
        "fold": int(fold_id), "test_env": test_env,
        "excluded_test_env_name": test_env_name,
        "leaks_test_env": False,
        "encoder_retrained": True,
        "determinism": determinism,
        "encoder_reused_for_identity": False,
        "independent_encoder_training": True,
        "encoder_training_kind": "independent_fold_training",
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "n_train_encoder": int(len(train_idx)),
        "n_val_encoder": int(len(val_idx)),
        "final_train_loss": train_loss, "final_val_loss": val_loss,
        "tracking": track,
    }
    torch.save(ckpt, os.path.join(out_dir, fname))
    combined = {"dataset": cache.dataset, "latent_dim": int(latent_dim),
                "components": {component_id: {
                    "encoder_state_dict": enc.state_dict(),
                    "decoder_state_dict": dec.state_dict(),
                    "latent_dim": int(latent_dim),
                    "lowdim_encoder": lowdim_encoder,
                    "spec": spec,
                }}}
    torch.save(combined, os.path.join(out_dir, "encoders.pt"))
    index = {
        "dataset": cache.dataset,
        "split_hash": split_spec["hash"],
        **{k: track[k] for k in (
            "training_mode", "formal_loso", "fold", "test_env",
            "excluded_test_env_name", "test_env_name", "leaks_test_env",
            "encoder_retrained")},
        "latent_dim": int(latent_dim), "lowdim_encoder": lowdim_encoder,
        "determinism": determinism,
        "encoder_reused_for_identity": False,
        "independent_encoder_training": True,
        "encoder_training_kind": "independent_fold_training",
        "env_names": list(split_spec.get("env_names", [])),
        "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
        "n_train_encoder": int(len(train_idx)),
        "n_val_encoder": int(len(val_idx)),
        "coverage_train_encoder": encoder_subset_info[
            "coverage_train_encoder"],
        "coverage_val_encoder": encoder_subset_info["coverage_val_encoder"],
        "common_evaluable_subset": bool(
            encoder_subset_info.get("common_evaluable_subset", False)),
        "encoder_train_indices_hash": encoder_subset_info[
            "train_indices_hash"],
        "encoder_val_indices_hash": encoder_subset_info["val_indices_hash"],
        "train_indices_hash": encoder_subset_info["train_indices_hash"],
        "val_indices_hash": encoder_subset_info["val_indices_hash"],
        "indices_file": "indices.json",
        "encoder_subset": encoder_subset_info,
        "components": {component_id: {
            "file": fname, "component_id": component_id,
            "latent_dim": int(latent_dim), "lowdim_encoder": lowdim_encoder,
            "spec": spec, "kind": kind,
            "n_train": int(len(train_idx)), "n_val": int(len(val_idx)),
            "n_train_encoder": int(len(train_idx)),
            "n_val_encoder": int(len(val_idx)),
            "final_train_loss": train_loss, "final_val_loss": val_loss,
            "encoder_retrained": True,
        }},
    }
    # include split_file path in ckpt track if known externally later
    _save_json(os.path.join(out_dir, "index.json"), index)
    indices_payload = {
        "dataset": cache.dataset,
        "component_id": component_id,
        "split_hash": split_spec["hash"],
        "fold": int(fold_id),
        "test_env": test_env,
        "test_env_name": test_env_name,
        "train_indices": [int(x) for x in train_idx],
        "val_indices": [int(x) for x in val_idx],
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_train_encoder": int(len(train_idx)),
        "n_val_encoder": int(len(val_idx)),
        "train_indices_hash": encoder_subset_info["train_indices_hash"],
        "val_indices_hash": encoder_subset_info["val_indices_hash"],
        "encoder_subset": encoder_subset_info,
        "encoder_retrained": True,
        "determinism": determinism,
        "encoder_reused_for_identity": False,
        "independent_encoder_training": True,
        "encoder_training_kind": "independent_fold_training",
        "formal_loso": True,
        "leaks_test_env": False,
    }
    _save_json(os.path.join(out_dir, "indices.json"), indices_payload)
    cfg = {
        "dataset": cache.dataset,
        "components_dir": os.path.abspath(cache.cache_dir),
        "component_id": component_id,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        **track,
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "val_n_valid": int(val_n),
        "global_step": int(global_step),
        "component_spec": {
            k: spec.get(k) for k in (
                "component_id", "output_config", "kind", "shape", "unit",
                "physical_group", "operator_chain", "params")},
        "encoder_frozen_at_save": True,
    }
    _save_json(os.path.join(out_dir, "config.json"), cfg)
    return {
        "encoder_dir": os.path.abspath(out_dir),
        "train_loss": train_loss, "val_loss": val_loss,
        "val_n_valid": int(val_n), "global_step": int(global_step),
        "tracking": track, "index": index,
        "encoder_subset": encoder_subset_info,
        "indices_file": os.path.abspath(os.path.join(out_dir, "indices.json")),
        "train_idx": list(map(int, train_idx)),
        "val_idx": list(map(int, val_idx)),
        "determinism": determinism,
        "encoder_reused_for_identity": False,
        "independent_encoder_training": True,
        "encoder_training_kind": "independent_fold_training",
    }


def _hash_indices(idx):
    import hashlib
    return hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()


# ---------------------------------------------------------------------------
# Probe / comparison helpers
# ---------------------------------------------------------------------------
def _build_targets_for_cache(cache, physical_targets=None):
    meta = cache.meta
    y = np.asarray(meta["y"], dtype=np.int64)
    domains = np.asarray(meta["domain"])
    subjects = sorted(set(domains.tolist()))
    subj_to_id = {s: i for i, s in enumerate(subjects)}
    s_ids = np.array([subj_to_id[s] for s in domains.tolist()],
                     dtype=np.int64)
    nc = int(cache.manifest.get("source_cache", {}).get("num_classes", 0))
    if nc <= 0:
        nc = int(y.max()) + 1
    targets = {
        "action": {"name": "action", "kind": "classification", "values": y,
                   "n_classes": nc, "metric": "acc"},
        "subject": {"name": "subject", "kind": "classification",
                    "values": s_ids, "n_classes": len(subjects),
                    "metric": "acc"},
    }
    for key in (physical_targets or []):
        if key not in cache.refs:
            continue
        arr = np.asarray(cache.refs[key], dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim > 2:
            arr = arr.reshape(arr.shape[0], -1)
        targets[f"physical:{key}"] = {
            "name": f"physical:{key}", "kind": "regression",
            "values": arr, "metric": "mae"}
    return targets, subjects


def _fit_eval_target(Xtr, Xte, ytr, yte, target, family, steps, lr, seed,
                     device, hidden=64):
    if target["kind"] == "classification":
        probe = CA.fit_classifier_probe(
            Xtr, ytr, target["n_classes"], family=family, steps=steps, lr=lr,
            seed=seed, device=device, hidden=hidden)
        res = CA.eval_classifier_probe(probe, Xte, yte, target["n_classes"])
        base = CA.empty_classifier_baseline(ytr, yte, target["n_classes"])
    else:
        probe = CA.fit_regression_probe(
            Xtr, ytr, family=family, steps=steps, lr=lr, seed=seed,
            device=device, hidden=hidden)
        res = CA.eval_regression_probe(probe, Xte, yte)
        base = CA.empty_regression_baseline(ytr, yte)
    return probe, res, base


def _check_fold_indices_no_leak(split_spec, fold, train_idx, val_idx,
                                test_idx):
    """Assert test environment subjects/indices never enter source train/val."""
    test_env = int(fold["test_env"])
    env = split_spec["envs"][test_env]
    test_all = set(env["in_indices"]) | set(env["out_indices"])
    train_set = set(map(int, train_idx))
    val_set = set(map(int, val_idx))
    if (train_set | val_set) & test_all:
        raise ValueError(
            f"fold {fold['fold']}: test environment indices leak into "
            "source train/val readout/encoder fitting")
    # also check session-level separation when meta available
    return True


COVERAGE_FIELDS = [
    "n_total", "n_evaluable", "n_train_total", "n_train_evaluable",
    "n_eval_total", "n_eval_evaluable", "coverage", "coverage_train",
    "coverage_eval",
]
ENCODER_SUBSET_FIELDS = [
    "n_train_encoder", "n_val_encoder",
    "encoder_train_indices_hash", "encoder_val_indices_hash",
    "coverage_train_encoder", "coverage_val_encoder",
]
RESULT_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "n_train", "n_eval", "R_empty_loss",
    "R_before_loss", "R_after_loss", "U_Q_before", "U_Q_after", "delta_U_Q",
    "metric_name", "metric_before", "metric_after", "baseline_metric_before",
    "baseline_metric_after", "cross_subject", "B_cross", "split_hash",
    "encoder_retrained_before", "encoder_retrained_after",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
RESTORATION_FIELDS = [
    "dataset", "fold", "component", "treatment", "status", "restore_formula",
    "restore_exact", "restore_approximate", "max_abs_error", "n_valid",
    "removed_quantity_keys", "reference_source", "reference_units",
    "independent_static_objects_not_duplicated", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS + ["n_valid_elements"]
PHYSICAL_READOUT_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "n_train", "n_eval", "feature_dim",
    "R_empty_loss", "R_before_loss", "R_after_loss", "U_Q_before",
    "U_Q_after", "delta_U_Q", "metric_before", "metric_after", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
RECOVERY_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "source_role", "n_train", "n_eval",
    "n_valid_eval", "loss", "mae", "r2", "baseline_no_input_loss",
    "gain_over_none", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
COMBO_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind",
    "probe_family", "target_component", "partner_component", "treatment",
    "before_R_base", "before_R_pair", "after_R_base", "after_R_pair",
    "before_delta_j_given_i", "after_delta_j_given_i",
    "delta_change_combo_given_i", "before_delta_i_given_j",
    "after_delta_i_given_j", "delta_change_combo_given_j", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS
REFERENCE_CONTROL_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind", "component",
    "treatment", "probe_family", "control", "reference_feature_dim",
    "n_train", "n_eval", "loss", "U_Q", "metric", "split_hash",
] + COVERAGE_FIELDS + ENCODER_SUBSET_FIELDS


# ---------------------------------------------------------------------------
# Main before/after comparison skeleton
# ---------------------------------------------------------------------------
def _write_skipped_outputs(out_dir, dataset, component_id, treatment_id,
                           status, reason, split_spec, source_cache_dir,
                           treated_cache_dir, tracking_extra=None):
    os.makedirs(out_dir, exist_ok=True)
    _write_csv(os.path.join(out_dir, "results.csv"), [],
               fieldnames=RESULT_FIELDS)
    _write_csv(os.path.join(out_dir, "restoration.csv"), [],
               fieldnames=RESTORATION_FIELDS)
    _write_csv(os.path.join(out_dir, "physical_readout.csv"), [],
               fieldnames=PHYSICAL_READOUT_FIELDS)
    _write_csv(os.path.join(out_dir, "recovery_before_after.csv"), [],
               fieldnames=RECOVERY_FIELDS)
    _write_csv(os.path.join(out_dir, "combination_changes.csv"), [],
               fieldnames=COMBO_FIELDS)
    _write_csv(os.path.join(out_dir, "reference_control.csv"), [],
               fieldnames=REFERENCE_CONTROL_FIELDS)
    manifest = {
        "dataset": dataset,
        "component_id": component_id,
        "treatment_id": treatment_id,
        "status": status,
        "skipped": True,
        "skip_reason": reason,
        "source_component_cache": source_cache_dir,
        "treated_component_cache": treated_cache_dir,
        "split_file": None,
        "split_hash": None if split_spec is None else split_spec.get("hash"),
        "split_protocol": None if split_spec is None else
        split_spec.get("protocol"),
        "folds": [],
        "encoder_retrained": False,
        "encoders_retrained": {"before": False, "after": False},
        "formal_loso": True,
        "leaks_test_env": False,
        "reference": None,
        "source": {"source_component_cache": source_cache_dir,
                   "raw_source_cache": None},
        "files": {},
        "notes": ["component x treatment combination skipped locally; no "
                  "treated data fabricated and no zero reference substituted"],
    }
    if tracking_extra:
        manifest.update(tracking_extra)
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    _save_json(os.path.join(out_dir, "config.json"), {
        "component_id": component_id, "treatment_id": treatment_id,
        "status": status, "reason": reason,
        "source_component_cache": source_cache_dir,
        "treated_component_cache": treated_cache_dir,
        "split_hash": None if split_spec is None else split_spec.get("hash"),
    })
    return manifest


_NON_SAMPLE_REF_KEYS = {
    "origin", "scale", "scale_inverse", "coord_params", "region_mask",
    "selection_mask", "region_name", "phase_tau_grid", "phase_steps",
    "group_shape", "original_shape", "ds_tail_shape", "sample_tail_shape",
    "reduce_axes", "foot_axis", "eps", "axis_mode",
    "coordinate_role", "definition", "baseline_mode", "s_l",
    "L_broadcast_mode", "broadcast_mode", "reference_source",
    "selected_region_channels",
    "region_vector_policy", "reference_scope", "support_domain_note",
    "removed_quantity_key", "axes", "reference_units",
}


def _slice_refs_to_indices(refs, full_n, idx):
    """Slice per-sample reference arrays to arbitrary sample indices.

    ``idx`` may be a subset, a permutation, or contain duplicate sample
    indices (including a permutation of the same length as ``full_n``).
    Both ``u`` and ``u_valid`` for ``N_static_total`` (shape ``[N, 2]``) are
    per-sample arrays and must be sliced identically; only explicit
    broadcast/metadata keys in ``_NON_SAMPLE_REF_KEYS`` are kept unchanged.
    """
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    full_n = int(full_n)
    is_identity = (len(idx) == full_n and
                   np.array_equal(idx, np.arange(full_n, dtype=np.int64)))
    out = {}
    for k, v in (refs or {}).items():
        if isinstance(v, dict):
            out[k] = v
            continue
        arr = np.asarray(v)
        is_per_sample = (k not in _NON_SAMPLE_REF_KEYS and arr.ndim >= 1 and
                         int(arr.shape[0]) == full_n)
        if is_per_sample and not is_identity:
            try:
                out[k] = arr[idx]
                continue
            except Exception:
                pass
        out[k] = arr
    if "group_shape" in out:
        try:
            gs = list(np.asarray(out["group_shape"]).ravel().astype(int))
            if len(gs) >= 2:
                gs[0] = int(len(idx))
                out["group_shape"] = gs
        except Exception:
            pass
    if "original_shape" in out:
        try:
            os_ = list(np.asarray(out["original_shape"]).ravel().astype(int))
            if len(os_) >= 1:
                os_[0] = int(len(idx))
                out["original_shape"] = os_
        except Exception:
            pass
    return out


def compare_components_before_after(
        original_cache, treated_cache, component_id, treatment_id,
        split_spec, out_dir, split_file=None, fold_ids=None,
        probe_families=None, probe_steps=100, probe_lr=1e-2, hidden=64,
        seed=0, device="cpu", latent_dim=32, lowdim_encoder="mlp",
        epochs=1, max_steps=None, batch_size=32, lr=1e-3,
        continuous_loss="huber", huber_delta=1.0,
        max_train=None, max_val=None, max_test=None,
        combo_partner_ids=None, physical_analysis=True,
        max_physical_features=4096, run_encoded_recovery=True,
        recovery_steps=None, recovery_lr=None,
        reference_features=None, physical_targets=None,
        status_override=None, status_reason_override=None,
        config_extra=None):
    """Run one fixed component/treatment before-after comparison skeleton.

    Both branches retrain the same encoder template per outer fold using
    source-domain train/val only.  Outputs tracking manifest/config and
    CSV results for U_Q, delta U_Q(i,a), cross-subject B_cross, physical
    restoration, direct physical-space readout, encoded recovery,
    combination-increment changes and explicit reference-feature controls.
    """
    if isinstance(original_cache, str):
        original_cache = TC.ComponentCache(original_cache)
    if isinstance(treated_cache, str):
        treated_cache = TC.ComponentCache(treated_cache)
    if isinstance(split_spec, str):
        split_file = split_spec
        split_spec = splits.load_split_spec(split_spec)
    dataset = original_cache.dataset
    os.makedirs(out_dir, exist_ok=True)
    probe_families = list(probe_families or ["linear"])
    recovery_steps = probe_steps if recovery_steps is None else recovery_steps
    recovery_lr = probe_lr if recovery_lr is None else recovery_lr
    status = status_override
    reason = status_reason_override
    if status is None and treated_cache is not None:
        tinfo = treated_cache.manifest.get("treatment") or {}
        status = tinfo.get("status")
        reason = tinfo.get("metadata", {}).get("applicability_reason")
    if treated_cache is None or status not in (
            "applied", "identity", "degenerate"):
        return _write_skipped_outputs(
            out_dir, dataset, component_id, treatment_id,
            status or "missing_reference",
            reason or "treated component cache/output unavailable or "
                      "treatment not applicable/missing reference",
            split_spec,
            os.path.abspath(original_cache.cache_dir),
            None if treated_cache is None else os.path.abspath(
                treated_cache.cache_dir))

    splits.validate_no_group_leakage(split_spec, original_cache.meta)
    folds_all = split_spec.get("folds", [])
    if fold_ids is None or (isinstance(fold_ids, (list, tuple)) and len(
            fold_ids) == 0):
        fold_ids = [0]
    if fold_ids == ["all"]:
        fold_ids = [f["fold"] for f in folds_all]
    fold_ids = [int(x) for x in fold_ids]
    targets, subjects = _build_targets_for_cache(original_cache,
                                                 physical_targets)
    meta = original_cache.meta
    y_all = np.asarray(meta["y"], dtype=np.int64)
    treated_result = load_treated_result_from_cache(treated_cache, component_id)
    tinfo = treated_cache.manifest.get("treatment") or {}
    if reference_features is None and os.path.exists(
            os.path.join(treated_cache.cache_dir, "reference_features.npy")):
        reference_features = np.load(
            os.path.join(treated_cache.cache_dir, "reference_features.npy"))
    if reference_features is not None:
        reference_features = np.asarray(reference_features, dtype=np.float32)
        if reference_features.ndim == 1:
            reference_features = reference_features[:, None]
        if reference_features.shape[0] != len(y_all):
            raise ValueError(
                f"reference_features length {reference_features.shape[0]} != "
                f"n_samples {len(y_all)}")

    result_rows, restore_rows, phys_rows = [], [], []
    recovery_rows, combo_rows, refctrl_rows = [], [], []
    fold_tracking = {}
    physical_skip_reason = None
    orig_spec = original_cache.spec(component_id)
    kind = orig_spec.get("kind", "continuous")
    treated_status = tinfo.get("status", status)
    before_valid_all = component_sample_validity_mask(
        original_cache, component_id)
    after_valid_all = component_sample_validity_mask(
        treated_cache, component_id)
    evaluability_all = TT.treatment_component_evaluability(
        np.asarray(before_valid_all).reshape(-1, 1),
        np.asarray(after_valid_all).reshape(-1, 1),
        treatment_status=treated_status)
    common_all = evaluability_all["common_evaluable"]
    strict_identity_candidate = (
        TT.normalize_treatment_id(treatment_id) == "N0" and
        str(treated_status) == "identity")
    determinism_top = configure_deterministic_training(seed, device)

    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        train_idx = _cap_indices(fold["train"], max_train)
        val_idx = _cap_indices(fold["val"], max_val)
        test_idx = _cap_indices(fold["test"], max_test)
        # leak check uses full fold membership, not only capped indices
        _check_fold_indices_no_leak(split_spec, fold, fold["train"],
                                    fold["val"], fold["test"])
        if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
            fold_tracking[str(fold_id)] = {
                "skipped": True,
                "status": "insufficient_data",
                "reason": "empty train/val/cross_test split",
                "n_train": len(train_idx), "n_val": len(val_idx),
                "n_test": len(test_idx),
                "encoder_retrained_before": False,
                "encoder_retrained_after": False,
                "n_train_encoder": 0, "n_val_encoder": 0}
            continue
        train_eval_idx = train_idx[common_all[train_idx]]
        val_eval_idx = val_idx[common_all[val_idx]] if len(val_idx) else val_idx
        test_eval_idx = test_idx[common_all[test_idx]]
        enc_subset = _encoder_subset_metadata(
            evaluability_all, fold, train_idx, val_idx,
            train_eval_idx, val_eval_idx)
        enc_fields = _encoder_subset_fields(enc_subset)
        fold_cov = _coverage_fields(
            common_all, train_idx, train_eval_idx, test_idx, test_eval_idx)
        fold_cov.update(enc_fields)
        fold_cov.update({
            "n_val_total": int(len(val_idx)),
            "n_val_evaluable": int(len(val_eval_idx)),
            "coverage_val": _coverage_fraction(len(val_eval_idx),
                                                len(val_idx)),
            "n_before_valid": int(evaluability_all["n_before_valid"]),
            "n_after_valid": int(evaluability_all["n_after_valid"]),
            "evaluability_rule": evaluability_all["rule"],
            "treatment_status": treated_status,
            "unavailable_counts_by_label": evaluability_all[
                "counts_by_label"],
            "n_test_missing_or_unavailable":
                int(len(test_idx) - len(test_eval_idx)),
            "n_train_missing_or_unavailable":
                int(len(train_idx) - len(train_eval_idx)),
        })
        if len(train_eval_idx) == 0 or len(val_eval_idx) == 0 or \
                len(test_eval_idx) == 0:
            reason_bits = []
            if len(train_eval_idx) == 0:
                reason_bits.append(
                    "no_evaluable_train_samples_after_common_before_after_mask")
            if len(val_eval_idx) == 0:
                reason_bits.append(
                    "no_evaluable_val_samples_after_common_before_after_mask")
            if len(test_eval_idx) == 0:
                reason_bits.append(
                    "no_evaluable_test_samples_after_common_before_after_mask")
            fold_tracking[str(fold_id)] = {
                "skipped": True,
                "status": "insufficient_data",
                "reason": "; ".join(reason_bits),
                "skip_kind": "insufficient_evaluable_samples",
                "n_train": int(len(train_idx)),
                "n_train_evaluable": int(len(train_eval_idx)),
                "n_val": int(len(val_idx)),
                "n_val_evaluable": int(len(val_eval_idx)),
                "n_test": int(len(test_idx)),
                "n_test_evaluable": int(len(test_eval_idx)),
                "encoder_retrained_before": False,
                "encoder_retrained_after": False,
                "n_train_encoder": 0,
                "n_val_encoder": 0,
                "coverage_train_encoder": enc_subset[
                    "coverage_train_encoder"],
                "coverage_val_encoder": enc_subset[
                    "coverage_val_encoder"],
                "encoder_train_indices_hash": None,
                "encoder_val_indices_hash": None,
                "encoder_subset": enc_subset,
                "coverage": fold_cov,
                "evaluability": {
                    "rule": evaluability_all["rule"],
                    "counts_by_label": evaluability_all["counts_by_label"],
                    "test_sample_labels": [
                        str(x) for x in evaluability_all["sample_labels"][
                            test_idx]],
                },
            }
            continue
        test_env_name = split_spec["envs"][int(fold["test_env"])]["env_name"]
        enc_before_dir = os.path.join(out_dir, "encoders_before",
                                      f"fold{fold_id}")
        enc_after_dir = os.path.join(out_dir, "encoders_after",
                                     f"fold{fold_id}")
        identity_check = None
        identity_inputs_equal = None
        if strict_identity_candidate:
            per_split = {}
            all_equal = True
            for split_name, split_indices in (
                    ("train_eval", train_eval_idx),
                    ("val_eval", val_eval_idx),
                    ("test_eval", test_eval_idx)):
                chk = _cache_inputs_equal_for_indices(
                    original_cache, treated_cache, component_id, split_indices)
                chk["indices_hash"] = _hash_indices(split_indices)
                chk["n_indices"] = int(len(split_indices))
                per_split[split_name] = chk
                all_equal = all_equal and bool(chk["equal"])
            identity_inputs_equal = bool(all_equal)
            identity_check = {
                "equal": bool(all_equal),
                "raw_X_and_V_exact_equal": bool(all_equal),
                "per_split": per_split,
                "note": "strict N0 identity: raw X and validity V arrays "
                        "compared exactly in chunks on all fold encoder/eval "
                        "indices with identical split/indices/config/seed",
            }
        before_info = train_component_encoder_fold(
            original_cache, component_id, split_spec, fold_id, enc_before_dir,
            latent_dim=latent_dim, lowdim_encoder=lowdim_encoder,
            epochs=epochs, max_steps=max_steps, batch_size=batch_size, lr=lr,
            seed=seed, device=device, continuous_loss=continuous_loss,
            huber_delta=huber_delta, train_indices=train_eval_idx,
            val_indices=val_eval_idx, subset_metadata=dict(enc_subset))
        identity_control = bool(identity_inputs_equal is True)
        encoder_reused_identity = False
        if identity_control:
            after_info = reuse_encoder_for_identity(
                before_info, enc_before_dir, enc_after_dir, component_id)
            encoder_reused_identity = True
        else:
            after_info = train_component_encoder_fold(
                treated_cache, component_id, split_spec, fold_id,
                enc_after_dir, latent_dim=latent_dim,
                lowdim_encoder=lowdim_encoder, epochs=epochs,
                max_steps=max_steps, batch_size=batch_size, lr=lr,
                seed=seed, device=device, continuous_loss=continuous_loss,
                huber_delta=huber_delta, train_indices=train_eval_idx,
                val_indices=val_eval_idx, subset_metadata=dict(enc_subset))
        for info in (before_info, after_info):
            if info["tracking"]["split_hash"] != split_spec["hash"]:
                raise ValueError("fold encoder split hash mismatch")
        if (before_info["train_idx"] != after_info["train_idx"] or
                before_info["val_idx"] != after_info["val_idx"] or
                before_info["tracking"]["train_indices_hash"] !=
                after_info["tracking"]["train_indices_hash"] or
                before_info["tracking"]["val_indices_hash"] !=
                after_info["tracking"]["val_indices_hash"]):
            raise ValueError(
                "before/after encoders must use identical common evaluable "
                "train/val indices")
        if (before_info["train_idx"] != [int(x) for x in train_eval_idx] or
                before_info["val_idx"] != [int(x) for x in val_eval_idx]):
            raise ValueError(
                "encoder indices do not match shared common evaluable subset")

        z_b_tr, _ = CA.encode_components(
            original_cache, [component_id], train_eval_idx, enc_before_dir,
            latent_dim=latent_dim, device=device)
        z_b_te, _ = CA.encode_components(
            original_cache, [component_id], test_eval_idx, enc_before_dir,
            latent_dim=latent_dim, device=device)
        z_b_tr = z_b_tr[component_id]
        z_b_te = z_b_te[component_id]
        if identity_control:
            # Same checkpoint and verified identical raw inputs/V: reuse the
            # before frozen encodings directly so identity features are
            # bitwise identical.
            z_a_tr = z_b_tr
            z_a_te = z_b_te
        else:
            z_a_tr, _ = CA.encode_components(
                treated_cache, [component_id], train_eval_idx, enc_after_dir,
                latent_dim=latent_dim, device=device)
            z_a_te, _ = CA.encode_components(
                treated_cache, [component_id], test_eval_idx, enc_after_dir,
                latent_dim=latent_dim, device=device)
            z_a_tr = z_a_tr[component_id]
            z_a_te = z_a_te[component_id]
        scopes = [("cross_test", test_eval_idx, test_idx, z_b_te, z_a_te)]
        if len(val_eval_idx) > 0:
            z_b_va, _ = CA.encode_components(
                original_cache, [component_id], val_eval_idx, enc_before_dir,
                latent_dim=latent_dim, device=device)
            if identity_control:
                z_a_va = z_b_va
            else:
                z_a_va, _ = CA.encode_components(
                    treated_cache, [component_id], val_eval_idx, enc_after_dir,
                    latent_dim=latent_dim, device=device)
            scopes.append(("source_val", val_eval_idx, val_idx,
                           z_b_va[component_id], z_a_va[component_id]))
        determinism_fold = before_info.get("determinism", determinism_top)

        # ---------------- readout before/after ----------------
        for scope_name, idx_s, idx_s_raw, zb_s, za_s in scopes:
            cov_scope = _coverage_fields(
                common_all, train_idx, train_eval_idx, idx_s_raw, idx_s)
            cov_scope.update(enc_fields)
            for tname, target in targets.items():
                vals = target["values"]
                ytr = vals[train_eval_idx]
                yte = vals[idx_s]
                for family in probe_families:
                    _, res_b, base_b = _fit_eval_target(
                        z_b_tr, zb_s, ytr, yte, target, family, probe_steps,
                        probe_lr, seed, device, hidden)
                    if identity_control:
                        # Same frozen encodings/features: reuse the exact
                        # before probe results for the identity control.
                        res_a, base_a = res_b, base_b
                    else:
                        _, res_a, base_a = _fit_eval_target(
                            z_a_tr, za_s, ytr, yte, target, family,
                            probe_steps, probe_lr, seed, device, hidden)
                    U_b = (base_b["loss"] - res_b["loss"]
                           if np.isfinite(base_b["loss"]) and
                           np.isfinite(res_b["loss"]) else float("nan"))
                    U_a = (base_a["loss"] - res_a["loss"]
                           if np.isfinite(base_a["loss"]) and
                           np.isfinite(res_a["loss"]) else float("nan"))
                    delta = U_a - U_b
                    is_cross = scope_name == "cross_test"
                    B_cross = (res_b["loss"] - res_a["loss"]) if (
                        is_cross and tname == "action") else float("nan")
                    result_rows.append({
                        "dataset": dataset, "fold": fold_id,
                        "eval_scope": scope_name, "target": tname,
                        "target_kind": target["kind"],
                        "component": component_id,
                        "treatment": TT.normalize_treatment_id(treatment_id),
                        "probe_family": family,
                        "n_train": int(len(train_eval_idx)),
                        "n_eval": int(len(idx_s)),
                        "R_empty_loss": base_b["loss"],
                        "R_before_loss": res_b["loss"],
                        "R_after_loss": res_a["loss"],
                        "U_Q_before": U_b, "U_Q_after": U_a,
                        "delta_U_Q": delta,
                        "metric_name": target["metric"],
                        "metric_before": res_b.get(target["metric"]),
                        "metric_after": res_a.get(target["metric"]),
                        "baseline_metric_before": base_b.get(
                            target["metric"]),
                        "baseline_metric_after": base_a.get(target["metric"]),
                        "cross_subject": bool(is_cross),
                        "B_cross": B_cross,
                        "split_hash": split_spec["hash"],
                        "encoder_retrained_before": True,
                        "encoder_retrained_after": True,
                        **cov_scope,
                    })

        # ---------------- physical restoration ----------------
        if treated_result is not None:
            cov_restore = _coverage_fields(
                common_all, train_idx, train_eval_idx, test_idx, test_eval_idx)
            cov_restore.update(enc_fields)
            X_orig, V_orig = original_cache.get_component(
                component_id, test_idx, with_valid=True)
            X_tr, V_tr = treated_cache.get_component(
                component_id, test_idx, with_valid=True)
            full_n = int(len(original_cache.meta["y"]))
            refs_all = dict(treated_result.get("refs") or {})
            refs_all.update(treated_result.get("removed") or {})
            refs_restore = _slice_refs_to_indices(refs_all, full_n, test_idx)
            try:
                restored = TT.restore_treatment(
                    treated_result["treatment_id"], component_id, X_tr,
                    refs_restore, V_tr)
                Xo = np.asarray(X_orig, dtype=np.float64)
                Xr = restored["X"]
                if Xr is not None and np.asarray(Xr).shape == Xo.shape:
                    Vcomp = np.asarray(V_orig, bool) & np.asarray(V_tr, bool) & \
                        (np.asarray(restored["V"], bool)
                         if restored["V"] is not None else True)
                    if bool(np.any(Vcomp)):
                        err = float(np.max(np.abs(
                            np.asarray(Xr, np.float64)[Vcomp] - Xo[Vcomp])))
                    else:
                        err = None
                    n_val_r = int(np.sum(Vcomp))
                else:
                    err = None
                    n_val_r = 0
                restore_status = tinfo.get(
                    "status", restored["exact"] and "applied")
                if n_val_r == 0:
                    restore_status = "insufficient_data"
                restore_rows.append({
                    "dataset": dataset, "fold": fold_id,
                    "component": component_id,
                    "treatment": restored_treatment_id(treatment_id),
                    "status": restore_status,
                    "restore_formula": restored["formula"],
                    "restore_exact": bool(restored["exact"]),
                    "restore_approximate": bool(restored["approximate"]),
                    "max_abs_error": err,
                    "n_valid": n_val_r,
                    "n_valid_elements": n_val_r,
                    "removed_quantity_keys": ",".join(sorted(
                        (treated_result.get("removed") or {}).keys())),
                    "reference_source": None,
                    "reference_units": None,
                    "independent_static_objects_not_duplicated": True,
                    "split_hash": split_spec["hash"],
                    **cov_restore,
                })
                # fill reference source/units from treatment metadata
                tmeta = tinfo.get("metadata", {})
                restore_rows[-1]["reference_source"] = tmeta.get(
                    "reference_source")
                restore_rows[-1]["reference_units"] = tmeta.get(
                    "reference_units")
            except Exception as exc:
                restore_rows.append({
                    "dataset": dataset, "fold": fold_id,
                    "component": component_id,
                    "treatment": TT.normalize_treatment_id(treatment_id),
                    "status": tinfo.get("status"),
                    "restore_formula": "restore_failed",
                    "restore_exact": False, "restore_approximate": False,
                    "max_abs_error": None, "n_valid": 0,
                    "n_valid_elements": 0,
                    "removed_quantity_keys": ",".join(sorted(
                        (treated_result.get("removed") or {}).keys())),
                    "reference_source": None, "reference_units": None,
                    "independent_static_objects_not_duplicated": True,
                    "split_hash": split_spec["hash"],
                    **cov_restore,
                })

        # ---------------- direct physical-space readout ----------------
        if physical_analysis:
            cov_phys = _coverage_fields(
                common_all, train_idx, train_eval_idx, test_idx, test_eval_idx)
            cov_phys.update(enc_fields)
            Xo_tr, Vo_tr = original_cache.get_component(
                component_id, train_eval_idx, with_valid=True)
            Xo_te, Vo_te = original_cache.get_component(
                component_id, test_eval_idx, with_valid=True)
            Xt_tr, Vt_tr = treated_cache.get_component(
                component_id, train_eval_idx, with_valid=True)
            Xt_te, Vt_te = treated_cache.get_component(
                component_id, test_eval_idx, with_valid=True)
            fo_tr = Xo_tr.reshape(len(train_eval_idx), -1).astype(np.float32)
            fo_te = Xo_te.reshape(len(test_eval_idx), -1).astype(np.float32)
            ft_tr = Xt_tr.reshape(len(train_eval_idx), -1).astype(np.float32)
            ft_te = Xt_te.reshape(len(test_eval_idx), -1).astype(np.float32)
            fd = int(fo_tr.shape[1])
            if fd > int(max_physical_features):
                physical_skip_reason = (
                    f"physical feature dim {fd} exceeds max_physical_features "
                    f"{max_physical_features}; direct physical readout skipped")
            else:
                for tname in [t for t in ("action", "subject") if t in targets]:
                    target = targets[tname]
                    vals = target["values"]
                    ytr = vals[train_eval_idx]
                    yte = vals[test_eval_idx]
                    for family in probe_families:
                        _, res_b, base_b = _fit_eval_target(
                            fo_tr, fo_te, ytr, yte, target, family,
                            probe_steps, probe_lr, seed, device, hidden)
                        if identity_control:
                            res_a, base_a = res_b, base_b
                        else:
                            _, res_a, base_a = _fit_eval_target(
                                ft_tr, ft_te, ytr, yte, target, family,
                                probe_steps, probe_lr, seed, device, hidden)
                        U_b = base_b["loss"] - res_b["loss"]
                        U_a = base_a["loss"] - res_a["loss"]
                        phys_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": "cross_test", "target": tname,
                            "target_kind": target["kind"],
                            "component": component_id,
                            "treatment": TT.normalize_treatment_id(
                                treatment_id),
                            "probe_family": family,
                            "n_train": int(len(train_eval_idx)),
                            "n_eval": int(len(test_eval_idx)),
                            "feature_dim": fd,
                            "R_empty_loss": base_b["loss"],
                            "R_before_loss": res_b["loss"],
                            "R_after_loss": res_a["loss"],
                            "U_Q_before": float(U_b),
                            "U_Q_after": float(U_a),
                            "delta_U_Q": float(U_a - U_b),
                            "metric_before": res_b.get(target["metric"]),
                            "metric_after": res_a.get(target["metric"]),
                            "split_hash": split_spec["hash"],
                            **cov_phys,
                        })

        # ---------------- encoded recovery of original component ----------
        if run_encoded_recovery:
            cov_rec = _coverage_fields(
                common_all, train_idx, train_eval_idx, test_idx, test_eval_idx)
            cov_rec.update(enc_fields)
            Xo_tr, Vo_tr = original_cache.get_component(
                component_id, train_eval_idx, with_valid=True)
            Xo_te, Vo_te = original_cache.get_component(
                component_id, test_eval_idx, with_valid=True)
            base_rec = CA.empty_recovery_baseline(
                Xo_tr, Vo_tr, Xo_te, Vo_te, kind)
            identity_recovery_cache = {}
            for role, ztr, zte in (
                    ("before_self_encoder", z_b_tr, z_b_te),
                    ("after_treated_encoder_to_original", z_a_tr, z_a_te)):
                for family in ["linear"] if "linear" not in probe_families \
                        else probe_families:
                    if identity_control and role.startswith("after_") and \
                            family in identity_recovery_cache:
                        rec, res = identity_recovery_cache[family]
                    else:
                        rec = CA.fit_masked_recovery(
                            ztr, Xo_tr, Vo_tr, kind, family=family,
                            steps=recovery_steps, lr=recovery_lr, seed=seed,
                            device=device, hidden=hidden)
                        res = CA.eval_masked_recovery(rec, zte, Xo_te, Vo_te)
                        if identity_control and role.startswith("before_"):
                            identity_recovery_cache[family] = (rec, res)
                    recovery_rows.append({
                        "dataset": dataset, "fold": fold_id,
                        "eval_scope": "cross_test",
                        "target": component_id, "target_kind": kind,
                        "component": component_id,
                        "treatment": TT.normalize_treatment_id(treatment_id),
                        "probe_family": family,
                        "source_role": role,
                        "n_train": int(len(train_eval_idx)),
                        "n_eval": int(len(test_eval_idx)),
                        "n_valid_eval": res["n_valid"],
                        "loss": res["loss"], "mae": res["mae"],
                        "r2": res["r2"],
                        "baseline_no_input_loss": base_rec["loss"],
                        "gain_over_none": (base_rec["loss"] - res["loss"]
                                           if np.isfinite(base_rec["loss"]) and
                                           np.isfinite(res["loss"]) else
                                           float("nan")),
                        "split_hash": split_spec["hash"],
                        **cov_rec,
                    })

        # ---------------- combination-increment changes ----------------
        fold_combo_skips = []
        fold_combo_encoder_info = {}
        if combo_partner_ids:
            for partner in combo_partner_ids:
                if partner not in original_cache.component_ids:
                    continue
                partner_valid_all = component_sample_validity_mask(
                    original_cache, partner)
                safe_p = str(partner).replace("/", "_")
                p_dir = os.path.join(out_dir, f"encoders_partner_{safe_p}",
                                     f"fold{fold_id}")
                p_train_idx = train_eval_idx[
                    partner_valid_all[train_eval_idx]]
                p_val_idx = val_eval_idx[
                    partner_valid_all[val_eval_idx]]
                p_subset_meta = _encoder_subset_metadata(
                    evaluability_all, fold, train_idx, val_idx,
                    p_train_idx, p_val_idx, partner_component=partner)
                p_enc_fields = _encoder_subset_fields(p_subset_meta)
                if len(p_train_idx) == 0 or len(p_val_idx) == 0:
                    for scope_name, idx_s, idx_s_raw, zb_s, za_s in scopes:
                        p_eval_idx = idx_s[
                            partner_valid_all[idx_s]]
                        fold_combo_skips.append({
                            "partner_component": partner,
                            "eval_scope": scope_name,
                            "status": "insufficient_data",
                            "reason": "no_evaluable_common_samples_with_partner",
                            "n_train_evaluable": int(len(p_train_idx)),
                            "n_eval_evaluable": int(len(p_eval_idx)),
                        })
                    continue
                p_info = train_component_encoder_fold(
                    original_cache, partner, split_spec, fold_id, p_dir,
                    latent_dim=latent_dim, lowdim_encoder=lowdim_encoder,
                    epochs=epochs, max_steps=max_steps,
                    batch_size=batch_size, lr=lr, seed=seed, device=device,
                    continuous_loss=continuous_loss, huber_delta=huber_delta,
                    train_indices=p_train_idx, val_indices=p_val_idx,
                    subset_metadata=dict(p_subset_meta))
                fold_combo_encoder_info[partner] = {
                    **p_enc_fields,
                    "train_indices_hash": p_info["tracking"][
                        "train_indices_hash"],
                    "val_indices_hash": p_info["tracking"][
                        "val_indices_hash"],
                    "before_after_shared_subset": True,
                    "indices_file": p_info["indices_file"],
                    "encoder_dir": p_info["encoder_dir"],
                    "encoder_subset": p_info["encoder_subset"],
                }
                for scope_name, idx_s, idx_s_raw, zb_s, za_s in scopes:
                    p_tr_mask = partner_valid_all[train_eval_idx]
                    p_ev_mask = partner_valid_all[idx_s]
                    p_eval_idx = idx_s[p_ev_mask]
                    if len(p_train_idx) == 0 or len(p_eval_idx) == 0:
                        fold_combo_skips.append({
                            "partner_component": partner,
                            "eval_scope": scope_name,
                            "status": "insufficient_data",
                            "reason": "no_evaluable_common_samples_with_partner",
                            "n_train_evaluable": int(len(p_train_idx)),
                            "n_eval_evaluable": int(len(p_eval_idx)),
                        })
                        continue
                    zp_tr, _ = CA.encode_components(
                        original_cache, [partner], p_train_idx, p_dir,
                        latent_dim=latent_dim, device=device)
                    zp_ev, _ = CA.encode_components(
                        original_cache, [partner], p_eval_idx, p_dir,
                        latent_dim=latent_dim, device=device)
                    zp_tr_arr = zp_tr[partner]
                    zp_s_arr = zp_ev[partner]
                    zb_tr_p = z_b_tr[p_tr_mask]
                    za_tr_p = z_a_tr[p_tr_mask]
                    zb_s_p = zb_s[p_ev_mask]
                    za_s_p = za_s[p_ev_mask]
                    cov_combo = _coverage_fields(
                        common_all, train_idx, p_train_idx, idx_s_raw,
                        p_eval_idx)
                    cov_combo.update(p_enc_fields)
                    for tname in [t for t in ("action", "subject")
                                  if t in targets]:
                        target = targets[tname]
                        vals = target["values"]
                        ytr = vals[p_train_idx]
                        yte = vals[p_eval_idx]
                        for family in probe_families:
                            _, r_ib, _ = _fit_eval_target(
                                zb_tr_p, zb_s_p, ytr, yte, target, family,
                                probe_steps, probe_lr, seed, device, hidden)
                            if identity_control:
                                r_ia = r_ib
                            else:
                                _, r_ia, _ = _fit_eval_target(
                                    za_tr_p, za_s_p, ytr, yte, target, family,
                                    probe_steps, probe_lr, seed, device,
                                    hidden)
                            _, r_j, _ = _fit_eval_target(
                                zp_tr_arr, zp_s_arr, ytr, yte, target, family,
                                probe_steps, probe_lr, seed, device, hidden)
                            _, r_pair_b, _ = _fit_eval_target(
                                np.concatenate([zb_tr_p, zp_tr_arr], axis=1),
                                np.concatenate([zb_s_p, zp_s_arr], axis=1),
                                ytr, yte, target, family, probe_steps,
                                probe_lr, seed, device, hidden)
                            if identity_control:
                                r_pair_a = r_pair_b
                            else:
                                _, r_pair_a, _ = _fit_eval_target(
                                    np.concatenate([za_tr_p, zp_tr_arr],
                                                   axis=1),
                                    np.concatenate([za_s_p, zp_s_arr],
                                                   axis=1),
                                    ytr, yte, target, family, probe_steps,
                                    probe_lr, seed, device, hidden)
                            dj_b = r_ib["loss"] - r_pair_b["loss"]
                            dj_a = r_ia["loss"] - r_pair_a["loss"]
                            di_b = r_j["loss"] - r_pair_b["loss"]
                            di_a = r_j["loss"] - r_pair_a["loss"]
                            combo_rows.append({
                                "dataset": dataset, "fold": fold_id,
                                "eval_scope": scope_name,
                                "target": tname, "target_kind": target["kind"],
                                "probe_family": family,
                                "target_component": component_id,
                                "partner_component": partner,
                                "treatment": TT.normalize_treatment_id(
                                    treatment_id),
                                "before_R_base": r_ib["loss"],
                                "before_R_pair": r_pair_b["loss"],
                                "after_R_base": r_ia["loss"],
                                "after_R_pair": r_pair_a["loss"],
                                "before_delta_j_given_i": dj_b,
                                "after_delta_j_given_i": dj_a,
                                "delta_change_combo_given_i": dj_a - dj_b,
                                "before_delta_i_given_j": di_b,
                                "after_delta_i_given_j": di_a,
                                "delta_change_combo_given_j": di_a - di_b,
                                "split_hash": split_spec["hash"],
                                **cov_combo,
                            })

        # ---------------- explicit reference-feature controls ----------------
        if reference_features is not None:
            cov_refctrl = _coverage_fields(
                common_all, train_idx, train_eval_idx, test_idx, test_eval_idx)
            cov_refctrl.update(enc_fields)
            rf_tr = reference_features[train_eval_idx]
            rf_te = reference_features[test_eval_idx]
            for target_name in [t for t in ("action", "subject")
                                if t in targets]:
                target = targets[target_name]
                vals = target["values"]
                ytr = vals[train_eval_idx]
                yte = vals[test_eval_idx]
                for family in probe_families:
                    identity_refctrl_cache = {}
                    for control, Xtr_c, Xte_c in (
                            ("before_only", z_b_tr, z_b_te),
                            ("after_only", z_a_tr, z_a_te),
                            ("before_plus_reference",
                             np.concatenate([z_b_tr, rf_tr], axis=1),
                             np.concatenate([z_b_te, rf_te], axis=1)),
                            ("after_plus_reference",
                             np.concatenate([z_a_tr, rf_tr], axis=1),
                             np.concatenate([z_a_te, rf_te], axis=1))):
                        source_control = (
                            "before_only" if control == "after_only" else
                            "before_plus_reference") if identity_control and \
                            control in ("after_only",
                                        "after_plus_reference") else control
                        if identity_control and \
                                source_control in identity_refctrl_cache:
                            res_c, base_c = identity_refctrl_cache[
                                source_control]
                        else:
                            _, res_c, base_c = _fit_eval_target(
                                Xtr_c, Xte_c, ytr, yte, target, family,
                                probe_steps, probe_lr, seed, device, hidden)
                            if identity_control and control in (
                                    "before_only", "before_plus_reference"):
                                identity_refctrl_cache[control] = (res_c,
                                                                  base_c)
                        U = base_c["loss"] - res_c["loss"]
                        refctrl_rows.append({
                            "dataset": dataset, "fold": fold_id,
                            "eval_scope": "cross_test",
                            "target": target_name,
                            "target_kind": target["kind"],
                            "component": component_id,
                            "treatment": TT.normalize_treatment_id(
                                treatment_id),
                            "probe_family": family,
                            "control": control,
                            "reference_feature_dim": int(
                                reference_features.shape[1]),
                            "n_train": int(len(train_eval_idx)),
                            "n_eval": int(len(test_eval_idx)),
                            "loss": res_c["loss"],
                            "U_Q": float(U),
                            "metric": res_c.get(target["metric"]),
                            "split_hash": split_spec["hash"],
                            **cov_refctrl,
                        })

        fold_tracking[str(fold_id)] = {
            "skipped": False,
            "status": "completed",
            "test_env_name": test_env_name,
            "test_env": int(fold["test_env"]),
            "n_train": int(len(train_eval_idx)),
            "n_train_total": int(len(train_idx)),
            "n_val": int(len(val_eval_idx)),
            "n_val_total": int(len(val_idx)),
            "n_test": int(len(test_eval_idx)),
            "n_test_total": int(len(test_idx)),
            "n_train_encoder": int(len(train_eval_idx)),
            "n_val_encoder": int(len(val_eval_idx)),
            "coverage_train_encoder": enc_subset["coverage_train_encoder"],
            "coverage_val_encoder": enc_subset["coverage_val_encoder"],
            "encoder_train_indices_hash": before_info["tracking"][
                "train_indices_hash"],
            "encoder_val_indices_hash": before_info["tracking"][
                "val_indices_hash"],
            "before_encoder_train_indices_hash": before_info["tracking"][
                "train_indices_hash"],
            "after_encoder_train_indices_hash": after_info["tracking"][
                "train_indices_hash"],
            "before_encoder_val_indices_hash": before_info["tracking"][
                "val_indices_hash"],
            "after_encoder_val_indices_hash": after_info["tracking"][
                "val_indices_hash"],
            "encoder_indices_same_before_after": True,
            "coverage": fold_cov,
            "combo_skips": fold_combo_skips,
            "combo_encoder_subsets": fold_combo_encoder_info,
            "encoder_before_dir": before_info["encoder_dir"],
            "encoder_after_dir": after_info["encoder_dir"],
            "encoder_before_indices_file": before_info["indices_file"],
            "encoder_after_indices_file": after_info["indices_file"],
            "encoder_retrained_before": True,
            "encoder_retrained_after": True,
            "encoder_reused_for_identity": bool(encoder_reused_identity),
            "identity_control": bool(identity_control),
            "identity_inputs_equal": identity_inputs_equal,
            "identity_check": identity_check,
            "identity_encoder_reused_from": (
                after_info.get("reused_from_encoder_dir")
                if encoder_reused_identity else None),
            "encoder_weights_equal_before_after": bool(
                encoder_reused_identity),
            "after_encoder_independent_training": bool(
                not encoder_reused_identity),
            "frozen_encoding_reused_for_identity": bool(identity_control),
            "identity_features_equal_before_after": bool(identity_control),
            "identity_delta_U_Q_exact_zero": bool(identity_control),
            "determinism": determinism_fold,
            "leaks_test_env": False,
            "split_hash": split_spec["hash"],
            "train_indices_hash": before_info["tracking"][
                "train_indices_hash"],
            "val_indices_hash": before_info["tracking"]["val_indices_hash"],
            "test_indices_hash": _hash_indices(test_idx),
            "before_train_loss": before_info["train_loss"],
            "before_val_loss": before_info["val_loss"],
            "after_train_loss": after_info["train_loss"],
            "after_val_loss": after_info["val_loss"],
            "before_global_steps": before_info["global_step"],
            "after_global_steps": after_info["global_step"],
            "encoder_subset": {
                **enc_subset,
                "before_train_indices_hash": before_info["tracking"][
                    "train_indices_hash"],
                "after_train_indices_hash": after_info["tracking"][
                    "train_indices_hash"],
                "before_val_indices_hash": before_info["tracking"][
                    "val_indices_hash"],
                "after_val_indices_hash": after_info["tracking"][
                    "val_indices_hash"],
                "same_before_after_train_indices": True,
                "same_before_after_val_indices": True,
                "before_indices_file": before_info["indices_file"],
                "after_indices_file": after_info["indices_file"],
                "before_encoder_dir": before_info["encoder_dir"],
                "after_encoder_dir": after_info["encoder_dir"],
            },
        }

    # ---------------- write CSV/tracking outputs ----------------
    _write_csv(os.path.join(out_dir, "results.csv"), result_rows,
               fieldnames=RESULT_FIELDS)
    _write_csv(os.path.join(out_dir, "restoration.csv"), restore_rows,
               fieldnames=RESTORATION_FIELDS)
    _write_csv(os.path.join(out_dir, "physical_readout.csv"), phys_rows,
               fieldnames=PHYSICAL_READOUT_FIELDS)
    _write_csv(os.path.join(out_dir, "recovery_before_after.csv"),
               recovery_rows, fieldnames=RECOVERY_FIELDS)
    _write_csv(os.path.join(out_dir, "combination_changes.csv"), combo_rows,
               fieldnames=COMBO_FIELDS)
    _write_csv(os.path.join(out_dir, "reference_control.csv"), refctrl_rows,
               fieldnames=REFERENCE_CONTROL_FIELDS)
    treated_cache_dir = os.path.abspath(treated_cache.cache_dir)
    source_cache_dir = os.path.abspath(original_cache.cache_dir)
    skipped_fold_ids = [k for k, v in fold_tracking.items()
                        if v.get("skipped")]
    insufficient_fold_ids = [
        k for k, v in fold_tracking.items()
        if v.get("skipped") and v.get("status") == "insufficient_data"]
    all_folds_skipped = (len(fold_ids) > 0 and
                         len(skipped_fold_ids) == len(fold_ids))
    no_result_outputs = not any([
        result_rows, phys_rows, recovery_rows, combo_rows, refctrl_rows,
        restore_rows])
    top_status = tinfo.get("status", "applied")
    top_skipped = False
    top_skip_reason = None
    if all_folds_skipped and no_result_outputs:
        top_status = "insufficient_data"
        top_skipped = True
        top_skip_reason = "; ".join(
            f"fold{k}:{fold_tracking[k].get('reason')}"
            for k in fold_tracking)
    dataset_coverage = {
        "n_total": int(evaluability_all["n_total"]),
        "n_evaluable": int(evaluability_all["n_common_evaluable"]),
        "n_before_valid": int(evaluability_all["n_before_valid"]),
        "n_after_valid": int(evaluability_all["n_after_valid"]),
        "coverage": _coverage_fraction(
            evaluability_all["n_common_evaluable"],
            evaluability_all["n_total"]),
        "evaluability_rule": evaluability_all["rule"],
        "counts_by_label": evaluability_all["counts_by_label"],
        "treatment_status": treated_status,
        "unavailable_vs_information_decline_note":
            "samples with all-invalid treated V (e.g. local missing "
            "reference) are unavailable and excluded from the common "
            "evaluable subset; finite before/after deltas are reported only "
            "on the common evaluable subset so information decline is never "
            "confused with unavailable data",
    }
    manifest = {
        "dataset": dataset,
        "component_id": component_id,
        "treatment_id": TT.normalize_treatment_id(treatment_id),
        "treatment": tinfo,
        "status": top_status,
        "skipped": bool(top_skipped),
        "skip_reason": top_skip_reason,
        "insufficient_data": bool(top_skipped),
        "skipped_folds": skipped_fold_ids,
        "insufficient_data_folds": insufficient_fold_ids,
        "coverage": dataset_coverage,
        "evaluability_rule": evaluability_all["rule"],
        "source": {
            "source_component_cache": source_cache_dir,
            "treated_component_cache": treated_cache_dir,
            "raw_source_cache": (original_cache.manifest.get(
                "source_cache") or {}).get("dir"),
            "source_component_spec": {
                k: orig_spec.get(k) for k in (
                    "component_id", "output_config", "kind", "shape", "unit",
                    "physical_group")},
        },
        "reference": {
            "static_references": treated_cache.manifest.get(
                "static_references"),
            "treatment_reference": tinfo.get("reference"),
            "reference_protocol": tinfo.get("reference_protocol"),
            "reference_control_available": reference_features is not None,
            "note": "treated output is never auto-concatenated with removed "
                    "reference; removal/restoration/combination controls are "
                    "explicitly labelled",
        },
        "split_file": os.path.abspath(split_file) if split_file else None,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "folds": fold_ids,
        "fold_tracking": fold_tracking,
        "encoder_retrained": True,
        "encoders_retrained": {
            "before": True, "after": True,
            "same_template": True,
            "common_evaluable_subset": True,
            "subset_rule": evaluability_all["rule"],
            "train_val_indices_identical_before_after": True,
            "indices_recorded_per_encoder": "indices.json + hash in "
                                            "fold_tracking/config",
            "config": {
                "latent_dim": int(latent_dim),
                "lowdim_encoder": lowdim_encoder,
                "epochs": int(epochs), "max_steps": max_steps,
                "batch_size": int(batch_size), "lr": lr,
                "continuous_loss": continuous_loss,
                "huber_delta": huber_delta, "seed": int(seed),
            },
        },
        "encoder_subsets": {
            k: v.get("encoder_subset") for k, v in fold_tracking.items()
            if v.get("encoder_subset") is not None},
        "formal_loso": True,
        "leaks_test_env": False,
        "encoder_training_protocol": (
            "per outer fold: before and after encoders both use the SAME "
            "common before/after evaluable subset restricted to the "
            "source-domain non-test environments' train in-splits and val "
            "out-splits (test environment excluded); common subset requires "
            "treatment status applied/identity/degenerate and at least one "
            "valid element in both before and after V; per-encoder actual "
            "train/val indices are recorded in indices.json plus counts/"
            "coverage/hashes; empty common train or val subset skips the "
            "fold with insufficient_data; readout probes fit on the same "
            "source train subset and evaluated on cross_test/source_val; the "
            "same template is used for both branches"),
        "probe_config": {
            "families": probe_families, "steps": int(probe_steps),
            "lr": probe_lr, "hidden": int(hidden), "seed": int(seed),
            "input_standardization": "train_mean_std_fixed",
            "recovery_steps": int(recovery_steps),
        },
        "physical_analysis": bool(physical_analysis),
        "physical_readout_skipped_reason": physical_skip_reason,
        "max_physical_features": int(max_physical_features),
        "combo_partner_ids": list(combo_partner_ids or []),
        "files": {
            "results": "results.csv",
            "restoration": "restoration.csv",
            "physical_readout": "physical_readout.csv",
            "recovery_before_after": "recovery_before_after.csv",
            "combination_changes": "combination_changes.csv",
            "reference_control": "reference_control.csv",
        },
        "counts": {
            "results": len(result_rows), "restoration": len(restore_rows),
            "physical_readout": len(phys_rows),
            "recovery_before_after": len(recovery_rows),
            "combination_changes": len(combo_rows),
            "reference_control": len(refctrl_rows),
        },
        "notes": [
            "delta_U_Q(i,a) = U_Q(after) - U_Q(before) under same target, "
            "baseline and evaluation conditions.",
            "B_cross = R_Y^cross(before) - R_Y^cross(after); positive means "
            "improved cross-subject action prediction.",
            "Linear/small probes operate on frozen encodings; before and "
            "after encoders are both retrained per fold with the same "
            "template using source-domain data only.",
            "Physical-space readout and physical restoration are direct "
            "references independent of encoder retraining.",
            "Combination increment rows compare Delta_Q(j|i) before vs after "
            "for explicitly requested partner components; treated output is "
            "not silently concatenated with removed reference quantities.",
            "Reference-feature controls are explicit only when reference "
            "features are supplied (reference_control_available flag).",
            "Evaluability: a treatment x component sample is evaluable iff "
            "the treatment status is applied/identity/degenerate and both "
            "before and after V have at least one valid element; readout, "
            "physical, recovery, combination and reference-control analyses "
            "use the common before-and-after evaluable subset with explicit "
            "coverage (n_total/n_evaluable/n_train_total/n_train_evaluable/"
            "n_eval_total/n_eval_evaluable/coverage_train/coverage_eval).  "
            "Both before and after encoders are trained/validated on the "
            "identical source-domain fold train/val restriction of this "
            "common evaluable subset (n_train_encoder/n_val_encoder plus "
            "coverage_train_encoder/coverage_val_encoder and index hashes/"
            "indices.json); partner-combination encoders additionally "
            "require partner validity.  All-invalid treated samples (e.g. "
            "local missing reference) are unavailable missing data, not "
            "information decline; if a fold has no evaluable train, val, or "
            "test samples it is skipped with status=insufficient_data and "
            "no encoder is trained.",
        ],
    }
    identity_reuse_folds = [
        str(k) for k, v in fold_tracking.items()
        if v.get("encoder_reused_for_identity")]
    identity_info_folds = {}
    for k, v in fold_tracking.items():
        if v.get("skipped"):
            continue
        identity_info_folds[str(k)] = {
            "encoder_reused_for_identity": bool(v.get(
                "encoder_reused_for_identity")),
            "identity_inputs_equal": v.get("identity_inputs_equal"),
            "frozen_encoding_reused_for_identity": bool(v.get(
                "frozen_encoding_reused_for_identity")),
            "identity_features_equal_before_after": bool(v.get(
                "identity_features_equal_before_after")),
            "identity_delta_U_Q_exact_zero": bool(v.get(
                "identity_delta_U_Q_exact_zero")),
            "identity_check": v.get("identity_check"),
            "identity_encoder_reused_from": v.get(
                "identity_encoder_reused_from"),
            "determinism": v.get("determinism"),
        }
    manifest["determinism"] = determinism_top
    manifest["identity_encoder_reuse"] = {
        "candidate": bool(strict_identity_candidate),
        "treatment_id": TT.normalize_treatment_id(treatment_id),
        "treatment_status": treated_status,
        "enabled": bool(identity_reuse_folds),
        "enabled_folds": identity_reuse_folds,
        "folds": identity_info_folds,
        "verification_rule": (
            "strict N0 identity treatment (status=identity) with raw X and "
            "validity V arrays compared exactly in chunks on all fold "
            "train_eval/val_eval/test_eval indices, identical split/indices, "
            "seed and training config; a single trained before encoder "
            "checkpoint is reused for the after branch and before frozen "
            "encodings/probe results are reused, so identity delta_U_Q=0 "
            "and B_cross=0 exactly"),
        "note": (
            "Strict identity/N0 avoids pretending two independent CUDA "
            "encoder trainings are numerically identical; non-identity "
            "treatments keep independent before/after retraining under the "
            "recorded deterministic settings."),
    }
    manifest["encoders_retrained"].update({
        "determinism": determinism_top,
        "identity_encoder_reused": bool(identity_reuse_folds),
        "identity_reuse_folds": identity_reuse_folds,
        "identity_encoder_reuse": manifest["identity_encoder_reuse"],
    })
    manifest["probe_config"]["identity_control_policy"] = (
        "strict N0 identity verified with identical before/after raw X,V "
        "reuses one encoder checkpoint and frozen before encodings/probe "
        "results; identity control delta_U_Q and B_cross are exactly 0 "
        "(probe standardization remains fixed train_mean_std_fixed and "
        "baseline configurations are unchanged)")
    if dataset == "TactileMovePortAction" and component_id == "field.full":
        manifest["moveport_field_full_note"] = (
            "MovePort field.full is a high-dimensional spatio-temporal field "
            "[N,30,2,11,31]; for N0 identity before/after raw X/V are "
            "verified exactly equal, one encoder checkpoint and identical "
            "frozen encodings are reused, so all readout delta_U_Q/B_cross "
            "are exactly 0. The older nonzero N0 control values came from "
            "independent CUDA encoder retraining non-determinism (conv "
            "backward) rather than a data/treatment difference; deterministic "
            "settings are now recorded. Direct physical-space readout is "
            "skipped when the flattened physical feature dimension exceeds "
            "max_physical_features; linear probes use standardized frozen "
            "latents with fixed train mean/std and fixed seed/steps/lr.")
        manifest["notes"].append(manifest["moveport_field_full_note"])
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    _save_json(os.path.join(out_dir, "config.json"), {
        "component_id": component_id,
        "treatment_id": TT.normalize_treatment_id(treatment_id),
        "treatment_info": tinfo,
        "component_spec": {k: orig_spec.get(k) for k in (
            "component_id", "output_config", "kind", "shape", "unit",
            "physical_group", "operator_chain", "params")},
        "source_component_cache": source_cache_dir,
        "treated_component_cache": treated_cache_dir,
        "split_file": os.path.abspath(split_file) if split_file else None,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "folds": fold_ids,
        "probe_config": manifest["probe_config"],
        "encoder_config": manifest["encoders_retrained"]["config"],
        "encoder_subsets": manifest["encoder_subsets"],
        "encoders_retrained": manifest["encoders_retrained"],
        "encoder_training_protocol": manifest["encoder_training_protocol"],
        "evaluability_rule": evaluability_all["rule"],
        "determinism": determinism_top,
        "identity_encoder_reuse": manifest["identity_encoder_reuse"],
        "formal_loso": True, "leaks_test_env": False,
        "encoder_retrained": True,
        "config_extra": config_extra or {},
    })
    return {
        "manifest": manifest,
        "out_dir": os.path.abspath(out_dir),
        "result_rows": result_rows,
        "restore_rows": restore_rows,
        "phys_rows": phys_rows,
        "recovery_rows": recovery_rows,
        "combo_rows": combo_rows,
        "refctrl_rows": refctrl_rows,
        "fold_tracking": fold_tracking,
    }


def restored_treatment_id(treatment_id):
    return TT.normalize_treatment_id(treatment_id)


# --- STAGE2_PART3 ---
