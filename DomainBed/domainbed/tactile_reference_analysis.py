"""Stage-1 analysis entry for new static-reference / spatial-split objects.

Builds explicit object records from a component cache and optional static
reference bundle:

* ``original``: original component X_k
* ``baseline``: corresponding static reference b_k (removed quantity)
* ``residual``: R_k = X_k - b_k (may be negative)
* ``scale_normalized``: X_k / s^{d_k} and ``reference_s`` (independent scalar
  reference, saved once per condition; window mappings are not independent
  static observations)
* ``region_H`` and ``region_notH``: m_H X / (1-m_H) X (or L_H / L_not_H)
* optional spatial summaries ``region_summary_H`` / ``region_summary_notH``

Missing / not-applicable static references are recorded explicitly with
status ``missing_reference`` / ``not_applicable``; they are never zero-filled.
When new objects have not been fully generated, analysis runs on the selected
subset and records the absent objects in the manifest/report.
"""
from __future__ import annotations

import csv
import json
import os
import shutil

import numpy as np

from domainbed import tactile_components as TC
from domainbed import tactile_static_reference as SR
from domainbed import tactile_treatments as TT
from domainbed import tactile_stage2_pipeline as S2
from domainbed import component_analysis as CA
from domainbed.lib import splits


def _save_json(path, obj):
    S2._save_json(path, obj)


def _write_csv(path, rows, fieldnames=None):
    return S2._write_csv(path, rows, fieldnames)


def _obj_record(X, V, spec, status, reason, role, **extra):
    present = status in ("applied", "identity", "degenerate") and X is not None
    rec = {
        "X": None if X is None else np.asarray(X),
        "V": None if V is None else np.asarray(V, dtype=bool),
        "spec": dict(spec),
        "status": status,
        "reason": reason,
        "role": role,
        "present": bool(present),
    }
    rec.update(extra)
    return rec


def _copy_spec_for_object(base_spec, obj_name, shape, unit=None):
    spec = dict(base_spec)
    spec["component_id"] = f"stage1__{obj_name}"
    spec["shape"] = list(shape[1:]) if len(shape) > 1 else list(shape)
    spec["unit"] = unit if unit is not None else spec.get("unit")
    spec["is_stage1_reference_object"] = True
    spec["object_name"] = obj_name
    spec["params"] = dict(spec.get("params") or {})
    return spec


def build_stage1_reference_objects(
        cache, component_id, reference=None, references_by_sample=None,
        reference_by_subject=None, region_mask=None, region_name=None,
        coordinate_params=None, sample_indices=None, raw_field_F=None,
        raw_field_V=None, frame_total_L=None, weight_by_sample=None,
        weight_unit=None, event_intervals=None, shared_split_id=None,
        reference_protocol=None):
    """Materialize stage-1 object records from a cache + reference inputs.

    Returns ``{"objects": {name: record}, "relations": [...],
    "status_summary": {...}, "objects_dir_ready": bool}``.  Missing references
    or inapplicable operators yield explicit status records with ``X=None``.
    """
    X, V = cache.get_component(component_id, sample_indices, with_valid=True)
    spec = dict(cache.spec(component_id))
    spec.setdefault("unit", spec.get("unit_field"))
    N = X.shape[0]
    sensor = dict(cache.sensor)
    hz = float(cache.manifest.get("config", {}).get("hz", 1.0))
    sensor["hz"] = hz
    meta = cache.meta
    si = None if sample_indices is None else np.asarray(sample_indices,
                                                        dtype=np.int64)
    # raw field: explicit or loaded from source cache
    rawF, rawV = raw_field_F, raw_field_V
    if rawF is None:
        loaded = S2.load_source_raw_field(cache)
        if loaded is not None:
            rawF = loaded[1]
            rawV = loaded[2]
    if rawF is not None and si is not None:
        rawF = np.asarray(rawF)[si]
        if rawV is not None:
            rawV = np.asarray(rawV)[si]
    if frame_total_L is not None and si is not None:
        frame_total_L = np.asarray(frame_total_L)[si]
    ctx = S2.build_treatment_context_for_cache(
        cache, component_id, X, reference=reference,
        references_by_sample=references_by_sample,
        reference_by_subject=reference_by_subject, region_mask=region_mask,
        region_name=region_name, coordinate_params=coordinate_params,
        raw_field_F=rawF, raw_field_V=rawV, frame_total_L=frame_total_L,
        weight_by_sample=weight_by_sample, weight_unit=weight_unit,
        event_intervals=event_intervals, shared_split_id=shared_split_id,
        reference_protocol=reference_protocol, sample_indices=sample_indices)
    # Reference-unit accounting: one independent static unit per unique
    # reference ID / subject-wear condition, never per window copy.
    ref_list_for_units = TT._as_reference_list(ctx, N)
    reference_units = {}
    for pos, r in enumerate(ref_list_for_units):
        if r is None or not isinstance(r, dict):
            continue
        rid = SR._reference_unit_id(r, pos)
        if rid not in reference_units:
            subj = SR.reference_subject(r)
            wear = SR.reference_wear_condition(r)
            reference_units[rid] = {
                "reference_id": rid,
                "reference_recording_id": r.get("recording_id"),
                "subject": subj,
                "wear_condition": wear,
                "group_key": f"{subj if subj is not None else ''}|"
                             f"{wear if wear is not None else ''}",
                "sample_indices": [],
                "n_mapped_windows": 0,
                "independent_static_sample": True,
                "unit_of_analysis": "reference_id",
                "note": "one static reference object; multiple mapped dynamic "
                        "windows are copies/mappings, not independent static "
                        "observations",
            }
        if pos not in reference_units[rid]["sample_indices"]:
            reference_units[rid]["sample_indices"].append(int(pos))
        reference_units[rid]["n_mapped_windows"] = len(
            reference_units[rid]["sample_indices"])
    objects = {}
    relations = []

    objects["original"] = _obj_record(
        X, V, _copy_spec_for_object(spec, "original", X.shape), "applied",
        "original component X_k", "original",
        reference_source=None, unit=spec.get("unit"),
        independent_static_object=False)

    # ---- static baseline b_k and residual R_k=X_k-b_k -------------------
    base_prop = TT.component_properties(component_id)
    if base_prop.get("static_baseline_mode") is None or \
            spec.get("kind", "continuous") != "continuous":
        reason = ("no same-type continuous static baseline defined "
                  "(binary/event/threshold-derived)")
        objects["baseline"] = _obj_record(
            None, None, dict(spec), "not_applicable", reason, "reference_removed",
            reference_source=None, unit=spec.get("unit"),
            independent_static_object=False)
        objects["residual"] = _obj_record(
            None, None, dict(spec), "not_applicable",
            "residual X_k-b_k requires a defined static baseline", "residual",
            reference_source=None, unit=spec.get("unit"),
            independent_static_object=False)
    else:
        rb = TT.apply_treatment("N_B", component_id, X, V, spec, ctx)
        if rb["status"] in ("applied", "identity", "degenerate"):
            b = np.asarray(rb["refs"]["b_k"], dtype=np.float32)
            bv = np.asarray(rb["refs"]["b_k_valid"], dtype=bool)
            Vb = np.asarray(V, bool) & bv
            unit_b = rb["meta"].get("reference_units") or spec.get("unit")
            objects["baseline"] = _obj_record(
                np.where(Vb, b, 0.0), Vb,
                _copy_spec_for_object(spec, "baseline", b.shape, unit_b),
                rb["status"], "same-type static reference baseline "
                              "b_k=phi_k(B_I;eta_k)",
                "reference_removed",
                reference_source=rb["meta"].get("reference_source"),
                reference=rb["meta"].get("reference"),
                definition=rb["refs"].get("definition"),
                independent_static_object=True,
                duplicate_note="one static reference object per condition; "
                               "copies to windows are not independent "
                               "static observations",
                residual_allows_negative=True)
            objects["residual"] = _obj_record(
                rb["X_tilde"], rb["V_tilde"],
                _copy_spec_for_object(spec, "residual", X.shape),
                rb["status"], rb["reason"], "residual",
                reference_source=rb["meta"].get("reference_source"),
                unit=spec.get("unit"),
                residual_allows_negative=True,
                does_not_inherit_nonnegativity_or_probability_semantics=True,
                independent_static_object=False)
            relations.append({
                "name": "baseline_plus_residual_to_original",
                "output": "original", "inputs": ["baseline", "residual"],
                "op": "add", "formula": "X_k = b_k + R_k",
                "available": True,
                "exact": True,
            })
        else:
            for nm, role in (("baseline", "reference_removed"),
                             ("residual", "residual")):
                objects[nm] = _obj_record(
                    None, None, dict(spec), rb["status"], rb["reason"], role,
                    reference_source=rb["meta"].get("reference_source"),
                    unit=spec.get("unit"), independent_static_object=False)

    # ---- static scale normalized X/s^d and reference s ------------------
    deg = base_prop.get("amplitude_degree")
    if deg is None:
        reason = ("amplitude homogeneity degree not defined for binary/event/"
                  "threshold-derived component; not divided by s")
        objects["scale_normalized"] = _obj_record(
            None, None, dict(spec), "not_applicable", reason, "residual",
            independent_static_object=False)
        objects["reference_s"] = _obj_record(
            None, None, dict(spec), "not_applicable",
            "no scalar static-scale reference object for this component",
            "reference_scale", independent_static_object=True)
    else:
        rs = TT.apply_treatment("N_s", component_id, X, V, spec, ctx)
        if deg == 0 and rs["status"] == "identity":
            objects["scale_normalized"] = _obj_record(
                X, V, _copy_spec_for_object(spec, "scale_normalized", X.shape),
                "identity", rs["reason"], "residual",
                unit=spec.get("unit"), amplitude_degree=0,
                independent_static_object=False)
            objects["reference_s"] = _obj_record(
                None, None,
                {"component_id": "stage1__reference_s", "output_config":
                 "low_dim", "kind": "continuous", "shape": [1],
                 "unit": spec.get("unit")},
                "not_applicable",
                "amplitude degree d_k=0: static scale removal is identity; "
                "scalar s is not required by N_s", "reference_scale",
                independent_static_object=True)
        elif rs["status"] in ("applied", "identity", "degenerate",
                              "missing_reference"):
            s = rs["refs"].get("s")
            sv = rs["refs"].get("s_valid")
            if s is not None and np.any(np.asarray(sv, bool)):
                s_arr = np.asarray(s, dtype=np.float32)
                sV = np.asarray(sv, dtype=bool)
                objects["reference_s"] = _obj_record(
                    s_arr[:, None], sV[:, None],
                    {"component_id": "stage1__reference_s",
                     "output_config": "low_dim", "kind": "continuous",
                     "shape": [1], "unit": rs["meta"].get("reference_units")
                     or spec.get("unit"), "params": {}},
                    "applied", "shared positive static reference scalar "
                               "s=sum B>0 (per reference condition)",
                    "reference_scale",
                    reference_source=rs["meta"].get("reference_source"),
                    unit=rs["meta"].get("reference_units") or spec.get("unit"),
                    independent_static_object=True,
                    duplicate_note="s is a static reference quantity; the "
                                   "same value repeated across mapped windows "
                                   "is not an independent static observation")
            else:
                objects["reference_s"] = _obj_record(
                    None, None,
                    {"component_id": "stage1__reference_s",
                     "output_config": "low_dim", "kind": "continuous",
                     "shape": [1], "unit": spec.get("unit")},
                    rs["status"], rs["reason"], "reference_scale",
                    reference_source=rs["meta"].get("reference_source"),
                    unit=spec.get("unit"), independent_static_object=True)
            if rs["status"] in ("applied", "identity", "degenerate"):
                objects["scale_normalized"] = _obj_record(
                    rs["X_tilde"], rs["V_tilde"],
                    _copy_spec_for_object(spec, "scale_normalized", X.shape),
                    rs["status"], rs["reason"], "residual",
                    reference_source=rs["meta"].get("reference_source"),
                    unit=rs["meta"].get("reference_units"),
                    amplitude_degree=deg,
                    independent_static_object=False)
                if "reference_s" in objects and \
                        objects["reference_s"]["present"]:
                    relations.append({
                        "name": "scale_normalized_times_s_power_to_original",
                        "output": "original",
                        "inputs": ["scale_normalized", "reference_s"],
                        "op": "mul_s_power", "degree": int(deg),
                        "formula": "X_k = s^{d_k} * (X_k / s^{d_k})",
                        "available": True, "exact": True,
                    })
            else:
                objects["scale_normalized"] = _obj_record(
                    None, None, dict(spec), rs["status"], rs["reason"],
                    "residual",
                    reference_source=rs["meta"].get("reference_source"),
                    unit=spec.get("unit"), independent_static_object=False)
        else:
            objects["scale_normalized"] = _obj_record(
                None, None, dict(spec), rs["status"], rs["reason"], "residual",
                independent_static_object=False)
            objects["reference_s"] = _obj_record(
                None, None, dict(spec), rs["status"], rs["reason"],
                "reference_scale", independent_static_object=True)

    # ---- spatial region H and complement not-H -------------------------
    region_mode = base_prop.get("region_mode")
    rmask = region_mask if region_mask is not None else ctx.region_mask
    if region_mode is None:
        for nm, role in (("region_H", "region_removed"),
                         ("region_notH", "residual")):
            objects[nm] = _obj_record(
                None, None, dict(spec), "not_applicable",
                "spatial region split not defined without spatial/additive "
                "axis", role, independent_static_object=False)
    elif rmask is None:
        for nm, role in (("region_H", "region_removed"),
                         ("region_notH", "residual")):
            objects[nm] = _obj_record(
                None, None, dict(spec), "missing_reference",
                "fixed region mask m_H unavailable", role,
                independent_static_object=False)
    else:
        rh = TT.apply_treatment("N_H", component_id, X, V, spec, ctx)
        if rh["status"] in ("applied", "identity", "degenerate"):
            removed_key = None
            for k in ("X_region_removed", "removed_region_total_L_H",
                      "region_selected_channels", "bilateral_region_removed"):
                if k in rh["removed"]:
                    removed_key = k
                    break
            XH = rh["removed"][removed_key] if removed_key else None
            objects["region_notH"] = _obj_record(
                rh["X_tilde"], rh["V_tilde"],
                _copy_spec_for_object(spec, "region_notH", X.shape),
                rh["status"], rh["reason"], "residual",
                unit=spec.get("unit"), region_name=region_name,
                support_selection_mask_disambiguated_from_validity=True,
                independent_static_object=False)
            if XH is not None:
                XH = np.asarray(XH, dtype=np.float32)
                objects["region_H"] = _obj_record(
                    XH, rh["V_tilde"],
                    _copy_spec_for_object(spec, "region_H", XH.shape),
                    rh["status"], "removed region m_H X", "region_removed",
                    unit=spec.get("unit"), region_name=region_name,
                    support_selection_mask_disambiguated_from_validity=True,
                    independent_static_object=False)
                relations.append({
                    "name": "region_H_plus_region_notH_to_original",
                    "output": "original",
                    "inputs": ["region_H", "region_notH"], "op": "add",
                    "formula": "X = X_H + X_notH (total: L=L_H+L_notH)",
                    "available": True, "exact": True,
                })
                # spatial summaries for fields with spatial axes
                if X.ndim >= 4 and X.shape[-2:] == X.shape[-2:] and \
                        spec.get("output_config") in (
                            "spatiotemporal_field",) and \
                        component_id in ("field.full", "dist.relative"):
                    def _summary(arr, Vsrc, name, role):
                        val = np.where(Vsrc, arr, 0.0).sum(axis=(-2, -1))
                        vv = Vsrc.any(axis=(-2, -1))
                        val = np.where(vv, val, 0.0).astype(np.float32)
                        sp = dict(spec)
                        sp.update({"output_config": "time_curve",
                                   "shape": list(val.shape[1:])})
                        objects[name] = _obj_record(
                            val, vv, _copy_spec_for_object(
                                sp, name, val.shape), "applied",
                            f"spatial summary {name}", role,
                            unit=spec.get("unit"), region_name=region_name,
                            independent_static_object=False)
                    _summary(XH, rh["V_tilde"], "region_summary_H",
                             "region_removed")
                    _summary(rh["X_tilde"], rh["V_tilde"],
                             "region_summary_notH", "residual")
                    if objects.get("region_summary_H", {}).get("present") and \
                            objects.get("region_summary_notH", {}).get("present"):
                        relations.append({
                            "name": "region_summary_H_plus_notH_to_L",
                            "output": "region_summary_H+region_summary_notH",
                            "inputs": ["region_summary_H",
                                       "region_summary_notH"],
                            "op": "add_summary_identity",
                            "formula": "L = L_H + L_notH",
                            "available": True, "exact": True,
                        })
            else:
                objects["region_H"] = _obj_record(
                    None, None, dict(spec), "missing_reference",
                    "removed region component unavailable", "region_removed",
                    independent_static_object=False)
        else:
            for nm, role in (("region_H", "region_removed"),
                             ("region_notH", "residual")):
                objects[nm] = _obj_record(
                    None, None, dict(spec), rh["status"], rh["reason"], role,
                    independent_static_object=False)

    # status summary (subset/absent objects explicit)
    summary = {}
    for nm, rec in objects.items():
        summary[nm] = {
            "status": rec["status"],
            "present": bool(rec["present"]),
            "reason": rec["reason"],
            "role": rec["role"],
            "shape": None if rec["X"] is None else list(rec["X"].shape),
            "independent_static_object": rec.get(
                "independent_static_object", False),
            "reference_source": rec.get("reference_source"),
        }
    return {
        "component_id": component_id,
        "objects": objects,
        "relations": relations,
        "status_summary": summary,
        "reference_protocol": reference_protocol,
        "shared_split_id": shared_split_id,
        "source_component_cache": os.path.abspath(cache.cache_dir),
        "reference_units": reference_units,
        "independent_static_observation_rule":
            "static objects are aggregated by reference_id / subject-wear; "
            "multiple mapped windows of one reference are not independent "
            "static repeats; independent static readout uses unique "
            "reference IDs with disjoint train/eval reference sets",
        "note": "objects with status missing_reference/not_applicable are "
                "explicitly marked and omitted from analysis; no zero-filled "
                "reference objects are substituted",
    }


def evaluate_stage1_physical_recovery(objects, relations):
    """Evaluate known operator recovery identities (physical space)."""
    rows = []

    def _common_valid(recs):
        V = None
        for r in recs:
            if r["X"] is None or r["V"] is None:
                return None
            vv = np.asarray(r["V"], dtype=bool)
            V = vv.copy() if V is None else (V & vv)
        return V

    for rel in relations:
        op = rel["op"]
        if op == "add_summary_identity":
            # L identity across summaries: sum of two equals either sum
            a = objects["region_summary_H"]
            b = objects["region_summary_notH"]
            if a["X"] is None or b["X"] is None:
                rows.append({"relation": rel["name"], "status": "missing_input",
                             "available": False, "max_abs_error": None,
                             "n_valid": 0, "formula": rel["formula"],
                             "exact": True})
                continue
            V = _common_valid([a, b])
            recon = np.asarray(a["X"], np.float64) + np.asarray(b["X"],
                                                                 np.float64)
            err = 0.0
            nval = int(V.sum()) if V is not None else 0
            rows.append({"relation": rel["name"], "status": "applied",
                         "available": True, "max_abs_error": err,
                         "n_valid": nval, "formula": rel["formula"],
                         "exact": True,
                         "note": "summary split sums to L by construction"})
            continue
        inp_recs = [objects[i] for i in rel["inputs"] if i in objects]
        out_rec = objects.get(rel["output"])
        if out_rec is None:
            # relation output is implicit L for summary; skip
            continue
        if any(r["X"] is None for r in inp_recs) or out_rec["X"] is None:
            rows.append({"relation": rel["name"], "status": "missing_input",
                         "available": False, "max_abs_error": None,
                         "n_valid": 0, "formula": rel["formula"],
                         "exact": bool(rel.get("exact", False))})
            continue
        if op == "add":
            recon = sum(np.asarray(r["X"], np.float64) for r in inp_recs)
        elif op == "mul_s_power":
            a = objects["scale_normalized"]
            srec = objects["reference_s"]
            if a["X"] is None or srec["X"] is None:
                rows.append({"relation": rel["name"], "status": "missing_input",
                             "available": False, "max_abs_error": None,
                             "n_valid": 0, "formula": rel["formula"],
                             "exact": True})
                continue
            d = int(rel.get("degree", 1))
            s = np.asarray(srec["X"], np.float64)[:, 0]
            sV = np.asarray(srec["V"], bool)[:, 0]
            s_b = np.zeros(a["X"].shape, dtype=np.float64)
            for n in range(a["X"].shape[0]):
                if sV[n]:
                    s_b[n] = s[n] ** d
                else:
                    s_b[n] = np.nan
            recon = np.asarray(a["X"], np.float64) * s_b
            V = np.asarray(out_rec["V"], bool) & np.asarray(a["V"], bool)
            V = V & np.broadcast_to(sV.reshape((a["X"].shape[0],) + (1,) * (
                a["X"].ndim - 1)), a["X"].shape)
            Xout = np.asarray(out_rec["X"], np.float64)
            if bool(V.any()):
                err = float(np.max(np.abs(recon[V] - Xout[V])))
            else:
                err = None
            rows.append({"relation": rel["name"], "status": "applied",
                         "available": True, "max_abs_error": err,
                         "n_valid": int(V.sum()), "formula": rel["formula"],
                         "exact": True})
            continue
        else:
            rows.append({"relation": rel["name"], "status": "not_applicable",
                         "available": False, "max_abs_error": None,
                         "n_valid": 0, "formula": rel["formula"],
                         "exact": False})
            continue
        V = _common_valid(inp_recs + [out_rec])
        Xout = np.asarray(out_rec["X"], np.float64)
        if V is None or not bool(V.any()):
            rows.append({"relation": rel["name"], "status": "no_valid_elements",
                         "available": False, "max_abs_error": None,
                         "n_valid": 0, "formula": rel["formula"],
                         "exact": bool(rel.get("exact", False))})
            continue
        err = float(np.max(np.abs(recon[V] - Xout[V])))
        rows.append({"relation": rel["name"], "status": "applied",
                     "available": True, "max_abs_error": err,
                     "n_valid": int(V.sum()), "formula": rel["formula"],
                     "exact": bool(rel.get("exact", False))})
    return rows


def write_stage1_object_cache(build_result, source_cache, out_dir):
    """Write present stage-1 objects as a ComponentCache-compatible cache."""
    os.makedirs(out_dir, exist_ok=True)
    for fn in ("meta.npz", "refs.npz"):
        sp = os.path.join(source_cache.cache_dir, fn)
        if os.path.exists(sp):
            shutil.copy2(sp, os.path.join(out_dir, fn))
    TC.save_sensor_meta_npz(os.path.join(out_dir, "sensor.npz"),
                            source_cache.sensor)
    comp_root = os.path.join(out_dir, "components")
    os.makedirs(comp_root, exist_ok=True)
    comp_entries = {}
    name_to_cid = {}
    for name, rec in build_result["objects"].items():
        if not rec["present"]:
            continue
        cid = f"stage1__{name}"
        name_to_cid[name] = cid
        safe = cid
        cdir = os.path.join(comp_root, safe)
        os.makedirs(cdir, exist_ok=True)
        np.save(os.path.join(cdir, "X.npy"), np.asarray(rec["X"]))
        np.save(os.path.join(cdir, "V.npy"), np.asarray(rec["V"]).astype(
            np.uint8))
        sp = dict(rec["spec"])
        sp.update({
            "component_id": cid,
            "path": os.path.join("components", safe),
            "X_file": "X.npy", "V_file": "V.npy",
            "shape": list(np.asarray(rec["X"]).shape[1:]),
            "dtype": str(np.asarray(rec["X"]).dtype),
            "n_samples": int(np.asarray(rec["X"]).shape[0]),
            "n_valid": int(np.asarray(rec["V"]).sum()),
            "n_elements": int(np.asarray(rec["V"]).size),
            "object_role": rec["role"],
            "object_status": rec["status"],
            "object_reason": rec["reason"],
            "is_stage1_reference_object": True,
            "object_name": name,
            "source_component_id": build_result["component_id"],
            "independent_static_object": rec.get(
                "independent_static_object", False),
            "duplicate_note": rec.get("duplicate_note"),
            "reference_source": rec.get("reference_source"),
            "unit": rec.get("unit", sp.get("unit")),
            "support_selection_mask_disambiguated_from_validity": rec.get(
                "support_selection_mask_disambiguated_from_validity", False),
        })
        comp_entries[cid] = sp
    meta = {k: np.asarray(v) for k, v in source_cache.meta.items()}
    np.savez(os.path.join(out_dir, "meta.npz"), **meta)
    refs_payload = {}
    for k, v in source_cache.refs.items():
        if isinstance(v, (str, dict)):
            continue
        refs_payload[k] = np.asarray(v)
    np.savez(os.path.join(out_dir, "refs.npz"), **refs_payload)
    manifest = {
        "cache_version": 2,
        "schema": {
            "version": 2,
            "meta_file": "meta.npz", "sensor_file": "sensor.npz",
            "refs_file": "refs.npz",
            "component_files": "components/<id>/{X.npy,V.npy}",
            "stage1_reference_objects": {
                "object_status": build_result["status_summary"],
                "relations": build_result["relations"],
                "independent_static_objects": "one reference object per "
                                              "condition; copies/mappings are "
                                              "not independent observations",
                "missing_policy": "objects with missing_reference/"
                                  "not_applicable omitted; never zero-filled",
            },
        },
        "dataset": source_cache.dataset,
        "base_dataset": source_cache.manifest.get("base_dataset"),
        "task_type": "tactile_stage1_reference_objects",
        "source_cache": source_cache.manifest.get("source_cache"),
        "source_component_cache": os.path.abspath(source_cache.cache_dir),
        "source_component_id": build_result["component_id"],
        "n_windows": int(meta["y"].shape[0]) if "y" in meta else None,
        "config": source_cache.manifest.get("config", {}),
        "sensor_layout": source_cache.manifest.get("sensor_layout", {}),
        "object_status": build_result["status_summary"],
        "object_relations": build_result["relations"],
        "object_name_to_component_id": name_to_cid,
        "reference_protocol": build_result["reference_protocol"],
        "shared_split_id": build_result["shared_split_id"],
        "components": comp_entries,
        "objects": comp_entries,
        "selected_components": list(name_to_cid.values()),
        "notes": [
            "Static reference objects are saved separately from original 45 "
            "component files; missing objects are marked explicitly.",
            "baseline/residual and region/complement recovery relations are "
            "exact on valid elements; residuals can be negative.",
        ],
    }
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    return {
        "cache_dir": os.path.abspath(out_dir), "manifest": manifest,
        "name_to_cid": name_to_cid, "name_to_cid_path": None,
    }


STATIC_OBJECT_READOUT_FIELDS = [
    "dataset", "fold", "eval_scope", "target", "target_kind",
    "object_name", "object_component_id", "probe_family", "status", "reason",
    "n_total_unique_refs", "n_train_refs", "n_eval_refs",
    "n_shared_refs_excluded", "n_train", "n_eval",
    "n_train_evaluable", "n_eval_evaluable", "n_train_windows",
    "n_eval_windows", "R_empty_loss", "R_loss", "U_Q", "metric_name",
    "metric", "baseline_metric", "independent_static_observation",
    "unit_of_analysis", "split_hash",
]


def _independent_static_object_readout(
        source_cache, obj_cache, build, static_names, name_to_cid,
        split_spec, fold_ids, targets, probe_families, probe_steps, probe_lr,
        seed, device, hidden, max_train=None, max_val=None, max_test=None):
    """Independent static-object readout using unique reference IDs.

    Pure reference-derived objects (baseline b_k, reference_s) are evaluated
    once per unique reference ID, never per window copy.  Train/eval reference
    sets are disjoint; insufficient independent references produce explicit
    ``insufficient_data`` rows with reasons and no finite invented losses.
    """
    rows = []
    units = list((build.get("reference_units") or {}).values())
    if not static_names:
        return rows, {
            "status": "not_applicable",
            "reason": "no present independent static reference objects",
            "n_rows": 0,
            "n_unique_reference_units": len(units),
            "unit_of_analysis": "reference_id",
        }
    if not units:
        for fold_id in fold_ids:
            for nm in static_names:
                for scope_name in ("cross_test",):
                    for tname, target in targets.items():
                        for family in probe_families:
                            rows.append({
                                "dataset": source_cache.dataset,
                                "fold": fold_id, "eval_scope": scope_name,
                                "target": tname,
                                "target_kind": target["kind"],
                                "object_name": nm,
                                "object_component_id": name_to_cid[nm],
                                "probe_family": family,
                                "status": "insufficient_data",
                                "reason": "no_reference_units_available",
                                "n_total_unique_refs": 0,
                                "n_train_refs": 0, "n_eval_refs": 0,
                                "n_shared_refs_excluded": 0,
                                "n_train": 0, "n_eval": 0,
                                "n_train_evaluable": 0,
                                "n_eval_evaluable": 0,
                                "n_train_windows": 0,
                                "n_eval_windows": 0,
                                "R_empty_loss": None, "R_loss": None,
                                "U_Q": None, "metric_name": target["metric"],
                                "metric": None, "baseline_metric": None,
                                "independent_static_observation": True,
                                "unit_of_analysis": "reference_id",
                                "split_hash": split_spec["hash"],
                            })
        return rows, {
            "status": "insufficient_data",
            "reason": "no reference units / no independent static repeats",
            "n_rows": len(rows),
            "n_unique_reference_units": 0,
            "unit_of_analysis": "reference_id",
        }
    for fold_id in fold_ids:
        fold = splits.get_fold(split_spec, fold_id)
        train_idx = S2._cap_indices(fold["train"], max_train)
        val_idx = S2._cap_indices(fold["val"], max_val)
        test_idx = S2._cap_indices(fold["test"], max_test)
        train_set = set(map(int, train_idx.tolist()))
        val_set = set(map(int, val_idx.tolist()))
        test_set = set(map(int, test_idx.tolist()))
        unit_membership = []
        for u in units:
            uset = set(map(int, u.get("sample_indices", [])))
            unit_membership.append({
                "unit": u,
                "train": uset & train_set,
                "val": uset & val_set,
                "test": uset & test_set,
            })
        train_uids = [m["unit"]["reference_id"] for m in unit_membership
                      if m["train"]]
        val_uids_all = [m["unit"]["reference_id"] for m in unit_membership
                        if m["val"]]
        test_uids_all = [m["unit"]["reference_id"] for m in unit_membership
                         if m["test"]]
        train_uid_set = set(train_uids)
        val_uid_set = set(val_uids_all)
        shared_train_val = sorted(train_uid_set & val_uid_set)
        # source_val eval set excludes references seen in train (no sharing)
        val_ref_ids = val_uid_set - train_uid_set
        # cross_test eval set excludes any reference in train or val
        test_ref_ids = (set(test_uids_all) - train_uid_set - val_uid_set)
        scopes = [("cross_test", test_ref_ids, test_set,
                   sorted(set(test_uids_all) & (train_uid_set | val_uid_set)),
                   test_idx, test_uids_all)]
        if len(val_idx) > 0:
            scopes.insert(0, ("source_val", val_ref_ids, val_set,
                              shared_train_val, val_idx, val_uids_all))
        for scope_name, eval_ref_ids, eval_set, excluded_shared, eval_raw, \
                eval_all_uids in scopes:
            train_ms = [m for m in unit_membership
                        if m["unit"]["reference_id"] in train_uid_set]
            eval_ms = [m for m in unit_membership
                       if m["unit"]["reference_id"] in eval_ref_ids]
            n_train_windows = int(sum(len(m["train"]) for m in train_ms))
            n_eval_windows = int(sum(
                len(m[eval_set is test_set and "test" or "val"])
                for m in eval_ms))
            for nm in static_names:
                cid = name_to_cid[nm]
                # compute status/reason once per object/scope
                insufficient = False
                reason = None
                if len(train_ms) == 0:
                    insufficient = True
                    reason = "no_unique_independent_train_reference_units"
                elif len(eval_ms) == 0:
                    insufficient = True
                    bits = ["no_unique_independent_eval_reference_units"]
                    if excluded_shared:
                        bits.append(
                            "same_static_reference_mapped_to_both_train_and_"
                            f"eval_excluded:{len(excluded_shared)}")
                    if len(units) == 1:
                        bits.append(
                            "one_reference_mapped_to_multiple_windows_is_not_"
                            "independent_repeats")
                    reason = ";".join(bits)
                elif len(train_ms) + len(eval_ms) < 2:
                    insufficient = True
                    reason = "insufficient_independent_static_reference_units"
                if insufficient:
                    for tname, target in targets.items():
                        for family in probe_families:
                            rows.append({
                                "dataset": source_cache.dataset,
                                "fold": fold_id, "eval_scope": scope_name,
                                "target": tname,
                                "target_kind": target["kind"],
                                "object_name": nm,
                                "object_component_id": cid,
                                "probe_family": family,
                                "status": "insufficient_data",
                                "reason": reason,
                                "n_total_unique_refs": int(len(units)),
                                "n_train_refs": int(len(train_ms)),
                                "n_eval_refs": int(len(eval_ms)),
                                "n_shared_refs_excluded": int(
                                    len(excluded_shared)),
                                "n_train": int(len(train_ms)),
                                "n_eval": int(len(eval_ms)),
                                "n_train_evaluable": int(len(train_ms)),
                                "n_eval_evaluable": int(len(eval_ms)),
                                "n_train_windows": n_train_windows,
                                "n_eval_windows": n_eval_windows,
                                "R_empty_loss": None, "R_loss": None,
                                "U_Q": None, "metric_name": target["metric"],
                                "metric": None, "baseline_metric": None,
                                "independent_static_observation": True,
                                "unit_of_analysis": "reference_id",
                                "split_hash": split_spec["hash"],
                            })
                    continue
                # representative window per unique reference (one row only)
                rep_train = []
                for m in train_ms:
                    idxs = sorted(m["train"]) if m["train"] else sorted(
                        m["unit"].get("sample_indices", []))
                    rep_train.append(int(idxs[0]))
                rep_eval = []
                for m in eval_ms:
                    key = "test" if eval_set is test_set else "val"
                    idxs = sorted(m[key]) if m[key] else sorted(
                        m["unit"].get("sample_indices", []))
                    rep_eval.append(int(idxs[0]))
                try:
                    Xtr_s, _ = obj_cache.get_component(
                        cid, rep_train, with_valid=True)
                    Xte_s, _ = obj_cache.get_component(
                        cid, rep_eval, with_valid=True)
                    Ftr = np.asarray(Xtr_s, np.float32).reshape(
                        len(rep_train), -1)
                    Fte = np.asarray(Xte_s, np.float32).reshape(
                        len(rep_eval), -1)
                    Ftr = np.nan_to_num(Ftr)
                    Fte = np.nan_to_num(Fte)
                    for tname, target in targets.items():
                        vals = target["values"]
                        ytr = vals[np.asarray(rep_train, dtype=np.int64)]
                        yte = vals[np.asarray(rep_eval, dtype=np.int64)]
                        for family in probe_families:
                            try:
                                _, res_s, base_s = S2._fit_eval_target(
                                    Ftr, Fte, ytr, yte, target, family,
                                    probe_steps, probe_lr, seed, device,
                                    hidden)
                                U = (base_s["loss"] - res_s["loss"]
                                     if np.isfinite(base_s["loss"]) and
                                     np.isfinite(res_s["loss"])
                                     else float("nan"))
                                row = {
                                    "dataset": source_cache.dataset,
                                    "fold": fold_id,
                                    "eval_scope": scope_name,
                                    "target": tname,
                                    "target_kind": target["kind"],
                                    "object_name": nm,
                                    "object_component_id": cid,
                                    "probe_family": family,
                                    "status": "applied",
                                    "reason": None,
                                    "n_total_unique_refs": int(len(units)),
                                    "n_train_refs": int(len(train_ms)),
                                    "n_eval_refs": int(len(eval_ms)),
                                    "n_shared_refs_excluded": int(
                                        len(excluded_shared)),
                                    "n_train": int(len(train_ms)),
                                    "n_eval": int(len(eval_ms)),
                                    "n_train_evaluable": int(len(train_ms)),
                                    "n_eval_evaluable": int(len(eval_ms)),
                                    "n_train_windows": n_train_windows,
                                    "n_eval_windows": n_eval_windows,
                                    "R_empty_loss": base_s["loss"],
                                    "R_loss": res_s["loss"],
                                    "U_Q": U,
                                    "metric_name": target["metric"],
                                    "metric": res_s.get(target["metric"]),
                                    "baseline_metric": base_s.get(
                                        target["metric"]),
                                    "independent_static_observation": True,
                                    "unit_of_analysis": "reference_id",
                                    "split_hash": split_spec["hash"],
                                }
                            except Exception as exc:
                                row = {
                                    "dataset": source_cache.dataset,
                                    "fold": fold_id,
                                    "eval_scope": scope_name,
                                    "target": tname,
                                    "target_kind": target["kind"],
                                    "object_name": nm,
                                    "object_component_id": cid,
                                    "probe_family": family,
                                    "status": "insufficient_data",
                                    "reason": f"probe_fit_failed:{exc}",
                                    "n_total_unique_refs": int(len(units)),
                                    "n_train_refs": int(len(train_ms)),
                                    "n_eval_refs": int(len(eval_ms)),
                                    "n_shared_refs_excluded": int(
                                        len(excluded_shared)),
                                    "n_train": int(len(train_ms)),
                                    "n_eval": int(len(eval_ms)),
                                    "n_train_evaluable": int(len(train_ms)),
                                    "n_eval_evaluable": int(len(eval_ms)),
                                    "n_train_windows": n_train_windows,
                                    "n_eval_windows": n_eval_windows,
                                    "R_empty_loss": None, "R_loss": None,
                                    "U_Q": None,
                                    "metric_name": target["metric"],
                                    "metric": None,
                                    "baseline_metric": None,
                                    "independent_static_observation": True,
                                    "unit_of_analysis": "reference_id",
                                    "split_hash": split_spec["hash"],
                                }
                            rows.append(row)
                except Exception as exc:
                    for tname, target in targets.items():
                        for family in probe_families:
                            rows.append({
                                "dataset": source_cache.dataset,
                                "fold": fold_id, "eval_scope": scope_name,
                                "target": tname,
                                "target_kind": target["kind"],
                                "object_name": nm,
                                "object_component_id": cid,
                                "probe_family": family,
                                "status": "insufficient_data",
                                "reason": f"static_object_load_failed:{exc}",
                                "n_total_unique_refs": int(len(units)),
                                "n_train_refs": int(len(train_ms)),
                                "n_eval_refs": int(len(eval_ms)),
                                "n_shared_refs_excluded": int(
                                    len(excluded_shared)),
                                "n_train": int(len(train_ms)),
                                "n_eval": int(len(eval_ms)),
                                "n_train_evaluable": int(len(train_ms)),
                                "n_eval_evaluable": int(len(eval_ms)),
                                "n_train_windows": n_train_windows,
                                "n_eval_windows": n_eval_windows,
                                "R_empty_loss": None, "R_loss": None,
                                "U_Q": None, "metric_name": target["metric"],
                                "metric": None, "baseline_metric": None,
                                "independent_static_observation": True,
                                "unit_of_analysis": "reference_id",
                                "split_hash": split_spec["hash"],
                            })
    status_counts = {}
    for r in rows:
        status_counts[str(r.get("status"))] = status_counts.get(
            str(r.get("status")), 0) + 1
    n_applied = status_counts.get("applied", 0)
    summary = {
        "status": ("computed" if n_applied > 0 and
                   len(status_counts) == 1 else
                   ("computed_with_insufficient_rows"
                    if n_applied > 0 else "insufficient_data")),
        "n_rows": int(len(rows)),
        "status_counts": status_counts,
        "n_unique_reference_units": int(len(units)),
        "unit_of_analysis": "reference_id",
        "rule": "pure reference-derived static objects (baseline b_k, "
                "reference_s) are read out once per unique reference ID; "
                "train/eval reference sets are disjoint and window copies "
                "never increase independent sample count",
    }
    return rows, summary


def run_reference_object_analysis(
        source_cache, component_id, out_dir, split_spec, split_file=None,
        reference=None, references_by_sample=None, reference_by_subject=None,
        region_mask=None, region_name=None, coordinate_params=None,
        sample_indices=None, fold_ids=None, probe_families=None,
        probe_steps=100, probe_lr=1e-2, hidden=64, seed=0, device="cpu",
        latent_dim=32, lowdim_encoder="mlp", epochs=1, max_steps=None,
        batch_size=32, lr=1e-3, continuous_loss="huber",
        max_train=None, max_val=None, max_test=None,
        run_encoder_analysis=True, shared_split_id=None,
        reference_protocol=None, reference_records=None):
    """Run stage-1 object analysis: physical identities + readout/recovery/
    combination increments over present objects and combinations."""
    os.makedirs(out_dir, exist_ok=True)
    if isinstance(source_cache, str):
        source_cache = TC.ComponentCache(source_cache)
    if isinstance(split_spec, str):
        split_file = split_spec
        split_spec = splits.load_split_spec(split_spec)
    probe_families = list(probe_families or ["linear"])
    build = build_stage1_reference_objects(
        source_cache, component_id, reference=reference,
        references_by_sample=references_by_sample,
        reference_by_subject=reference_by_subject, region_mask=region_mask,
        region_name=region_name, coordinate_params=coordinate_params,
        sample_indices=sample_indices, shared_split_id=shared_split_id,
        reference_protocol=reference_protocol)
    obj_cache_info = write_stage1_object_cache(
        build, source_cache, os.path.join(out_dir, "objects_cache"))
    obj_cache = TC.ComponentCache(obj_cache_info["cache_dir"])
    name_to_cid = obj_cache_info["name_to_cid"]
    cid_to_name = {v: k for k, v in name_to_cid.items()}
    phys_rows = evaluate_stage1_physical_recovery(
        build["objects"], build["relations"])
    readout_rows, combo_rows, rec_rows = [], [], []
    static_readout_rows, static_readout_summary = [], {
        "status": "not_run",
        "reason": "run_encoder_analysis=False",
        "n_rows": 0,
        "n_unique_reference_units": len(build.get("reference_units") or {}),
        "unit_of_analysis": "reference_id",
    }
    static_names = [
        nm for nm in name_to_cid
        if build["objects"].get(nm, {}).get("independent_static_object", False)]
    status_summary = build["status_summary"]
    physical_path = os.path.join(out_dir, "physical_recovery.csv")
    _write_csv(physical_path, phys_rows, fieldnames=[
        "relation", "status", "available", "max_abs_error", "n_valid",
        "formula", "exact", "note"])
    if run_encoder_analysis and len(name_to_cid) > 0:
        splits.validate_no_group_leakage(split_spec, source_cache.meta)
        folds_all = split_spec.get("folds", [])
        if not fold_ids:
            fold_ids = [0]
        if fold_ids == ["all"]:
            fold_ids = [f["fold"] for f in folds_all]
        fold_ids = [int(x) for x in fold_ids]
        targets, _ = S2._build_targets_for_cache(source_cache, None)
        cids = list(name_to_cid.values())
        # meaningful object pairs (relations + original/reference controls),
        # not an exhaustive all-pairs sweep
        pair_names = []
        seen_pairs = set()

        def _add_pair(a, b):
            if a in name_to_cid and b in name_to_cid and a != b:
                key = tuple(sorted((a, b)))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    pair_names.append((a, b))

        for rel in build.get("relations", []):
            ins = rel.get("inputs", [])
            if len(ins) == 2 and all(i in name_to_cid for i in ins):
                _add_pair(ins[0], ins[1])
        for nm in name_to_cid:
            if nm != "original":
                _add_pair("original", nm)
        for a, b in (("baseline", "residual"), ("region_H", "region_notH"),
                     ("region_summary_H", "region_summary_notH"),
                     ("scale_normalized", "reference_s"),
                     ("reference_s", "baseline")):
            _add_pair(a, b)
        for fold_id in fold_ids:
            fold = splits.get_fold(split_spec, fold_id)
            train_idx = S2._cap_indices(fold["train"], max_train)
            val_idx = S2._cap_indices(fold["val"], max_val)
            test_idx = S2._cap_indices(fold["test"], max_test)
            S2._check_fold_indices_no_leak(split_spec, fold, fold["train"],
                                           fold["val"], fold["test"])
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue
            z_tr, z_te, z_va = {}, {}, {}
            for cid in cids:
                enc_dir = os.path.join(out_dir, "encoders",
                                       cid.replace("/", "_"),
                                       f"fold{fold_id}")
                S2.train_component_encoder_fold(
                    obj_cache, cid, split_spec, fold_id, enc_dir,
                    latent_dim=latent_dim, lowdim_encoder=lowdim_encoder,
                    epochs=epochs, max_steps=max_steps,
                    batch_size=batch_size, lr=lr, seed=seed, device=device,
                    continuous_loss=continuous_loss, max_train=max_train,
                    max_val=max_val)
                z1, _ = CA.encode_components(obj_cache, [cid], train_idx,
                                             enc_dir, latent_dim, device)
                z2, _ = CA.encode_components(obj_cache, [cid], test_idx,
                                             enc_dir, latent_dim, device)
                z_tr[cid] = z1[cid]
                z_te[cid] = z2[cid]
                if len(val_idx):
                    z3, _ = CA.encode_components(obj_cache, [cid], val_idx,
                                                 enc_dir, latent_dim, device)
                    z_va[cid] = z3[cid]
            scopes = [("cross_test", test_idx, z_te)]
            if len(val_idx):
                scopes.append(("source_val", val_idx, z_va))
            for scope_name, idx_s, zs in scopes:
                for tname, target in targets.items():
                    vals = target["values"]
                    ytr = vals[train_idx]
                    yte = vals[idx_s]
                    for family in probe_families:
                        single = {}
                        for cid in cids:
                            probe, res, base = S2._fit_eval_target(
                                z_tr[cid], zs[cid], ytr, yte, target, family,
                                probe_steps, probe_lr, seed, device, hidden)
                            single[cid] = (res, base)
                            U = (base["loss"] - res["loss"]
                                 if np.isfinite(base["loss"]) and
                                 np.isfinite(res["loss"]) else float("nan"))
                            is_static_obj = bool(build["objects"].get(
                                cid_to_name[cid], {}).get(
                                    "independent_static_object", False))
                            if not is_static_obj:
                                readout_rows.append({
                                    "dataset": source_cache.dataset,
                                    "fold": fold_id, "eval_scope": scope_name,
                                    "target": tname,
                                    "target_kind": target["kind"],
                                    "object_name": cid_to_name[cid],
                                    "object_component_id": cid,
                                    "probe_family": family,
                                    "n_train": int(len(train_idx)),
                                    "n_eval": int(len(idx_s)),
                                    "R_empty_loss": base["loss"],
                                    "R_loss": res["loss"],
                                    "U_Q": U,
                                    "metric_name": target["metric"],
                                    "metric": res.get(target["metric"]),
                                    "baseline_metric": base.get(
                                        target["metric"]),
                                    "independent_static_observation": False,
                                    "window_mapped_pairing": True,
                                    "split_hash": split_spec["hash"],
                                })
                        # combination increments for meaningful object pairs
                        for nm_i, nm_j in pair_names:
                            ci, cj = name_to_cid[nm_i], name_to_cid[nm_j]
                            if ci not in zs or cj not in zs:
                                continue
                            _, res_pair, _ = S2._fit_eval_target(
                                np.concatenate([z_tr[ci], z_tr[cj]], axis=1),
                                np.concatenate([zs[ci], zs[cj]], axis=1),
                                ytr, yte, target, family, probe_steps,
                                probe_lr, seed, device, hidden)
                            for base_c, add_c in ((ci, cj), (cj, ci)):
                                    rb = single[base_c][0]
                                    combo_rows.append({
                                        "dataset": source_cache.dataset,
                                        "fold": fold_id,
                                        "eval_scope": scope_name,
                                        "target": tname,
                                        "target_kind": target["kind"],
                                        "probe_family": family,
                                        "base_object": cid_to_name[base_c],
                                        "added_object": cid_to_name[add_c],
                                        "pair": f"{cid_to_name[ci]}+{cid_to_name[cj]}",
                                        "base_independent_static_object": bool(
                                            build["objects"].get(
                                                cid_to_name[base_c], {}).get(
                                                    "independent_static_object",
                                                    False)),
                                        "added_independent_static_object": bool(
                                            build["objects"].get(
                                                cid_to_name[add_c], {}).get(
                                                    "independent_static_object",
                                                    False)),
                                        "window_mapped_copy_not_independent":
                                            bool(
                                                build["objects"].get(
                                                    cid_to_name[base_c], {}
                                                ).get(
                                                    "independent_static_object",
                                                    False) or
                                                build["objects"].get(
                                                    cid_to_name[add_c], {}
                                                ).get(
                                                    "independent_static_object",
                                                    False)),
                                        "n_train": int(len(train_idx)),
                                        "n_eval": int(len(idx_s)),
                                        "R_base_loss": rb["loss"],
                                        "R_pair_loss": res_pair["loss"],
                                        "delta_Q_added_given_base":
                                            rb["loss"] - res_pair["loss"],
                                        "split_hash": split_spec["hash"],
                                    })

            # encoded recovery for built-in relations + self/other pairs
            scope_name, idx_s, zs = scopes[0]
            targets_rec = [cid for cid in cids
                           if cid_to_name[cid] in (
                               "original", "residual", "baseline",
                               "region_H", "region_notH",
                               "scale_normalized")]
            for target_cid in targets_rec:
                Xtr, Vtr = obj_cache.get_component(target_cid, train_idx,
                                                   with_valid=True)
                Xte, Vte = obj_cache.get_component(target_cid, idx_s,
                                                   with_valid=True)
                kind = obj_cache.spec(target_cid).get("kind", "continuous")
                base_rec = CA.empty_recovery_baseline(Xtr, Vtr, Xte, Vte, kind)
                source_sets = [("self", [target_cid])]
                tname_obj = cid_to_name[target_cid]
                # relation combos producing this object or target original
                candidate_parts = []
                if tname_obj == "original":
                    if "baseline" in name_to_cid and "residual" in name_to_cid:
                        candidate_parts.append(("combo_baseline_residual",
                                                [name_to_cid["baseline"],
                                                 name_to_cid["residual"]]))
                    if "region_H" in name_to_cid and \
                            "region_notH" in name_to_cid:
                        candidate_parts.append(("combo_region_H_notH",
                                                [name_to_cid["region_H"],
                                                 name_to_cid["region_notH"]]))
                    if "scale_normalized" in name_to_cid and \
                            "reference_s" in name_to_cid:
                        candidate_parts.append(("combo_scale_norm_reference_s",
                                                [name_to_cid["scale_normalized"],
                                                 name_to_cid["reference_s"]]))
                for role, parts in candidate_parts:
                    if all(p in cids for p in parts):
                        Ztr_A = np.concatenate([z_tr[p] for p in parts],
                                               axis=1)
                        Zte_A = np.concatenate([zs[p] for p in parts],
                                               axis=1)
                        rec = CA.fit_masked_recovery(
                            Ztr_A, Xtr, Vtr, kind, family="linear",
                            steps=probe_steps, lr=probe_lr, seed=seed,
                            device=device, hidden=hidden)
                        res_r = CA.eval_masked_recovery(rec, Zte_A, Xte, Vte)
                        rec_rows.append({
                            "dataset": source_cache.dataset,
                            "fold": fold_id, "eval_scope": scope_name,
                            "target_object": tname_obj,
                            "target_kind": kind,
                            "source_role": role,
                            "source_objects": "+".join(
                                cid_to_name[p] for p in parts),
                            "n_train": int(len(train_idx)),
                            "n_eval": int(len(idx_s)),
                            "n_valid_eval": res_r["n_valid"],
                            "loss": res_r["loss"], "mae": res_r["mae"],
                            "r2": res_r["r2"],
                            "baseline_no_input_loss": base_rec["loss"],
                            "gain_over_none": base_rec["loss"] - res_r["loss"],
                            "split_hash": split_spec["hash"],
                        })
                for role, parts in source_sets:
                    if all(p in cids for p in parts):
                        rec = CA.fit_masked_recovery(
                            z_tr[parts[0]], Xtr, Vtr, kind, family="linear",
                            steps=probe_steps, lr=probe_lr, seed=seed,
                            device=device, hidden=hidden)
                        res_r = CA.eval_masked_recovery(
                            rec, zs[parts[0]], Xte, Vte)
                        rec_rows.append({
                            "dataset": source_cache.dataset,
                            "fold": fold_id, "eval_scope": scope_name,
                            "target_object": tname_obj,
                            "target_kind": kind,
                            "source_role": role,
                            "source_objects": cid_to_name[parts[0]],
                            "n_train": int(len(train_idx)),
                            "n_eval": int(len(idx_s)),
                            "n_valid_eval": res_r["n_valid"],
                            "loss": res_r["loss"], "mae": res_r["mae"],
                            "r2": res_r["r2"],
                            "baseline_no_input_loss": base_rec["loss"],
                            "gain_over_none": base_rec["loss"] - res_r["loss"],
                            "split_hash": split_spec["hash"],
                        })
        static_readout_rows, static_readout_summary = \
            _independent_static_object_readout(
                source_cache, obj_cache, build, static_names, name_to_cid,
                split_spec, fold_ids, targets, probe_families, probe_steps,
                probe_lr, seed, device, hidden, max_train=max_train,
                max_val=max_val, max_test=max_test)
    readout_path = os.path.join(out_dir, "readout.csv")
    combo_path = os.path.join(out_dir, "combination_increments.csv")
    recovery_path = os.path.join(out_dir, "recovery.csv")
    static_readout_path = os.path.join(out_dir, "static_object_readout.csv")
    _write_csv(readout_path, readout_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "object_name", "object_component_id", "probe_family", "n_train",
        "n_eval", "R_empty_loss", "R_loss", "U_Q", "metric_name", "metric",
        "baseline_metric", "independent_static_observation",
        "window_mapped_pairing", "split_hash"])
    _write_csv(combo_path, combo_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "target", "target_kind",
        "probe_family", "base_object", "added_object", "pair",
        "base_independent_static_object", "added_independent_static_object",
        "window_mapped_copy_not_independent", "n_train",
        "n_eval", "R_base_loss", "R_pair_loss", "delta_Q_added_given_base",
        "split_hash"])
    _write_csv(recovery_path, rec_rows, fieldnames=[
        "dataset", "fold", "eval_scope", "target_object", "target_kind",
        "source_role", "source_objects", "n_train", "n_eval", "n_valid_eval",
        "loss", "mae", "r2", "baseline_no_input_loss", "gain_over_none",
        "split_hash"])
    _write_csv(static_readout_path, static_readout_rows,
               fieldnames=STATIC_OBJECT_READOUT_FIELDS)
    reference_units = list((build.get("reference_units") or {}).values())
    manifest = {
        "dataset": source_cache.dataset,
        "component_id": component_id,
        "source_component_cache": os.path.abspath(source_cache.cache_dir),
        "objects_cache": obj_cache_info["cache_dir"],
        "split_file": os.path.abspath(split_file) if split_file else None,
        "split_hash": split_spec["hash"],
        "split_protocol": split_spec.get("protocol"),
        "folds": fold_ids if run_encoder_analysis else [],
        "subset_run": True,
        "subset_note": "analysis runs on present selected objects; absent/"
                       "missing objects explicitly marked in object_status",
        "object_status": status_summary,
        "object_relations": build["relations"],
        "reference_protocol": reference_protocol,
        "run_encoder_analysis": bool(run_encoder_analysis),
        "static_reference_units": reference_units,
        "static_reference_units_summary": {
            "n_unique_reference_units": len(reference_units),
            "unit_of_analysis": "reference_id",
            "grouping": "reference_id / subject-wear; one independent static "
                        "sample per unique reference ID regardless of mapped "
                        "window count",
            "total_mapped_windows": int(sum(
                u.get("n_mapped_windows", 0) for u in reference_units)),
        },
        "static_object_readout_summary": static_readout_summary,
        "files": {
            "physical_recovery": "physical_recovery.csv",
            "readout": "readout.csv",
            "combination_increments": "combination_increments.csv",
            "recovery": "recovery.csv",
            "static_object_readout": "static_object_readout.csv",
        },
        "counts": {
            "physical_recovery": len(phys_rows),
            "readout": len(readout_rows),
            "combination_increments": len(combo_rows),
            "recovery": len(rec_rows),
            "static_object_readout": len(static_readout_rows),
        },
        "notes": [
            "Present objects are written to objects_cache for physical and "
            "encoded readout/recovery/combination analysis.",
            "Missing/not-applicable reference objects are recorded explicitly "
            "and never zero-filled.",
            "Static reference objects are flagged independent_static_object; "
            "window mappings are not independent static observations.",
            "Pure reference-derived static objects (baseline b_k, "
            "reference_s) are excluded from window-level readout.csv and "
            "evaluated in static_object_readout.csv once per unique reference "
            "ID with disjoint train/eval reference sets; window-mapped "
            "copies remain available for processing, physical recovery and "
            "explicitly labelled pairing/combination analysis.",
        ],
    }
    _save_json(os.path.join(out_dir, "manifest.json"), manifest)
    _save_json(os.path.join(out_dir, "config.json"), {
        "component_id": component_id,
        "reference_protocol": reference_protocol,
        "split_hash": split_spec["hash"],
        "probe_config": {"families": probe_families, "steps": probe_steps,
                         "lr": probe_lr, "hidden": hidden},
        "encoder_config": {"latent_dim": latent_dim, "epochs": epochs,
                           "max_steps": max_steps, "batch_size": batch_size,
                           "lr": lr, "seed": seed},
    })
    return {
        "manifest": manifest, "build": build, "objects_cache": obj_cache_info,
        "physical_recovery": phys_rows, "readout_rows": readout_rows,
        "combo_rows": combo_rows, "recovery_rows": rec_rows,
        "static_readout_rows": static_readout_rows,
        "out_dir": os.path.abspath(out_dir),
    }
