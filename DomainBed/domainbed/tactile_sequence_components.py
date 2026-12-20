"""Representative physical components and treatments on complete native sequences.

Order enforced by the revised protocol:

  complete native sequence -> physical operators on the true native time axis
  -> optional treatment on the native object -> length adaptation to fixed T
  (same rule as the full field) -> shared instance support / splits.

Physical identities are checked on the native layer.  Continuous fields and
curves use the FFT fixed-T length adapter; binary contact/validity masks use
nearest native time samples (never FFT); static fields and low-dimensional
quantities / event times are not expanded to T synthetic points and stay on
the native time axis.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_physics as TC
from domainbed import tactile_sequence_treatments as TT

# Representative set covering the five physical groups and all output
# structure types (spatiotemporal continuous, time curve continuous, binary
# spatiotemporal, static field, low-dimensional native-time event quantity).
REPRESENTATIVE_COMPONENTS = [
    "field.full",
    "load.total",
    "load.region",
    "mask.contact",
    "area.contact",
    "dist.relative",
    "dist.cop",
    "bilateral.sum",
    "bilateral.diff",
    "bilateral.asymmetry",
    "field.mean",
    "field.integral",
    "time.contact_duration_foot",
    "time.contact_duration_map",
    "time.first_contact",
]

BINARY_COMPONENT_IDS = {"mask.contact", "validity.mask"}
EVENT_NATIVE_COMPONENT_IDS = {
    "time.first_contact", "time.last_contact", "time.peak_time",
    "time.peak_time_foot", "time.contact_duration_foot",
    "time.contact_duration_map", "time.post_contact_peak_region",
    "time.region_load_diff", "bilateral.event_diff",
}


def component_adaptation_policy(component_id: str, spec: dict) -> str:
    kind = str(spec.get("kind", "continuous"))
    out_cfg = str(spec.get("output_config", ""))
    if kind == "binary" or component_id in BINARY_COMPONENT_IDS:
        return "binary_nearest_native"
    if out_cfg in ("static_field", "low_dim"):
        return "static_or_lowdim_no_temporal_expansion"
    if kind == "event_time" or component_id in EVENT_NATIVE_COMPONENT_IDS:
        return "event_native_time_axis"
    if out_cfg in ("time_curve", "spatiotemporal_field"):
        return "continuous_fft_resample"
    raise ValueError(
        f"Unsupported component adaptation policy for {component_id}: "
        f"kind={kind}, output_config={out_cfg}")


def build_sensor_for_sequence(dataset: str, record: dict, loaded: dict,
                              config: dict | None = None,
                              project_root: str | None = None) -> dict:
    """Resolve the existing sensor-layout metadata for one native instance."""
    project_root = project_root or SD.DEFAULT_PROJECT_ROOT
    config = config or TC.load_component_config()
    nm = loaded["meta"]
    if dataset == "TactileUnderPressureAction":
        sm_meta = nm.get("source_metadata") or {}
        size = sm_meta.get("insole_size")
        weight = sm_meta.get("weight_kg")
        if size is None:
            raise ValueError(
                f"{record.get('instance_id')}: missing insole_size metadata; "
                f"cannot resolve per-sample cell area")
        sm = {
            "insole_size": np.asarray([int(size)], dtype=np.int64),
            "weight_kg": np.asarray(
                [np.nan if weight is None else float(weight)],
                dtype=np.float32),
            "sample_indices_applied": True,
            "selected_indices": None,
        }
        sensor = TC.get_sensor_meta(dataset, config, project_root,
                                    sample_metadata=sm)
        ca = np.asarray(sensor["cell_area"], dtype=np.float32)
        if ca.ndim == 4:
            ca = ca[0]
        ca_ref = np.asarray(loaded.get("cell_areas_cm2"),
                            dtype=np.float32).reshape(16)
        if ca.shape != (2, 1, 16):
            raise ValueError(f"{dataset}: unexpected sensor cell_area shape "
                             f"{ca.shape}")
        ca_ref2 = np.broadcast_to(ca_ref.reshape(1, 1, 16), (2, 1, 16))
        if not np.allclose(ca, ca_ref2, rtol=1e-5, atol=1e-6):
            raise ValueError(
                f"{record.get('instance_id')}: sensor cell_area disagrees "
                f"with native processed cell_areas")
    else:
        sensor = TC.get_sensor_meta(dataset, config, project_root)
    sensor["hz"] = float(nm["native_hz"])
    return sensor


def compute_native_components(loaded: dict, component_ids=None, *,
                              dataset: str | None = None,
                              config: dict | None = None,
                              project_root: str | None = None,
                              include_refs: bool = True):
    """Compute selected physical components on the complete native instance.

    The raw sensor input expected by ``ComponentContext`` is used (e.g.
    UnderPressure pressure in N/cm^2 with per-subject cell_area to obtain
    field load in N).  Returns ``(components, context, sensor, refs)``.
    """
    rec = loaded["record"]
    ds = dataset or rec.get("dataset") or loaded.get("dataset")
    project_root = project_root or SD.DEFAULT_PROJECT_ROOT
    config = config or TC.load_component_config()
    sensor = build_sensor_for_sequence(ds, rec, loaded, config=config,
                                       project_root=project_root)
    nm = loaded["meta"]
    ids = list(component_ids) if component_ids is not None else list(
        REPRESENTATIVE_COMPONENTS)
    raw = loaded.get("raw_input", loaded["X"])
    V = np.asarray(loaded["V"], dtype=bool)
    # Invalid entries are passed as NaN so the existing operator context marks
    # them invalid rather than treating a stored 0 as a real observation.
    raw_in = np.where(V, np.asarray(raw, dtype=np.float32),
                      np.nan).astype(np.float32)[None]
    comps, refs = TC.compute_components(
        raw_in, sensor, config=config, component_ids=ids,
        include_refs=include_refs)
    comp_cfg = dict(config.get("component_config", {}))
    comp_cfg["hz"] = float(nm["native_hz"])
    ctx = TC.ComponentContext(raw_in, sensor, comp_cfg)
    sensor["time_axis"] = "native"
    # Verify canonical field consistency when present
    if "field.full" in comps and "field.full" in ids:
        full = comps["field.full"]["X"]
        F_loaded = loaded["X"][None]
        diff = np.max(np.abs(
            np.where(comps["field.full"]["V"], full, 0.0) -
            np.where(V[None], F_loaded, 0.0)))
        sensor["field_full_vs_native_loader_max_abs_diff"] = float(diff)
    for cid, item in comps.items():
        meta = item.setdefault("meta", {})
        meta["native_time_axis"] = "native"
        meta["native_hz"] = float(nm["native_hz"])
        meta["N_native"] = int(nm["N_native"])
        meta["native_start"] = float(nm["native_start"])
        meta["duration_support_sec"] = float(nm["duration_support_sec"])
        meta["defined_on"] = "native_time_axis"
        meta["shared_time_mapping_id"] = f"{rec['instance_id']}:native"
        meta["adaptation_policy"] = component_adaptation_policy(
            cid, item["spec"])
    return comps, ctx, sensor, refs


def _invalid_legacy_reference(status, reason, shape=None):
    """Explicit non-throwing invalid/missing legacy reference record."""
    ref = {
        "B": None,
        "V_B": None,
        "valid": False,
        "status": status,
        "reason": reason,
        "s": None,
        "reference_protocol": "in_sample_full_instance_mean_control",
        "independent_of_instance": False,
        "is_formal_independent_static_reference": False,
        "note": (
            f"legacy sample-internal temporal-mean control unavailable "
            f"({status}): {reason}; no zero/mean reference fabricated"),
    }
    info = {
        "reference_protocol": "in_sample_full_instance_mean_control",
        "independent_of_instance": False,
        "is_formal_independent_static_reference": False,
        "status": status,
        "valid": False,
        "missing_reason": reason,
        "reason": reason,
        "s": None,
        "B_shape": list(shape) if shape is not None else None,
        "note": ref["note"],
    }
    return ref, info


def make_in_sample_reference_control(field_F: np.ndarray, V: np.ndarray):
    """Sample-internal temporal-mean reference control (legacy smoke helper).

    Computes the temporal mean over valid observations only.  Invalid /
    non-finite observations are excluded instead of raising; zero-amplitude,
    empty-validity or malformed inputs return an explicit missing/invalid
    record with ``B=None`` and ``s=None`` (no fabricated reference).  This
    legacy whole-instance mean helper is not used by the formal component
    experiment entry, which reads the selected 0.2 s bilateral-support
    relative quasi-static reference instead.
    """
    F = np.asarray(field_F, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if F.ndim == 4:
        F = F[None]
        if V.ndim == 3:
            V = V[None]
    if F.ndim != 5 or F.shape[2] != 2:
        return _invalid_legacy_reference(
            "invalid_reference",
            f"field_F must be [N,T,2,H,W] or [T,2,H,W], got {F.shape}",
            shape=None)
    if V.ndim == 4:
        V = V[None]
    if V.shape != F.shape:
        return _invalid_legacy_reference(
            "invalid_reference",
            f"validity shape {V.shape} != field shape {F.shape}",
            shape=F.shape[2:])
    if F.shape[0] != 1:
        return _invalid_legacy_reference(
            "invalid_reference",
            f"single complete instance expected (N=1), got N={F.shape[0]}",
            shape=F.shape[2:])
    if F.size == 0 or F.shape[1] == 0:
        return _invalid_legacy_reference(
            "missing_reference", "empty field/time axis",
            shape=F.shape[2:])
    finite = np.isfinite(F)
    obs_valid = V & finite
    valid_count = obs_valid.sum(axis=1)[0]  # (2,H,W)
    V_B = valid_count > 0
    if not bool(V_B.any()):
        return _invalid_legacy_reference(
            "missing_reference",
            "no valid finite observation available for the reference field",
            shape=F.shape[2:])
    sum_F = np.where(obs_valid, F, 0.0).sum(axis=1)[0]
    B = np.zeros(F.shape[2:], dtype=np.float64)
    B[V_B] = sum_F[V_B] / valid_count[V_B]
    # Any cell without valid observations is stored as 0 only for array
    # storage and is explicitly marked V_B=False (never treated as observed).
    B = np.where(V_B, B, 0.0)
    if not bool(np.isfinite(B).all()):
        return _invalid_legacy_reference(
            "invalid_reference", "computed reference field is non-finite",
            shape=F.shape[2:])
    s = float(B.sum())
    if not np.isfinite(s) or s <= 0:
        return _invalid_legacy_reference(
            "invalid_reference",
            f"non-positive or non-finite reference amplitude s={s}",
            shape=F.shape[2:])
    valid_fraction = float(obs_valid.mean())
    partial_validity = not bool(obs_valid.all())
    note = (
        "sample-internal temporal-mean reference control for smoke/wiring "
        "only; not an independent non-overlapping calibration reference and "
        "not used for scientific conclusions" +
        ("; computed over valid observations only (partial validity)"
         if partial_validity else ""))
    ref = {
        "B": B.astype(np.float32),
        "V_B": V_B.astype(bool),
        "valid": True,
        "status": "partial_valid_reference" if partial_validity
        else "available",
        "s": s,
        "reference_protocol": "in_sample_full_instance_mean_control",
        "independent_of_instance": False,
        "is_formal_independent_static_reference": False,
        "valid_fraction": valid_fraction,
        "partial_validity": bool(partial_validity),
        "note": note,
    }
    return ref, {
        "reference_protocol": "in_sample_full_instance_mean_control",
        "independent_of_instance": False,
        "is_formal_independent_static_reference": False,
        "status": ref["status"],
        "valid": True,
        "s": s,
        "B_shape": list(B.shape),
        "V_B_n_valid_cells": int(V_B.sum()),
        "V_B_n_total_cells": int(V_B.size),
        "valid_fraction": valid_fraction,
        "partial_validity": bool(partial_validity),
        "note": note,
    }


def build_treatment_context(loaded: dict, sensor: dict, *,
                            reference=None, reference_protocol=None,
                            zscore_eps=None, phase_steps: int = 16):
    """Native-time treatment context for complete-sequence component smoke."""
    nm = loaded["meta"]
    rec = loaded["record"]
    hz = float(nm["native_hz"])
    V = np.asarray(loaded["V"], dtype=bool)
    F = np.where(V, loaded["X"], 0.0).astype(np.float32)[None]
    ctx = TT.TreatmentContext(
        sensor=sensor,
        reference=reference,
        s=(np.asarray([float(reference["s"])], dtype=np.float64)
           if isinstance(reference, dict) and reference.get("s") is not None
           and reference.get("valid", True) else None),
        zscore_eps=(float(zscore_eps) if zscore_eps is not None
                    else sensor.get("zscore_eps")),
        phase_steps=int(phase_steps),
        event_source="native_contact_mask_complete_instance",
        shared_split_id=rec.get("split_group", rec["instance_id"]),
        reference_protocol=reference_protocol,
        hz=hz, dt=1.0 / hz,
        raw_field_F=F,
        raw_field_V=V[None],
        weight_by_sample=(
            sensor.get("reference_weight_by_sample")),
        weight_unit=sensor.get("load_unit"),
        extra={
            "zscore_eps": 1e-6,
            "q_eps": 1e-8,
            "time_axis": "native_time_axis",
            "complete_instance_time_axis": True,
        },
    )
    ctx.extra["native_hz"] = hz
    ctx.extra["N_native"] = int(nm["N_native"])
    ctx.extra["duration_support_sec"] = float(nm["duration_support_sec"])
    ctx.extra["reference_control_note"] = (
        reference.get("note") if isinstance(reference, dict) else None)
    return ctx


def apply_sequence_treatment(treatment_id: str, component_id: str,
                             component_item: dict, context,
                             params=None, shared_split_id=None,
                             reference_protocol=None) -> dict:
    """Apply a treatment to a native complete-sequence component."""
    res = TT.apply_treatment(
        treatment_id, component_id,
        component_item["X"], component_item["V"], component_item["spec"],
        context=context, params=params,
        shared_split_id=shared_split_id)
    res["time_axis"] = "native_time_axis"
    res["treatment_order"] = "native_derived_component_treated_before_length_" \
                             "adaptation"
    res["component_id"] = component_id
    res["reference_protocol"] = (
        reference_protocol if reference_protocol is not None else
        (getattr(context, "reference_protocol", None)
         if context is not None else None))
    protocol = res["reference_protocol"]
    in_sample_protocols = (
        "in_sample_full_instance_mean_control",
        "in_sample_bilateral_support_relative_qs_control",
    )
    missing_or_formal_protocols = (
        "in_sample_bilateral_support_relative_qs_control_missing_reference",
        "formal_missing_reference_no_independent_static_reference_available",
    )
    if protocol in in_sample_protocols:
        res["reference_is_formal_independent_static_reference"] = False
        res["reference_control_is_in_sample_only"] = True
        res["reference_independent_of_instance"] = False
    elif protocol in missing_or_formal_protocols:
        res["reference_is_formal_independent_static_reference"] = False
        res["reference_control_is_in_sample_only"] = True
        res["reference_independent_of_instance"] = False
    else:
        res["reference_is_formal_independent_static_reference"] = None
        res["reference_control_is_in_sample_only"] = None
        res["reference_independent_of_instance"] = None
    if isinstance(res.get("meta"), dict):
        ref_meta = res["meta"].get("reference")
        if isinstance(ref_meta, dict):
            res["meta"]["reference_is_formal_independent_static_reference"] = \
                res["reference_is_formal_independent_static_reference"]
            res["meta"]["reference_independent_of_instance"] = \
                res["reference_independent_of_instance"]
    if "meta" in res and isinstance(res["meta"], dict):
        res["meta"]["time_axis"] = "native_time_axis"
        res["meta"]["reference_protocol"] = res["reference_protocol"]
        res["meta"]["treatment_order"] = res["treatment_order"]
    res["native_shape"] = list(np.shape(component_item["X"]))
    res["schema_component"] = component_item["spec"]
    return res


def adapt_component_result(component_id: str, spec: dict,
                           X_native, V_native, loaded_meta: dict,
                           target_T: int, *,
                           policy: str | None = None,
                           compute_roundtrip: bool = False) -> dict:
    """Length-adapt one native-time component/treatment result to fixed T."""
    policy = policy or component_adaptation_policy(component_id, spec)
    N = int(loaded_meta["N_native"])
    hz = float(loaded_meta["native_hz"])
    start = float(loaded_meta["native_start"])
    D = float(loaded_meta["duration_support_sec"])
    T = int(target_T)
    Xn = np.asarray(X_native)
    Vn = np.asarray(V_native, dtype=bool) if V_native is not None else \
        np.ones(Xn.shape, dtype=bool)
    if Xn.shape != Vn.shape:
        raise ValueError(f"X shape {Xn.shape} != V shape {Vn.shape}")
    out = {
        "component_id": component_id,
        "spec": spec,
        "adaptation_policy": policy,
        "target_T": T,
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "duration_support_sec": D,
        "native_shape": list(Xn.shape),
        "treatment_order": "derive_native_then_treat_native_then_length_adapt",
        "time_mapping": SD.time_mapping_block(N, hz, start, T),
    }
    if policy == "continuous_fft_resample":
        if Xn.ndim < 3 or Xn.shape[0] != 1 or Xn.shape[1] != N:
            raise ValueError(
                f"{component_id}: continuous time component expects "
                f"[1,N,...] with N={N}, got {Xn.shape}")
        if not bool(Vn.all()):
            # Do not zero-fill invalid observations and FFT them as real
            # observed values; mark component-instance adapted output
            # unavailable instead.
            out.update({
                "status": "native_only_incomplete_validity",
                "adapted_available": False,
                "fft_used": False,
                "X_adapted": None,
                "V_adapted": SD.adapt_binary_or_validity_mask(
                    Vn, T, axis=1),
                "validity_native_fraction": float(Vn.mean()),
                "reason": "native validity contains invalid observations; no "
                          "zero-fill + FFT imputation policy defined",
                "binary_validity_adaptation": SD.binary_adaptation_metadata(
                    N, T),
                "defined_on": "native_time_axis",
                "time_axis_adapted": False,
            })
            return out
        Xa = SD.adapt_continuous_sequence(Xn, T, axis=1)
        Va = SD.adapt_binary_or_validity_mask(Vn, T, axis=1)
        diag = SD.resample_diagnostics(
            Xn, Xa, T, axis=1, compute_roundtrip=compute_roundtrip)
        adapted_spec = dict(spec)
        adapted_spec["shape"] = list(Xa.shape[1:])
        adapted_spec["native_shape"] = list(Xn.shape[1:])
        out.update({
            "status": "adapted",
            "adapted_available": True,
            "fft_used": True,
            "X_adapted": Xa,
            "V_adapted": Va,
            "adapted_spec": adapted_spec,
            "adapted_shape": list(Xa.shape),
            "resample_diagnostics": diag,
            "adapted_dt_sec": float(D / T),
            "effective_hz": float(T / D),
            "defined_on": "adapted_time_axis_after_native_derivation",
            "native_values_modified_by_fft": True,
            "note": "continuous component derived on native time axis, then "
                    "FFT-resampled along time only; amplitudes/units not "
                    "rescaled or clipped",
        })
        return out
    if policy == "binary_nearest_native":
        if Xn.ndim < 3 or Xn.shape[0] != 1 or Xn.shape[1] != N:
            raise ValueError(
                f"{component_id}: binary time object expects [1,N,...] with "
                f"N={N}, got {Xn.shape}")
        Xa = SD.adapt_binary_or_validity_mask(Xn, T, axis=1)
        Va = SD.adapt_binary_or_validity_mask(Vn, T, axis=1)
        adapted_spec = dict(spec)
        adapted_spec["shape"] = list(Xa.shape[1:])
        out.update({
            "status": "adapted_binary_nearest_native",
            "adapted_available": True,
            "fft_used": False,
            "X_adapted": Xa,
            "V_adapted": Va,
            "adapted_spec": adapted_spec,
            "adapted_shape": list(Xa.shape),
            "binary_adaptation": SD.binary_adaptation_metadata(N, T),
            "values_preserved": sorted(
                np.unique(Xa).astype(int).tolist())[:10],
            "dtype_preserved": str(Xa.dtype),
            "defined_on": "nearest_native_sample_time_points",
            "note": "binary mask adapted by nearest native samples via common "
                    "time mapping; no FFT, no fractional values",
        })
        return out
    if policy in ("static_or_lowdim_no_temporal_expansion",
                  "event_native_time_axis"):
        ad = SD.adapt_static_or_lowdim(
            Xn, kind=str(spec.get("output_config", policy)),
            native_time_axis="native_time_axis")
        out.update({
            "status": "temporal_adaptation_not_applicable",
            "adapted_available": True,
            "fft_used": False,
            "X_adapted": ad["X"],
            "V_adapted": np.array(Vn, copy=True),
            "adapted_spec": dict(spec),
            "adapted_shape": list(ad["output_shape"]),
            "temporal_adaptation": "not_applicable",
            "target_T_not_added": True,
            "defined_on": "native_time_axis",
            "note": "static field / low-dim quantity / event time: left "
                    "unchanged without adding T synthetic time points",
        })
        if policy == "event_native_time_axis":
            out["event_time_defined_on"] = "native_time_axis_seconds"
            out["native_time_unit"] = "s (native dt=1/native_hz)"
            out["types"] = {
                "first_contact": "native first observed contact time [s]",
                "last_contact": "native last observed contact time [s]",
                "nar_duration": "native dt * count contact frames [s]",
            }
        return out
    raise ValueError(f"Unknown adaptation policy {policy!r}")


def check_native_physical_identities(comps: dict, loaded: dict,
                                     sensor: dict | None = None) -> dict:
    """Verify known physical identities on the complete native time axis."""
    checks = OrderedDict()
    nm = loaded["meta"]
    hz = float(nm["native_hz"])
    dt = 1.0 / hz
    D = float(nm["duration_support_sec"])
    N = int(nm["N_native"])

    def _record(name, err, scale, atol=1e-3, rtol=1e-4):
        rel = float(err / max(abs(scale), 1e-12))
        checks[name] = {
            "max_abs_error": float(err),
            "scale": float(scale),
            "max_rel_error": rel,
            "passed": bool(err <= atol + rtol * max(abs(scale), 1.0)),
            "tolerance": {"atol": atol, "rtol": rtol},
        }

    if "field.full" in comps and "load.total" in comps:
        F = comps["field.full"]["X"].astype(np.float64)[0]
        VF = comps["field.full"]["V"][0]
        L = comps["load.total"]["X"].astype(np.float64)[0]
        VL = comps["load.total"]["V"][0]
        direct = F.sum(axis=(-2, -1))
        mask = VL & VF.any(axis=(-2, -1))
        err = np.max(np.abs(np.where(mask, direct - L, 0.0))) \
            if mask.any() else 0.0
        _record("load.total_equals_spatial_sum_field", err,
                np.max(np.abs(L)))
    if "field.full" in comps and "dist.relative" in comps and \
            "load.total" in comps:
        F = comps["field.full"]["X"].astype(np.float64)[0]
        q = comps["dist.relative"]["X"].astype(np.float64)[0]
        L = comps["load.total"]["X"].astype(np.float64)[0]
        Vq = comps["dist.relative"]["V"][0]
        prod = q * L[:, :, None, None]
        err = np.max(np.abs(prod[Vq] - F[Vq])) if Vq.any() else 0.0
        _record("dist.relative_times_load.total_equals_field", err,
                np.max(np.abs(F)))
    if "load.total" in comps and "load.region" in comps:
        Lr = comps["load.region"]["X"].astype(np.float64)[0]
        Vr = comps["load.region"]["V"][0]
        L = comps["load.total"]["X"].astype(np.float64)[0]
        VL = comps["load.total"]["V"][0]
        s = Lr.sum(axis=-1)
        mask = VL & Vr.all(axis=-1)
        err = np.max(np.abs(np.where(mask, s - L, 0.0))) if mask.any() else 0.0
        _record("load.region_sum_equals_load.total", err,
                np.max(np.abs(L)))
    if "mask.contact" in comps and "area.contact" in comps:
        M = comps["mask.contact"]["X"].astype(np.float64)[0]
        VM = comps["mask.contact"]["V"][0]
        A = comps["area.contact"]["X"].astype(np.float64)[0]
        VA = comps["area.contact"]["V"][0]
        area = np.asarray(sensor["cell_area"], dtype=np.float64)
        if area.ndim == 4:
            area = area[0]
        direct = (M * area[None]).sum(axis=(-2, -1))
        mask = VM.any(axis=(-2, -1)) & VA
        err = np.max(np.abs(np.where(mask, direct - A, 0.0))) \
            if mask.any() else 0.0
        _record("area.contact_equals_area_weighted_mask_sum", err,
                np.max(np.abs(A)))
        frac = np.unique(M[VM])
        checks["mask.contact_is_binary"] = {
            "unique_values": frac.astype(int).tolist()[:10],
            "passed": bool(set(frac.tolist()).issubset({0.0, 1.0})),
        }
    if "load.total" in comps and "bilateral.sum" in comps:
        L = comps["load.total"]["X"].astype(np.float64)[0]  # (N,2)
        for cid, expected in (
            ("bilateral.sum", L[:, 0] + L[:, 1]),
            ("bilateral.diff", L[:, 0] - L[:, 1]),
        ):
            if cid in comps:
                X = comps[cid]["X"].astype(np.float64)[0]
                V = comps[cid]["V"][0].astype(bool)
                if X.ndim == 2 and X.shape[1] == 1:
                    exp = expected[:, None]
                    mask_v = V.reshape(-1, 1)
                elif X.ndim == 2 and X.shape[1] == 2:
                    exp = np.stack([expected, expected], axis=-1)
                    mask_v = V
                else:
                    exp = expected
                    mask_v = V.reshape(-1)
                if X.shape == exp.shape:
                    err = np.max(np.abs(np.where(
                        mask_v, X - exp, 0.0))) if mask_v.any() else 0.0
                    _record(f"{cid}_identity", err, np.max(np.abs(exp)))
        if "bilateral.asymmetry" in comps:
            X = comps["bilateral.asymmetry"]["X"].astype(np.float64)[0]
            V = comps["bilateral.asymmetry"]["V"][0].astype(bool)
            tot = L[:, 0] + L[:, 1]
            good = np.abs(tot) > 1e-8
            with np.errstate(all="ignore"):
                exp = (L[:, 0] - L[:, 1]) / np.where(good, tot, 1.0)
            if X.ndim == 2 and X.shape[1] == 1:
                exp = exp[:, None]
                mask_v = V.reshape(-1, 1) & good[:, None]
            elif X.ndim == 2 and X.shape[1] == 2:
                exp = np.stack([exp, exp], axis=-1)
                mask_v = V & good[:, None]
            else:
                mask_v = V.reshape(-1) & good
            if X.shape == exp.shape:
                err = np.max(np.abs(np.where(
                    mask_v, X - exp, 0.0))) if mask_v.any() else 0.0
                _record("bilateral.asymmetry_identity", err,
                        np.max(np.abs(exp)))
    if "field.mean" in comps and "field.integral" in comps:
        mean = comps["field.mean"]["X"].astype(np.float64)[0]
        integ = comps["field.integral"]["X"].astype(np.float64)[0]
        Vm = comps["field.mean"]["V"][0]
        Vi = comps["field.integral"]["V"][0]
        mask = Vm & Vi
        # For partially valid instances the temporal mean is over valid
        # frames and the integral sums valid frames*dt, so the exact identity
        # is J_i = (n_valid_t_i * dt) * mean_i.  With complete validity
        # n_valid_t_i == N_native and this reduces to D_n * mean_i.
        if "field.full" in comps:
            VF = comps["field.full"]["V"][0].astype(bool)
            if VF.ndim == 4 and VF.shape[1:] == mean.shape:
                n_valid_t = VF.sum(axis=0).astype(np.float64)
            else:
                n_valid_t = np.full(mean.shape, float(N), dtype=np.float64)
        else:
            n_valid_t = np.full(mean.shape, float(N), dtype=np.float64)
        direct = mean * (n_valid_t * dt)
        err = np.max(np.abs(np.where(mask, direct - integ, 0.0))) \
            if mask.any() else 0.0
        _record("field.integral_equals_D_n_times_field.mean", err,
                np.max(np.abs(integ)))
        checks["variable_duration_identity_note"] = {
            "D_n_sec": D,
            "N_native": N,
            "complete_validity_equivalent_formula": "J_i = D_n * mean_i",
            "general_valid_support_formula":
                "J_i = (n_valid_frames_i * dt) * mean_i",
            "n_partial_validity_cells": int(
                np.sum(n_valid_t != float(N))),
            "old_0.5s_J_0.5mean_not_used": True,
        }
    if "mask.contact" in comps and "time.contact_duration_map" in comps:
        M = comps["mask.contact"]["X"].astype(bool)[0]
        VM = comps["mask.contact"]["V"][0]
        dur = comps["time.contact_duration_map"]["X"].astype(np.float64)[0]
        Vd = comps["time.contact_duration_map"]["V"][0]
        direct = M.sum(axis=0).astype(np.float64) * dt
        mask = Vd
        err = np.max(np.abs(np.where(mask, direct - dur, 0.0))) \
            if mask.any() else 0.0
        _record("time.contact_duration_map_equals_native_dt_times_mask_sum",
                err, np.max(np.abs(dur)))
    if "mask.contact" in comps and "time.contact_duration_foot" in comps:
        M = comps["mask.contact"]["X"].astype(bool)[0]
        VM = comps["mask.contact"]["V"][0]
        M_foot = M.any(axis=(-2, -1)) & VM.any(axis=(-2, -1))
        dur = comps["time.contact_duration_foot"]["X"].astype(np.float64)[0]
        Vd = comps["time.contact_duration_foot"]["V"][0]
        direct = M_foot.sum(axis=0).astype(np.float64) * dt
        # low_dim shape (2,); batch dim [1,2]
        d2 = dur.reshape(-1)
        v2 = Vd.reshape(-1).astype(bool)
        if d2.shape == (2,):
            err = np.max(np.abs(np.where(v2, direct - d2, 0.0))) \
                if v2.any() else 0.0
            _record("time.contact_duration_foot_equals_native_dt_times_foot_"
                    "contact_frames", err, np.max(np.abs(d2)))
    return checks


def adaptation_order_diagnostics(loaded: dict, comps: dict, target_T: int,
                                 *, compute_roundtrip: bool = False) -> dict:
    """Record native-vs-adapted differences / non-commutation diagnostics."""
    nm = loaded["meta"]
    N = int(nm["N_native"])
    hz = float(nm["native_hz"])
    dt_native = 1.0 / hz
    D = float(nm["duration_support_sec"])
    target_dt = D / float(target_T)
    out = OrderedDict()
    if "mask.contact" in comps:
        item = comps["mask.contact"]
        ad = adapt_component_result("mask.contact", item["spec"],
                                    item["X"], item["V"], nm, target_T,
                                    compute_roundtrip=compute_roundtrip)
        M = item["X"].astype(bool)[0]
        VM = item["V"][0]
        M_foot = M.any(axis=(-2, -1)) & VM.any(axis=(-2, -1))
        native_dur = M_foot.sum(axis=0).astype(np.float64) * dt_native
        Ma = ad["X_adapted"].astype(bool)[0]
        VM_a = ad["V_adapted"][0]
        Ma_foot = Ma.any(axis=(-2, -1)) & VM_a.any(axis=(-2, -1))
        adapted_nearest_dur = Ma_foot.sum(axis=0).astype(np.float64) * \
            target_dt
        out["contact_mask_nearest_adapted"] = {
            "native_support_sec": float(D),
            "target_dt_sec": float(target_dt),
            "native_foot_contact_duration_sec": native_dur.tolist(),
            "adapted_nearest_mask_duration_sec": adapted_nearest_dur.tolist(),
            "abs_difference_sec": np.abs(
                native_dur - adapted_nearest_dur).tolist(),
            "fft_used": False,
            "note": "contact duration is a native-time-axis quantity; the "
                    "adapted nearest mask has finite target resolution and "
                    "is not used to back-infer exact native duration",
        }
    if "area.contact" in comps:
        item = comps["area.contact"]
        ad = adapt_component_result("area.contact", item["spec"],
                                    item["X"], item["V"], nm, target_T,
                                    compute_roundtrip=compute_roundtrip)
        if ad.get("X_adapted") is not None:
            out["area_contact_adaptation"] = {
                "policy": ad["adaptation_policy"],
                "fft_used": ad["fft_used"],
                "native_range": [float(np.min(item["X"])),
                                 float(np.max(item["X"]))],
                "adapted_range": [float(np.min(ad["X_adapted"])),
                                  float(np.max(ad["X_adapted"]))],
                "diagnostics": ad["resample_diagnostics"],
                "warning": "threshold-derived curve adapted as a continuous "
                           "time curve after native derivation; FFT ringing "
                           "is recorded and not clipped",
            }
    if "mask.contact" in comps and "area.contact" in comps:
        item_mask = comps["mask.contact"]
        ad_mask = adapt_component_result("mask.contact", item_mask["spec"],
                                         item_mask["X"], item_mask["V"],
                                         nm, target_T)
        # Native area curve adapted continuously vs instantaneous area of the
        # nearest-adapted binary mask (they do not have to agree).
        item_area = comps["area.contact"]
        ad_area = adapt_component_result("area.contact", item_area["spec"],
                                         item_area["X"], item_area["V"],
                                         nm, target_T)
        if ad_area.get("X_adapted") is not None:
            Mn = ad_mask["X_adapted"].astype(bool)[0]
            area_fft = ad_area["X_adapted"].astype(np.float64)[0]
            # instantaneous area from adapted mask using same area weights
            # (sensor cell_area not stored here; use ratio of mask sums)
            rem_native = item_area["X"].astype(np.float64)[0]
            rem_sum = rem_native.sum(axis=-1)
            # compare shape-normalized mean level via mask count ratio
            frac_mask_native = (item_mask["X"].astype(bool)[0].sum(
                axis=(-2, -1)) /
                max(1, item_mask["X"].astype(bool)[0].shape[0]))
            out["derived_vs_resampled_non_commutation"] = {
                "native_derived_contact_area_mean": float(
                    rem_native.mean()),
                "adapted_fft_area_mean": float(area_fft.mean()),
                "native_mask_contact_fraction": frac_mask_native.tolist(),
                "adapted_mask_contact_fraction": (
                    Mn.sum(axis=(-2, -1)) / float(target_T)).tolist(),
                "note": "thresholding after FFT resampling is not equivalent "
                        "to adapting the native binary mask; both are kept "
                        "separate and identities are verified natively",
            }
    return out
