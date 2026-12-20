"""Self-contained component x treatment interface for the complete-sequence
HAR protocol.

Each treatment operates on an already derived native-time component ``X_k``
(derive components first, then treat) and returns an explicit status:

    applied | identity | degenerate | not_applicable | missing_reference

The implementation is keyed by treatment definition and component
applicability, not by tensor shape.  It depends only on the new self-contained
physics module ``tactile_sequence_physics.py``; no archived old-window module
is imported.

Every result records formula/parameters, reference source/value/unit/
conditions, action axes/broadcast, output validity and removed quantity,
restoration formula with exact/approximate attribute, applicability reason
and shared split identifier.
"""
from __future__ import annotations

import numpy as np

from domainbed import tactile_sequence_physics as TC


def _reference_geometry(B, sensor):
    """Per-foot distribution and geometry references derived from B [2,H,W]."""
    B = np.asarray(B, dtype=np.float64)
    per_foot_sum = B.sum(axis=(1, 2))
    q_B = np.zeros_like(B)
    good = per_foot_sum > 0
    for f in range(2):
        if good[f]:
            q_B[f] = B[f] / per_foot_sum[f]
    c_B = None
    K_B = None
    if sensor is not None and "coords" in sensor:
        coords = np.asarray(sensor["coords"], dtype=np.float64)
        if coords.shape[:3] == B.shape and coords.shape[-1] == 2:
            c_B = np.zeros((2, 2), dtype=np.float64)
            K_B = np.zeros((2, 2, 2), dtype=np.float64)
            for f in range(2):
                if not good[f]:
                    c_B[f] = np.nan
                    K_B[f] = np.nan
                    continue
                c = np.einsum("hw,hwc->c", q_B[f], coords[f])
                diff = coords[f] - c[None, None, :]
                K = np.einsum("hw,hwc,hwd->cd", q_B[f], diff, diff)
                c_B[f] = c
                K_B[f] = K
    return {
        "per_foot_sum": per_foot_sum.astype(np.float32),
        "per_foot_sum_valid": good,
        "q_B": q_B.astype(np.float32),
        "q_B_valid": good,
        "c_B": None if c_B is None else c_B.astype(np.float32),
        "K_B": None if K_B is None else K_B.astype(np.float32),
        "c_B_valid": None if c_B is None else good.copy(),
        "K_B_valid": None if K_B is None else good.copy(),
    }

STATUSES = ("applied", "identity", "degenerate", "not_applicable",
            "missing_reference")

TREATMENT_SPECS = {
    "N0": {"name": "identity", "description": "N0(X)=X"},
    "N_s": {"name": "remove_static_scale",
            "description": "X_tilde = X / s^{d_k}; restore s^{d_k} X_tilde"},
    "N_B": {"name": "remove_static_baseline",
            "description": "X_tilde = X - b_k; restore b_k + X_tilde"},
    "N_H": {"name": "remove_spatial_region",
            "description": "X_tilde=(1-m_H)X; removed X_H=m_H X; restore sum"},
    "N_L": {"name": "per_frame_single_foot_share",
            "description": "F/L, L_r/L, F_max/L; restore multiply by L_l(t)"},
    "N_static_total": {"name": "static_map_total_normalization",
                       "description": "X_{k,li}/u_{k,l}, u=sum_i X; restore u X"},
    "N_r": {"name": "coordinate_affine",
            "description": "c_tilde=D^{-1}(c-r0); K_tilde=D^{-1}K D^{-T}"},
    "N_z": {"name": "per_window_per_foot_zscore",
            "description": "(X-mu)/max(sigma,1e-6); restore sigma_eps X + mu"},
    "N_tau": {"name": "complete_event_phase",
              "description": "tau=(t-t_on)/D_t resampled on 16 phase points"},
    "N_time_rel": {"name": "event_relative_time",
                   "description": "(t-t_on)/D_t or dt/D_t for event times"},
    "N_w": {"name": "recorded_weight_control",
            "description": "optional X / w^{d_k} vs recorded body weight"},
}

TREATMENT_ALIASES = {
    "identity": "N0", "id": "N0", "n0": "N0",
    "scale": "N_s", "ns": "N_s", "static_scale": "N_s",
    "baseline": "N_B", "nb": "N_B", "static_baseline": "N_B",
    "region": "N_H", "nh": "N_H", "spatial_region": "N_H",
    "share": "N_L", "nl": "N_L", "frame_share": "N_L",
    "static_total": "N_static_total", "static_map_total": "N_static_total",
    "coord": "N_r", "nr": "N_r", "coordinate": "N_r",
    "zscore": "N_z", "nz": "N_z",
    "phase": "N_tau", "ntau": "N_tau", "event_phase": "N_tau",
    "event_time_rel": "N_time_rel", "time_rel": "N_time_rel",
    "weight": "N_w", "nw": "N_w",
}


def normalize_treatment_id(treatment_id):
    if treatment_id in TREATMENT_SPECS:
        return treatment_id
    key = str(treatment_id).strip()
    if key in TREATMENT_SPECS:
        return key
    low = key.lower()
    if low in TREATMENT_ALIASES:
        return TREATMENT_ALIASES[low]
    raise KeyError(f"Unknown treatment {treatment_id!r}. Known: "
                   f"{list(TREATMENT_SPECS)}")


EVALUABLE_TREATMENT_STATUSES = ("applied", "identity", "degenerate")


def sample_validity_mask(V):
    """Per-sample evaluability rule for one component/object array.

    A sample is evaluable for a component x treatment iff at least one
    non-sample element is valid (``V`` True).  Samples whose output validity
    is entirely empty (e.g. local missing reference or treatment status
    missing/not applicable) are *unavailable*, not information declines.
    """
    V = np.asarray(V, dtype=bool)
    if V.ndim == 0:
        return V.reshape(1)
    if V.ndim == 1:
        return V.copy()
    return V.reshape(V.shape[0], -1).any(axis=1)


def treatment_component_evaluability(V_before, V_after, treatment_status=None):
    """Compute common evaluable sample mask for before/after comparison.

    Both before and after branches must be evaluable for the same sample
    (common subset).  A treatment status outside
    ``EVALUABLE_TREATMENT_STATUSES`` makes all samples unavailable.
    """
    before = sample_validity_mask(V_before)
    after = sample_validity_mask(V_after)
    status_ok = (treatment_status is None or
                 treatment_status in EVALUABLE_TREATMENT_STATUSES)
    labels = np.full(before.shape, "evaluable", dtype=object)
    if not status_ok:
        labels[:] = f"treatment_unavailable_status:{treatment_status}"
        before = np.zeros_like(before, dtype=bool)
        after = np.zeros_like(after, dtype=bool)
    else:
        labels[~before] = "before_invalid_unavailable"
        labels[before & ~after] = "after_invalid_or_missing_reference_unavailable"
    common = before & after
    return {
        "before_valid": before,
        "after_valid": after,
        "common_evaluable": common,
        "status_evaluable": bool(status_ok),
        "sample_labels": labels,
        "rule": "sample evaluable iff treatment status in "
                f"{EVALUABLE_TREATMENT_STATUSES} and at least one element of "
                "V_before and V_after is valid; comparisons use the common "
                "before-and-after evaluable subset",
        "n_total": int(len(before)),
        "n_before_valid": int(before.sum()),
        "n_after_valid": int(after.sum()),
        "n_common_evaluable": int(common.sum()),
        "counts_by_label": {
            str(k): int(np.sum(labels == k))
            for k in sorted(set(labels.tolist()))
        },
    }


# ---------------------------------------------------------------------------
# Component properties: amplitude degree / applicability / axis metadata
# ---------------------------------------------------------------------------
# Fields:
#   amplitude_degree: verified homogeneous degree d_k for phi_k(aF)=a^d phi_k(F)
#                     (None => not applicable; never mechanically divided by s)
#   static_baseline_mode: how b_k=phi_k(B_I;eta_k) is defined (None => no
#                         same-type static baseline / not applicable)
#   region_mode: spatial-region applicability
#   share_mode: N_L applicability
#   static_total: N_static_total applicability (nonnegative static map)
#   coordinate_role: N_r applicability/role
#   event_time_role: N_time_rel role
#   phase_role: N_tau applicability
#   zscore_mode: generic N_z axis rule (None => not applicable)
#   lowdim_shape_note: explicit low-dim axis metadata
_COMPONENT_PROPERTY_TABLE = {
    "field.full": dict(
        amplitude_degree=1,
        amplitude_degree_reason="field/load amplitude linear in F",
        static_baseline_mode="field_B",
        region_mode="spatial_field", share_mode="field",
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "load.total": dict(
        amplitude_degree=1,
        amplitude_degree_reason="total load is linear in F",
        static_baseline_mode="load_total",
        region_mode="total_additive", share_mode="total_degenerate",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "load.region": dict(
        amplitude_degree=1,
        amplitude_degree_reason="regional load is linear in F",
        static_baseline_mode="region_B",
        region_mode="region_vector", share_mode="region",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "load.peak": dict(
        amplitude_degree=1,
        amplitude_degree_reason="spatial max scales linearly under positive a",
        static_baseline_mode="peak_B",
        region_mode=None, share_mode="peak",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "field.mean": dict(
        amplitude_degree=1,
        amplitude_degree_reason="temporal mean is linear in F",
        static_baseline_mode="mean_map_B",
        region_mode="spatial_field", share_mode=None,
        static_total=True, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "field.peak": dict(
        amplitude_degree=1,
        amplitude_degree_reason="temporal max scales linearly under positive a",
        static_baseline_mode="peak_map_B",
        region_mode="spatial_field", share_mode=None,
        static_total=True, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "field.integral": dict(
        amplitude_degree=1,
        amplitude_degree_reason="time integral linear in F",
        static_baseline_mode="integral_B",
        region_mode="spatial_field", share_mode=None,
        static_total=True, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "field.snapshot": dict(
        amplitude_degree=1,
        amplitude_degree_reason="fixed-time snapshot linear in F",
        static_baseline_mode="snapshot_B",
        region_mode="spatial_field", share_mode=None,
        static_total=True, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "field.diff": dict(
        amplitude_degree=1,
        amplitude_degree_reason="time derivative linear in F",
        static_baseline_mode="zero_derivative",
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "field.rate_max": dict(
        amplitude_degree=1,
        amplitude_degree_reason="max of time derivative homogeneous degree 1",
        static_baseline_mode="zero_derivative",
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "field.rate_min": dict(
        amplitude_degree=1,
        amplitude_degree_reason="min of time derivative homogeneous degree 1",
        static_baseline_mode="zero_derivative",
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "load.rate": dict(
        amplitude_degree=1,
        amplitude_degree_reason="dL/dt linear in F",
        static_baseline_mode="zero_derivative",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "load.region_rate": dict(
        amplitude_degree=1,
        amplitude_degree_reason="dL_r/dt linear in F",
        static_baseline_mode="zero_derivative",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "mask.contact": dict(
        amplitude_degree=None,
        amplitude_degree_reason="binary threshold output not amplitude homogeneous",
        static_baseline_mode=None,
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode=None),
    "area.contact": dict(
        amplitude_degree=None,
        amplitude_degree_reason="thresholded contact area not homogeneous under "
                                "fixed contact threshold",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "area.rate": dict(
        amplitude_degree=None,
        amplitude_degree_reason="rate of thresholded contact area not amplitude "
                                "homogeneous",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "contact.centroid": dict(
        amplitude_degree=None,
        amplitude_degree_reason="contact-mask geometry is threshold-derived",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="coord",
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "contact.moment": dict(
        amplitude_degree=None,
        amplitude_degree_reason="contact-mask geometry is threshold-derived",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="moment",
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "dist.relative": dict(
        amplitude_degree=0,
        amplitude_degree_reason="q=F/L scale invariant for a>0",
        static_baseline_mode="q_B",
        region_mode="spatial_field", share_mode="already_share",
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "dist.region_ratio": dict(
        amplitude_degree=0,
        amplitude_degree_reason="q_r=L_r/L scale invariant for a>0",
        static_baseline_mode="region_ratio_B",
        region_mode="region_vector", share_mode="already_share",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "dist.cop": dict(
        amplitude_degree=0,
        amplitude_degree_reason="COP load-weighted center scale invariant",
        static_baseline_mode="cop_B",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="coord",
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "dist.load_moment": dict(
        amplitude_degree=0,
        amplitude_degree_reason="relative-distribution central moment scale "
                                "invariant (unweighted load moment would be 1)",
        static_baseline_mode="moment_B",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="moment",
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "dist.cop_velocity": dict(
        amplitude_degree=0,
        amplitude_degree_reason="time derivative of scale-invariant COP",
        static_baseline_mode="zero_derivative",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="coord_velocity",
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "dist.rate": dict(
        amplitude_degree=0,
        amplitude_degree_reason="time derivative of scale-invariant q",
        static_baseline_mode="zero_derivative",
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "time.first_contact": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time from thresholded contact mask",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode=None),
    "time.last_contact": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time from thresholded contact mask",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode=None),
    "time.peak_time": dict(
        amplitude_degree=None,
        amplitude_degree_reason="argmax event time under fixed threshold/frames",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode=None),
    "time.contact_duration_map": dict(
        amplitude_degree=None,
        amplitude_degree_reason="thresholded contact duration",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode="static_field"),
    "time.peak_time_foot": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time from thresholded contact event",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role="absolute_time", phase_role=None,
        zscore_mode=None),
    "time.contact_duration_foot": dict(
        amplitude_degree=None,
        amplitude_degree_reason="thresholded contact duration",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode="lowdim_foot_scalar"),
    "time.post_contact_peak_region": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time interval from thresholded contact",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role="interval", phase_role=None,
        zscore_mode=None),
    "time.region_load_diff": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time interval from thresholded contact",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role="interval", phase_role=None,
        zscore_mode=None),
    "bilateral.split": dict(
        amplitude_degree=1,
        amplitude_degree_reason="per-foot total split linear in F",
        static_baseline_mode="bilateral_split",
        region_mode="bilateral_total", share_mode="total_degenerate",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "bilateral.left": dict(
        amplitude_degree=1,
        amplitude_degree_reason="left-foot total linear in F",
        static_baseline_mode="bilateral_left",
        region_mode="bilateral_total", share_mode="total_degenerate",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "bilateral.right": dict(
        amplitude_degree=1,
        amplitude_degree_reason="right-foot total linear in F",
        static_baseline_mode="bilateral_right",
        region_mode="bilateral_total", share_mode="total_degenerate",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "bilateral.sum": dict(
        amplitude_degree=1,
        amplitude_degree_reason="L_L+L_R linear in F",
        static_baseline_mode="bilateral_sum",
        region_mode="bilateral_total", share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode="time_curve"),
    "bilateral.diff": dict(
        amplitude_degree=1,
        amplitude_degree_reason="L_L-L_R linear in F",
        static_baseline_mode="bilateral_diff",
        region_mode="bilateral_total", share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode="time_curve"),
    "bilateral.asymmetry": dict(
        amplitude_degree=0,
        amplitude_degree_reason="(L_L-L_R)/(L_L+L_R) scale invariant",
        static_baseline_mode="bilateral_asymmetry",
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode="time_curve"),
    "bilateral.event_diff": dict(
        amplitude_degree=None,
        amplitude_degree_reason="event time differences require event semantics",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role=None,
        zscore_mode=None),
    "norm.weight": dict(
        amplitude_degree=0,
        amplitude_degree_reason="legacy ratio output is degree 0 in F if w fixed",
        static_baseline_mode=None,
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "norm.frame_total": dict(
        amplitude_degree=0,
        amplitude_degree_reason="q=F/L scale invariant",
        static_baseline_mode=None,
        region_mode="spatial_field", share_mode="already_share",
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
    "norm.region_ratio": dict(
        amplitude_degree=0,
        amplitude_degree_reason="L_r/L scale invariant",
        static_baseline_mode=None,
        region_mode="region_vector", share_mode="already_share",
        static_total=False, coordinate_role=None,
        event_time_role=None, phase_role="time_series",
        zscore_mode="time_curve"),
    "norm.coord_cop": dict(
        amplitude_degree=0,
        amplitude_degree_reason="COP in affine frame scale invariant in F",
        static_baseline_mode=None,
        region_mode=None, share_mode=None,
        static_total=False, coordinate_role="coord",
        event_time_role=None, phase_role="time_curve",
        zscore_mode="time_curve"),
    "norm.phase_field": dict(
        amplitude_degree=None,
        amplitude_degree_reason="phase resampling uses event defined by fixed "
                                "threshold contact mask; not homogeneous in F",
        static_baseline_mode=None,
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role=None,
        zscore_mode="spatiotemporal_field"),
    "norm.zscore_field": dict(
        amplitude_degree=0,
        amplitude_degree_reason="z-score over valid cells invariant under "
                                "positive amplitude scaling",
        static_baseline_mode=None,
        region_mode="spatial_field", share_mode=None,
        static_total=False, coordinate_role="spatial_field_metadata",
        event_time_role=None, phase_role="time_series",
        zscore_mode="spatiotemporal_field"),
}


def component_properties(component_id):
    cid = component_id
    if cid in _COMPONENT_PROPERTY_TABLE:
        return dict(_COMPONENT_PROPERTY_TABLE[cid])
    if cid in ("field.region", "field.not_region"):
        return dict(amplitude_degree=1,
                    amplitude_degree_reason="spatial region slice of F",
                    static_baseline_mode=None, region_mode=None,
                    share_mode=None, static_total=False,
                    coordinate_role="spatial_field_metadata",
                    event_time_role=None, phase_role=None,
                    zscore_mode="static_field" if cid == "field.region"
                    else "static_field")
    raise KeyError(f"Unknown component properties for {component_id}")


def amplitude_degree_record(component_id):
    prop = component_properties(component_id)
    d = prop.get("amplitude_degree")
    return {
        "component_id": component_id,
        "amplitude_degree": d,
        "applicable": d is not None,
        "reason": prop.get("amplitude_degree_reason"),
        "definition": "phi_k(aF)=a^{d_k} phi_k(F) for a>0",
        "source": "validated component formula registry (Stage 2 contract)",
    }


def validate_amplitude_degree(component_id, X, sensor, config=None, a=2.0,
                              atol=1e-4):
    """Numerically validate the registered amplitude degree on a field X.

    Computes the component on X and on a*X (positive a) and compares valid
    outputs against a**d.  Components marked not applicable are reported with
    ``applicable=False`` (and if they happen to be homogeneous the numeric
    mismatch is reported without changing the registry decision).
    """
    cid = component_id
    prop = component_properties(cid)
    d = prop.get("amplitude_degree")
    cfg = config or TC.load_component_config()
    ids = [cid]
    comps1, _ = TC.compute_components(X, sensor, config=cfg, component_ids=ids)
    comps2, _ = TC.compute_components(np.asarray(X, dtype=np.float32) * a,
                                      sensor, config=cfg, component_ids=ids)
    X1, V1 = comps1[cid]["X"], comps1[cid]["V"]
    X2, V2 = comps2[cid]["X"], comps2[cid]["V"]
    mask = V1 & V2
    if not bool(mask.any()):
        return {"component_id": cid, "amplitude_degree": d,
                "applicable": d is not None, "matched": None,
                "max_abs_error": None, "n_valid": 0,
                "note": "no common valid elements"}
    if d is None:
        # homogeneity mismatch expected; report numeric scaling residual
        if X1.dtype.kind in "ui" or np.issubdtype(X1.dtype, np.integer):
            err = float(np.max(np.abs(X2.astype(np.float64) -
                                      X1.astype(np.float64))))
        else:
            err = float(np.max(np.abs(X2[mask].astype(np.float64) -
                                      X1[mask].astype(np.float64))))
        return {"component_id": cid, "amplitude_degree": None,
                "applicable": False, "matched": False,
                "max_abs_error": err, "n_valid": int(mask.sum()),
                "note": "registered not applicable (threshold/binary/event)"}
    expected = (a ** float(d)) * X1.astype(np.float64)
    err = float(np.max(np.abs(X2[mask].astype(np.float64) -
                              expected[mask])))
    scale = float(max(1.0, np.max(np.abs(expected[mask]))))
    return {
        "component_id": cid, "amplitude_degree": d, "applicable": True,
        "matched": bool(err <= atol * scale),
        "max_abs_error": err, "relative_error": err / scale,
        "n_valid": int(mask.sum()),
    }


# ---------------------------------------------------------------------------
# Static reference baseline derivation b_k = phi_k(B_I; eta_k)
# ---------------------------------------------------------------------------
def _region_names_masks(sensor):
    if sensor is None:
        return None
    rm = sensor.get("region_masks")
    if rm is None:
        return None
    return np.asarray(rm, dtype=bool)  # [R,H,W]


def derive_reference_component_baseline(component_id, B, V_B, sensor=None,
                                        T=None, dt=None, D_coord=None):
    """Compute static reference component b_k from B [2,H,W].

    ``B`` is already in the unified field/load units; no pressure-to-load area
    conversion is repeated.  Returns a dict with ``applicable`` flag,
    ``b_k`` (sample-less array), ``valid`` mask (foot-level or broadcastable),
    ``definition`` and units/reasons.  Not-applicable / undefined combinations
    are marked explicitly rather than zero-filled.
    """
    cid = component_id
    prop = component_properties(cid)
    mode = prop.get("static_baseline_mode")
    if mode is None:
        return {
            "applicable": False, "status": "not_applicable", "b_k": None,
            "valid": None, "mode": None,
            "reason": "no same-type static reference baseline is defined for "
                      "this component (binary/event/threshold-derived or "
                      "already transformed object)",
        }
    B = np.asarray(B, dtype=np.float64)
    if B.ndim != 3 or B.shape[0] != 2:
        return {"applicable": False, "status": "missing_reference", "b_k": None,
                "valid": None, "mode": mode,
                "reason": "B must be [2,H,W]"}
    if V_B is None:
        V_B = np.ones(B.shape, dtype=bool)
    V_B = np.asarray(V_B, dtype=bool)
    if V_B.shape != B.shape or not np.isfinite(B).all() or not V_B.all():
        return {"applicable": False, "status": "missing_reference", "b_k": None,
                "valid": None, "mode": mode,
                "reason": "invalid/non-finite B reference field"}
    H, W = B.shape[1], B.shape[2]
    R = None
    R = None
    if sensor is not None and sensor.get("region_masks") is not None:
        R = int(np.asarray(sensor["region_masks"]).shape[0])
    elif sensor is not None and sensor.get("region_names") is not None:
        R = len(sensor["region_names"])
    if dt is None and sensor is not None and sensor.get("hz") is not None:
        dt = 1.0 / float(sensor["hz"])
    s_l = B.sum(axis=(1, 2))  # [2]
    s_l_valid = s_l > 0
    if T is None:
        T = 1
    T = int(T)

    geom = None
    if mode in ("q_B", "region_ratio_B", "cop_B", "moment_B"):
        geom = _reference_geometry(B, sensor)

    if mode == "field_B":
        b = np.broadcast_to(B[None, :, :, :], (max(T, 1), 2, H, W))
        valid = np.ones((2,), dtype=bool)
        definition = "B_I(t)=B broadcast over time -> F"
    elif mode == "load_total":
        b = np.broadcast_to(s_l[None, :], (max(T, 1), 2))
        valid = s_l_valid
        definition = "L_B,l = sum_i B_{l i} broadcast over time"
    elif mode == "region_B":
        if R is None:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "region masks/layout unavailable for region baseline"}
        rm = np.asarray(sensor["region_masks"], dtype=np.float64)
        reg = np.einsum("fhw,rhw->fr", B, rm)  # [2,R]
        b = np.broadcast_to(reg[None, :, :], (max(T, 1), 2, R))
        valid = np.repeat(s_l_valid[:, None], R, axis=1)
        definition = "L_B,r = sum_{i in Omega_r} B_{l i} broadcast over time"
    elif mode == "peak_B":
        pk = B.max(axis=(1, 2))  # [2]
        b = np.broadcast_to(pk[None, :], (max(T, 1), 2))
        valid = s_l_valid
        definition = "max_i B_{l i} broadcast over time"
    elif mode in ("mean_map_B", "peak_map_B", "snapshot_B"):
        b = B.copy()
        valid = np.ones((2,), dtype=bool)
        definition = "B (constant over static map / snapshot)"
    elif mode == "integral_B":
        if dt is None:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "dt/hz unavailable for integral baseline"}
        b = B * float(T) * float(dt)
        valid = np.ones((2,), dtype=bool)
        definition = "J_B,i = T*dt*B_i for constant B over window"
    elif mode == "zero_derivative":
        shape_map = {
            "field.diff": (max(int(T) - 1, 0), 2, H, W),
            "field.rate_max": (2, H, W),
            "field.rate_min": (2, H, W),
            "load.rate": (max(int(T) - 1, 0), 2),
            "load.region_rate": (max(int(T) - 1, 0), 2, R) if R else None,
            "dist.cop_velocity": (max(int(T) - 1, 0), 2, 2),
            "dist.rate": (max(int(T) - 1, 0), 2, H, W),
        }
        shp = shape_map.get(cid)
        if shp is None or any(s is None for s in shp):
            return {"applicable": False, "status": "not_applicable",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "shape/T/R unavailable for zero derivative baseline"}
        b = np.zeros(shp, dtype=np.float32)
        valid = np.ones((2,), dtype=bool)
        definition = "constant reference field has zero temporal derivative"
    elif mode == "q_B":
        q_B = np.asarray(geom["q_B"], dtype=np.float32)
        b = np.broadcast_to(q_B[None, :, :, :], (max(T, 1), 2, H, W))
        valid = np.asarray(geom["q_B_valid"], dtype=bool)
        definition = "q_{B,l i}=B_{l i}/sum_i B_{l i} broadcast over time"
    elif mode == "region_ratio_B":
        if R is None:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "region layout unavailable"}
        rm = np.asarray(sensor["region_masks"], dtype=np.float64)
        reg = np.einsum("fhw,rhw->fr", B, rm)
        with np.errstate(all="ignore"):
            qr = reg / s_l[:, None]
        qr = np.where(np.broadcast_to(s_l_valid[:, None], qr.shape), qr, 0.0)
        b = np.broadcast_to(qr[None, :, :], (max(T, 1), 2, R))
        valid = np.repeat(s_l_valid[:, None], R, axis=1)
        definition = "q_{B,r}=sum_{i in r}B_{l i}/sum_i B_{l i}"
    elif mode == "cop_B":
        cB = geom["c_B"]
        if cB is None:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "sensor coordinates unavailable for COP reference"}
        b = np.broadcast_to(np.nan_to_num(cB, nan=0.0)[None, :, :],
                            (max(T, 1), 2, 2))
        valid = np.asarray(geom["c_B_valid"], dtype=bool)
        definition = "c_B,l = sum_i q_{B,l i} r_{l i}"
    elif mode == "moment_B":
        KB = geom["K_B"]
        if KB is None:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "sensor coordinates unavailable for spatial moment reference"}
        b = np.broadcast_to(np.nan_to_num(KB, nan=0.0)[None, :, :, :],
                            (max(T, 1), 2, 2, 2))
        valid = np.asarray(geom["K_B_valid"], dtype=bool)
        definition = "K_B,l = sum_i q_{B,l i}(r-c_B)(.)^T (relative distribution moment)"
    elif mode in ("bilateral_split", "bilateral_left", "bilateral_right",
                  "bilateral_sum", "bilateral_diff"):
        if mode == "bilateral_split":
            b = np.broadcast_to(s_l[None, :], (max(T, 1), 2))
        elif mode == "bilateral_left":
            b = np.broadcast_to(s_l[0:1][None, :], (max(T, 1), 1))
        elif mode == "bilateral_right":
            b = np.broadcast_to(s_l[1:2][None, :], (max(T, 1), 1))
        elif mode == "bilateral_sum":
            b = np.broadcast_to((s_l[0] + s_l[1])[None, None],
                                (max(T, 1), 1))
        else:
            b = np.broadcast_to((s_l[0] - s_l[1])[None, None],
                                (max(T, 1), 1))
        valid = np.ones((2,), dtype=bool)
        definition = "bilateral static reference derived from s_l"
    elif mode == "bilateral_asymmetry":
        tot = s_l[0] + s_l[1]
        if not np.isfinite(tot) or abs(float(tot)) <= 1e-12:
            return {"applicable": False, "status": "missing_reference",
                    "b_k": None, "valid": None, "mode": mode,
                    "reason": "s_L+s_R is zero; bilateral asymmetry baseline undefined"}
        val = (s_l[0] - s_l[1]) / tot
        b = np.broadcast_to(np.asarray(val, dtype=np.float64)[None, None],
                            (max(T, 1), 1))
        valid = np.ones((2,), dtype=bool)
        definition = "(s_L-s_R)/(s_L+s_R)"
    else:
        return {"applicable": False, "status": "not_applicable",
                "b_k": None, "valid": None, "mode": mode,
                "reason": f"unhandled baseline mode {mode}"}
    return {
        "applicable": True, "status": "defined", "mode": mode,
        "b_k": np.asarray(b, dtype=np.float32),
        "valid": np.asarray(valid),
        "s_l": s_l.astype(np.float32),
        "s_l_valid": s_l_valid,
        "definition": definition,
        "repeats_area_conversion": False,
        "reference_field_units": "same unified field/load units as B",
    }


# ---------------------------------------------------------------------------
# Spatial split / region helpers
# ---------------------------------------------------------------------------
def spatial_region_split_field(F, region_mask, validity=None):
    """Split a dual-foot field F[T,2,H,W] (or [N,T,2,H,W]) by fixed m_H.

    Returns F_H=m_H F, F_notH=(1-m_H)F, summaries L_H/L_notH over space, the
    support/selection mask, and the original validity.  The intentional region
    selection mask is kept separate from missing/contact validity; no
    re-thresholding or component re-derivation is performed.
    """
    F = np.asarray(F, dtype=np.float32)
    if F.shape[-3] != 2 or F.ndim not in (4, 5):
        raise ValueError(f"Expected F[T,2,H,W] or [N,T,2,H,W], got {F.shape}")
    m = np.asarray(region_mask, dtype=bool)
    H, W = F.shape[-2], F.shape[-1]
    if m.shape == (H, W):
        m_b = np.broadcast_to(m, F.shape[-3:])
    elif m.shape == (2, H, W):
        m_b = np.broadcast_to(m, F.shape)
    elif F.ndim == 5 and m.shape == (F.shape[0], 2, H, W):
        m_b = m
    else:
        raise ValueError(
            f"region_mask shape {m.shape} incompatible with field {F.shape}; "
            f"expected ({H},{W}) or (2,{H},{W})")
    V = None if validity is None else np.asarray(validity, dtype=bool)
    if V is not None and V.shape != F.shape:
        raise ValueError(
            f"validity shape {V.shape} must equal field shape {F.shape}")
    Fin = np.where(V, F, 0.0) if V is not None else F
    selection_mask = ~m_b
    F_H = np.where(m_b, Fin, 0.0).astype(np.float32)
    F_notH = np.where(selection_mask, Fin, 0.0).astype(np.float32)
    L_H = F_H.sum(axis=(-2, -1)).astype(np.float32)
    L_notH = F_notH.sum(axis=(-2, -1)).astype(np.float32)
    return {
        "F_H": F_H, "F_notH": F_notH,
        "L_H": L_H, "L_notH": L_notH,
        "selection_mask": np.array(np.broadcast_to(selection_mask, F.shape),
                                   dtype=bool),
        "region_mask": np.array(np.broadcast_to(m_b, F.shape), dtype=bool),
        "validity": V,
        "support_domain_note": "selection_mask is an intentional support mask, "
                               "not missing/contact validity",
    }


# ---------------------------------------------------------------------------
# Treatment context and reference resolution
# ---------------------------------------------------------------------------
def _as_reference_list(ctx, N):
    """Return a list of N reference records (or None) from context.

    Single-reference list broadcast is intentionally not performed: callers
    must supply either one reference per sample or use the explicit
    ``ctx.reference`` override for a uniform reference object.  Samples with
    missing entries receive ``None`` (``missing_reference``), never another
    subject's reference.
    """
    if ctx.references_by_sample is not None:
        refs = list(ctx.references_by_sample)
        if len(refs) != N:
            raise ValueError(
                f"references_by_sample length {len(refs)} != N={N}; single "
                "reference broadcast is not allowed")
        return refs
    if ctx.reference is not None:
        if isinstance(ctx.reference, (list, tuple)):
            refs = list(ctx.reference)
            if len(refs) != N:
                raise ValueError(
                    f"reference list length {len(refs)} != N={N}; single "
                    "reference broadcast is not allowed")
            return refs
        return [ctx.reference] * N
    return [None] * N


def _reference_summary(ref, field_keys=("B", "s", "b_k")):
    if ref is None:
        return None
    out = {}
    for k, v in ref.items():
        if k in ("B", "V_B", "F_over_s", "q_B", "c_B", "K_B", "b_k",
                 "component_baselines", "component_baseline_valid"):
            if v is None:
                out[k] = None
            elif isinstance(v, dict):
                out[k] = {"keys": sorted(v.keys()),
                          "shapes": {kk: list(np.shape(vv))
                                     for kk, vv in v.items()}}
            else:
                arr = np.asarray(v)
                out[k] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
        else:
            out[k] = v
    return out


class TreatmentContext:
    """Inputs required by component treatments.

    All reference-like inputs are explicit; absent references produce
    ``missing_reference`` / ``not_applicable`` rather than fabricated zeros.
    """

    def __init__(self, sensor=None, reference=None, references_by_sample=None,
                 s=None, b_k=None, region_mask=None, region_name=None,
                 region_masks_by_component=None,
                 region_removed_by_component=None,
                 frame_total_L=None, raw_field_F=None, raw_field_V=None,
                 weight_by_sample=None, weight_unit=None,
                 weight_condition=None, coordinate_params=None,
                 zscore_eps=None, phase_steps=16, event_intervals=None,
                 event_source=None, reference_features=None,
                 shared_split_id=None, reference_protocol=None,
                 dt=None, hz=None, residual_quantity=None,
                 extra=None):
        self.sensor = sensor
        self.reference = reference
        self.references_by_sample = references_by_sample
        self.s = s
        self.b_k = b_k
        self.region_mask = region_mask
        self.region_name = region_name
        self.region_masks_by_component = region_masks_by_component
        self.region_removed_by_component = region_removed_by_component
        self.frame_total_L = frame_total_L
        self.raw_field_F = raw_field_F
        self.raw_field_V = raw_field_V
        self.weight_by_sample = weight_by_sample
        self.weight_unit = weight_unit
        self.weight_condition = weight_condition
        self.coordinate_params = coordinate_params
        self.zscore_eps = zscore_eps
        self.phase_steps = int(phase_steps)
        self.event_intervals = event_intervals
        self.event_source = event_source
        self.reference_features = reference_features
        self.shared_split_id = shared_split_id
        self.reference_protocol = reference_protocol
        self.dt = dt
        self.hz = hz
        self.residual_quantity = residual_quantity
        self.extra = extra or {}
        if self.sensor is not None and self.hz is None:
            self.hz = self.sensor.get("hz")
        if self.dt is None and self.hz is not None:
            self.dt = 1.0 / float(self.hz)


def as_context(ctx):
    if ctx is None:
        return TreatmentContext()
    if isinstance(ctx, TreatmentContext):
        return ctx
    if isinstance(ctx, dict):
        return TreatmentContext(**ctx)
    raise TypeError("context must be TreatmentContext, dict, or None")


def _broadcast_ref_to_shape(ref, X_shape, name="reference"):
    """Broadcast a sample-less or per-sample reference array to X_shape."""
    a = np.asarray(ref)
    if a.shape == X_shape:
        return a
    if a.ndim == len(X_shape) - 1 and a.shape == X_shape[1:]:
        return np.broadcast_to(a[None], X_shape)
    if a.ndim == 1 and a.shape[0] == X_shape[0]:
        shp = (a.shape[0],) + (1,) * (len(X_shape) - 1)
        return np.broadcast_to(a.reshape(shp), X_shape)
    # scalar
    if a.ndim == 0:
        return np.broadcast_to(a, X_shape)
    try:
        return np.broadcast_to(a, X_shape)
    except ValueError as exc:
        raise ValueError(
            f"{name} shape {a.shape} cannot broadcast to output shape "
            f"{X_shape}") from exc


def _s_array_from_ctx(ctx, N, component_id=None):
    """Resolve per-sample static reference amplitude s [N] and validity."""
    if ctx.s is not None:
        s = np.asarray(ctx.s, dtype=np.float64)
        if s.ndim == 0:
            s = np.full((N,), float(s))
        elif s.ndim == 1 and len(s) == 1 and N > 1:
            s = np.full((N,), float(s[0]))
        elif s.ndim != 1 or len(s) != N:
            raise ValueError(f"s must be scalar or [N], got {s.shape}")
        return s, np.isfinite(s) & (s > 0)
    refs = _as_reference_list(ctx, N)
    if all(r is None for r in refs):
        return None, np.zeros((N,), dtype=bool)
    s = np.full((N,), np.nan, dtype=np.float64)
    valid = np.zeros((N,), dtype=bool)
    any_ref = False
    for i, r in enumerate(refs):
        if r is None:
            continue
        any_ref = True
        if not isinstance(r, dict):
            continue
        rv = r.get("valid", True)
        if "s" in r and r["s"] is not None:
            try:
                sv = float(r["s"])
            except (TypeError, ValueError):
                continue
            if bool(rv) and np.isfinite(sv) and sv > 0:
                s[i] = sv
                valid[i] = True
        elif r.get("B") is not None:
            B = np.asarray(r["B"], dtype=np.float64)
            if B.shape[0] == 2 and np.isfinite(B).all():
                sv = float(B.sum())
                if bool(rv) and sv > 0:
                    s[i] = sv
                    valid[i] = True
    if not any_ref:
        return None, valid
    return s, valid


def _baseline_from_ctx(ctx, component_id, X, spec):
    """Resolve b_k aligned to X shape from explicit refs or B fields."""
    N = X.shape[0]
    # Explicit pre-aligned baseline dict/array
    if ctx.b_k is not None:
        if isinstance(ctx.b_k, dict):
            if component_id in ctx.b_k:
                val = ctx.b_k[component_id]
            elif "b_k" in ctx.b_k:
                val = ctx.b_k["b_k"]
            else:
                return None, None, {"reason": "b_k dict has no component key"}
            if isinstance(val, dict):
                b = val.get("value", val.get("b_k"))
                vb = val.get("valid")
                src = {k: v for k, v in val.items()
                       if k not in ("value", "b_k", "valid")}
            else:
                b, vb, src = val, None, {}
            if b is None:
                return None, None, {"reason": "explicit b_k is None"}
            bb = _broadcast_ref_to_shape(b, X.shape, "b_k")
            if vb is None:
                vmask = np.ones(X.shape, dtype=bool)
            else:
                vmask = _broadcast_ref_to_shape(np.asarray(vb, bool),
                                               X.shape, "b_k_valid")
            return bb.astype(np.float64), vmask, {
                "source": src or "context.b_k explicit", **src}
        else:
            bb = _broadcast_ref_to_shape(ctx.b_k, X.shape, "b_k")
            return bb.astype(np.float64), np.ones(X.shape, dtype=bool), {
                "source": "context.b_k explicit array"}
    refs = _as_reference_list(ctx, N)
    sensor = ctx.sensor
    T = X.shape[1] if spec.get("output_config") in (
        "time_curve", "spatiotemporal_field") else None
    dt = ctx.dt
    if dt is None and spec.get("params"):
        dt = spec["params"].get("dt")
    # precomputed component_baselines dict in reference(s)
    if all(r is not None and isinstance(r, dict) for r in refs):
        has_pre = all(
            (r.get("component_baselines") or {}).get(component_id) is not None
            for r in refs)
        if has_pre:
            vals = []
            vms = []
            for r in refs:
                vals.append(_broadcast_ref_to_shape(
                    r["component_baselines"][component_id], X.shape[1:],
                    "component_baseline"))
                v = (r.get("component_baseline_valid") or {}).get(component_id)
                if v is None:
                    v = np.ones(np.shape(vals[-1]), dtype=bool)
                vms.append(_broadcast_ref_to_shape(
                    np.asarray(v, bool), np.shape(vals[-1]),
                    "component_baseline_valid"))
            b = np.stack(vals, axis=0)
            vm = np.stack(vms, axis=0)
            bb = _broadcast_ref_to_shape(b, X.shape, "component_baseline")
            vmask = _broadcast_ref_to_shape(vm, X.shape,
                                            "component_baseline_valid")
            return bb, vmask, {
                "source": "reference.component_baselines precomputed",
                "reference_id": refs[0].get("reference_id",
                                             refs[0].get("recording_id")),
            }
    # derive from B per sample
    can_derive = any(r is not None and isinstance(r, dict) and
                     r.get("B") is not None for r in refs)
    if not can_derive:
        return None, None, {
            "reason": "no static reference field/component baseline available"}
    vals, vms = [], []
    first_info = None
    for i, r in enumerate(refs):
        if r is None or not isinstance(r, dict) or r.get("B") is None or not \
                bool(r.get("valid", True)):
            vals.append(None)
            vms.append(None)
            continue
        der = derive_reference_component_baseline(
            component_id, r["B"], r.get("V_B"), sensor=sensor, T=T, dt=dt)
        if not der["applicable"]:
            if first_info is None:
                first_info = der
            vals.append(None)
            vms.append(None)
            continue
        b = np.asarray(der["b_k"], dtype=np.float32)
        # verify tail shape matches X.shape[1:]
        if b.shape != X.shape[1:]:
            return None, None, {
                "status": "not_applicable",
                "reason": f"reference baseline shape {b.shape} != component "
                          f"shape {X.shape[1:]}"}
        v = np.asarray(der["valid"], dtype=bool)
        if v.ndim == 1 and v.shape[0] == 2:
            out_cfg = spec.get("output_config")
            tail = X.shape[1:]
            if out_cfg == "spatiotemporal_field" and len(tail) == 4:
                vb = np.broadcast_to(v[None, :, None, None], tail)
            elif out_cfg == "static_field" and len(tail) == 3:
                vb = np.broadcast_to(v[:, None, None], tail)
            elif out_cfg == "time_curve" and len(tail) >= 2:
                if len(tail) >= 2 and tail[1] == 2:
                    vb = np.broadcast_to(
                        v.reshape((1, 2) + (1,) * (len(tail) - 2)), tail)
                else:
                    vb = np.ones(tail, dtype=bool)
            elif out_cfg == "low_dim":
                if tail == (2,):
                    vb = v
                elif len(tail) >= 2 and tail[0] == 2:
                    vb = np.broadcast_to(
                        v.reshape((2,) + (1,) * (len(tail) - 1)), tail)
                else:
                    vb = np.ones(tail, dtype=bool)
            elif tail == (2,):
                vb = v
            else:
                vb = np.ones(tail, dtype=bool)
        else:
            try:
                vb = np.broadcast_to(v, X.shape[1:])
            except ValueError:
                vb = np.ones(X.shape[1:], dtype=bool)
        vals.append(b)
        vms.append(vb)
        if first_info is None:
            first_info = der
    if all(v is None for v in vals):
        info = first_info or {}
        return None, None, {
            "status": info.get("status", "missing_reference"),
            "reason": info.get("reason", "no valid reference baseline"),
            **{k: v for k, v in info.items()
               if k not in ("b_k", "valid", "status", "reason")},
        }
    # if some samples lack valid reference -> local invalid validity mask
    any_for_shape = next(v for v in vals if v is not None)
    b = np.zeros((N,) + tuple(any_for_shape.shape), dtype=np.float64)
    vm = np.zeros(b.shape, dtype=bool)
    for i, v in enumerate(vals):
        if v is not None:
            b[i] = v
            vm[i] = vms[i]
    info = {
        "source": "derived from reference B with phi_k(B_I; eta_k)",
        "definition": (first_info or {}).get("definition"),
        "mode": (first_info or {}).get("mode"),
        "repeats_area_conversion": False,
        "reference_units": (first_info or {}).get(
            "reference_field_units", "same unified field units as B"),
    }
    return b, vm, info


def _context_region_mask(ctx, component_id, params):
    m = params.get("region_mask") if params else None
    if m is None:
        m = ctx.region_mask
    if m is None and ctx.region_masks_by_component:
        m = ctx.region_masks_by_component.get(component_id)
    if m is None and ctx.region_masks_by_component is None and \
            component_id == "field.region":
        pass
    return m


def _broadcast_spatial_mask(mask, X, output_config):
    m = np.asarray(mask, dtype=bool)
    if output_config == "spatiotemporal_field" and X.ndim == 5:
        N, T, C, H, W = X.shape
        if m.shape == (H, W):
            return np.broadcast_to(m[None, None, None], X.shape)
        if m.shape == (2, H, W):
            return np.broadcast_to(m[None, None], X.shape)
        if m.shape == X.shape:
            return m
        if m.shape == (N, 2, H, W):
            return np.broadcast_to(m[:, None], X.shape)
    if output_config == "static_field" and X.ndim == 4:
        N, C, H, W = X.shape
        if m.shape == (H, W):
            return np.broadcast_to(m[None, None], X.shape)
        if m.shape == (2, H, W):
            return np.broadcast_to(m[None], X.shape)
        if m.shape == X.shape:
            return m
    if m.shape == X.shape:
        return m
    try:
        return np.broadcast_to(m, X.shape)
    except ValueError as exc:
        raise ValueError(
            f"region mask shape {m.shape} incompatible with component shape "
            f"{X.shape}") from exc


def _broadcast_foot_time(L, X, mode):
    L = np.asarray(L)
    if mode == "field":
        if L.ndim != 3:
            raise ValueError(f"frame total L must be [N,T,2], got {L.shape}")
        return L[:, :, :, None, None]
    if mode == "region":
        if L.ndim != 3:
            raise ValueError(f"frame total L must be [N,T,2], got {L.shape}")
        return L[:, :, :, None]
    if mode == "peak":
        if L.ndim != 3:
            raise ValueError(f"frame total L must be [N,T,2], got {L.shape}")
        return L
    if mode == "total_degenerate":
        return L
    raise ValueError(f"unknown N_L broadcast mode {mode}")


def _frame_total_ctx(ctx, N, T, X):
    if ctx.frame_total_L is not None:
        L = np.asarray(ctx.frame_total_L, dtype=np.float64)
        if L.ndim == 2 and L.shape == (N, T):
            L = np.stack([L, L], axis=-1)
        if L.shape != (N, T, 2):
            raise ValueError(
                f"frame_total_L must be [N,T,2], got {L.shape} vs "
                f"{(N, T, 2)}")
        return L, {
            "source": "context.frame_total_L (original per-foot total curve)",
            "unit_reference": "original load_unit",
        }
    if ctx.raw_field_F is not None:
        F = np.asarray(ctx.raw_field_F, dtype=np.float64)
        if F.ndim != 5 or F.shape[1] != T or F.shape[0] != N or \
                F.shape[2] != 2:
            raise ValueError(
                f"raw_field_F must be [N,T,2,H,W], got {F.shape}")
        V = ctx.raw_field_V
        if V is not None:
            V = np.asarray(V, dtype=bool)
            F = np.where(V, F, 0.0)
        L = F.sum(axis=(3, 4))
        return L, {
            "source": "derived from context.raw_field_F original window total "
                      "L_l(t)=sum_i F_{l i}(t)",
            "unit_reference": "same field/load unit as raw_field_F",
        }
    return None, {"reason": "original per-frame foot total L_l(t) reference "
                            "unavailable (provide frame_total_L or "
                            "raw_field_F)"}


def _resolve_event_intervals(ctx, N, T):
    """Resolve complete-event intervals for N samples, 2 feet.

    Expected dict keys i0, i1, valid [N,2], durations [N,2], t_on [N,2],
    invalid_reason_code [N,2].  Missing context yields None.
    """
    ev = ctx.event_intervals
    if ev is None:
        return None, {"reason": "complete-event intervals/reference unavailable"}
    if not isinstance(ev, dict):
        raise TypeError("event_intervals must be a dict")
    valid = np.asarray(ev.get("valid"), dtype=bool)
    if valid.shape != (N, 2):
        raise ValueError(
            f"event_intervals['valid'] must be [{N},2], got {valid.shape}")
    i0 = np.asarray(ev.get("i0", np.zeros((N, 2), dtype=np.int64)),
                    dtype=np.int64)
    i1 = np.asarray(ev.get("i1", np.zeros((N, 2), dtype=np.int64)),
                    dtype=np.int64)
    hz = ev.get("hz", ctx.hz)
    dt = ev.get("dt", None)
    if dt is None:
        if hz is None:
            raise ValueError("event_intervals requires dt or hz")
        dt = 1.0 / float(hz)
    dt = float(dt)
    if "t_on" in ev and ev["t_on"] is not None:
        t_on = np.asarray(ev["t_on"], dtype=np.float64)
    else:
        t_on = i0.astype(np.float64) * dt
    if "durations" in ev and ev["durations"] is not None:
        durations = np.asarray(ev["durations"], dtype=np.float64)
    else:
        durations = (i1 - i0).astype(np.float64) * dt
    reason = ev.get("invalid_reason_code")
    if reason is None:
        reason = np.where(valid, 0, 1).astype(np.int8)
    reason = np.asarray(reason, dtype=np.int8)
    # extra completeness check: valid requires nonzero duration and in range
    valid2 = valid & (durations > 0) & (i0 >= 0) & (i1 < T) & (i1 > i0)
    return {
        "valid": valid2, "i0": i0, "i1": i1, "t_on": t_on,
        "durations": durations, "invalid_reason_code": reason,
        "dt": dt, "hz": 1.0 / dt if dt > 0 else None,
        "source": ctx.event_source or "context.event_intervals",
    }, None


def complete_event_intervals_from_mask(foot_contact_mask, hz,
                                       already_complete=None):
    """Complete single-event intervals from foot contact mask [N,T,2].

    Reason codes: 0 valid complete single event; 1 no contact; 2 multiple
    contacts; 3 zero duration/single frame; 4 truncated at window boundary
    (contact on first or last frame).  Multi-segment, no-contact, truncated and
    zero-duration events are never merged, smoothed, filled or longest-run
    selected.  If ``already_complete`` marks truncated flags from an existing
    event detector, those are also invalidated.
    """
    M = np.asarray(foot_contact_mask, dtype=bool)
    if M.ndim != 3 or M.shape[2] != 2:
        raise ValueError(f"Expected foot contact mask [N,T,2], got {M.shape}")
    N, T, _ = M.shape
    dt = 1.0 / float(hz)
    # contiguous run count along time axis 1
    prev = np.concatenate([np.zeros((N, 1, 2), dtype=bool), M[:, :-1]],
                          axis=1)
    starts = M & ~prev
    n_contacts = starts.sum(axis=1).astype(np.int32)
    has = M.any(axis=1)
    i0 = np.where(has, np.argmax(M, axis=1), 0).astype(np.int64)
    i1 = np.where(has, T - 1 - np.argmax(M[:, ::-1], axis=1),
                  0).astype(np.int64)
    durations = (i1 - i0).astype(np.float64) * dt
    t_on = i0.astype(np.float64) * dt
    single = has & (n_contacts == 1)
    boundary = (M[:, 0] | M[:, -1]) & has
    reason = np.zeros((N, 2), dtype=np.int8)
    reason[~has] = 1
    reason[n_contacts > 1] = 2
    reason[single & (i1 <= i0)] = 3
    reason[single & (i1 > i0) & boundary] = 4
    valid = (reason == 0)
    if already_complete is not None:
        ac = np.asarray(already_complete, dtype=bool)
        if ac.shape == (N, 2):
            valid = valid & ac
            reason[(reason == 0) & (~ac)] = 4
    return {
        "valid": valid, "i0": i0, "i1": i1, "t_on": t_on,
        "durations": durations, "invalid_reason_code": reason,
        "n_contacts": n_contacts, "dt": dt, "hz": float(hz),
        "event_scope": "complete_single_contact_event",
        "truncation_policy": "contact_on_window_boundary_invalid_reason_4",
    }


def event_intervals_from_component_context(ctx, T=None):
    """Compute complete-event intervals from a tactile ComponentContext.

    Uses only the raw contact mask/event metadata; multi-contact and boundary
    truncated events are invalidated for the complete-event treatments (legacy
    ``norm.phase_field`` keeps its historical regression behavior separately).
    """
    fe = ctx.foot_events()
    T_use = int(T if T is not None else ctx.T)
    fe_stricter = complete_event_intervals_from_mask(
        fe["M_foot"], ctx.hz,
        already_complete=None)
    # keep original no/multi/zero reason distinctions where applicable
    reason = fe_stricter["invalid_reason_code"].copy()
    n_orig = np.asarray(fe["n_contacts"])
    reason[(n_orig > 1)] = 2
    has = np.asarray(fe["has_contact"])
    reason[~has] = 1
    valid = fe_stricter["valid"]
    return {
        "valid": valid,
        "i0": fe_stricter["i0"],
        "i1": fe_stricter["i1"],
        "t_on": fe_stricter["t_on"],
        "durations": fe_stricter["durations"],
        "invalid_reason_code": reason,
        "n_contacts": n_orig,
        "dt": ctx.dt,
        "hz": ctx.hz,
        "event_scope": "complete_single_contact_event",
    }


# ---------------------------------------------------------------------------
# Result / metadata helpers
# ---------------------------------------------------------------------------
def _safe_meta_scalar(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _safe_meta_scalar(vv) for k, vv in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe_meta_scalar(x) for x in v]
    return v


def _reference_meta(ctx, extra=None):
    out = {"protocol": ctx.reference_protocol}
    if ctx.reference is not None and isinstance(ctx.reference, dict):
        ref = ctx.reference
        keep = (
            "source", "condition", "subject", "wear_condition",
            "recording_id", "reference_id", "units", "valid", "status",
            "reason", "frame_start", "frame_end", "time_start_s",
            "time_end_s", "selection_params", "source_objects_recorded_separately",
            "duplicate_copies_are_not_independent_static_samples",
            "definition", "independent_of_instance",
            "is_formal_independent_static_reference", "array_key",
            "source_paths", "partial_validity", "valid_fraction",
        )
        for k in keep:
            if k in ref:
                out[k] = _safe_meta_scalar(ref[k])
        if "s" in ref and ref["s"] is not None:
            out["s"] = _safe_meta_scalar(ref["s"])
        for k in ("B", "F_over_s", "q_B", "c_B", "K_B"):
            if ref.get(k) is not None:
                out[f"{k}_shape"] = list(np.shape(ref[k]))
    elif ctx.references_by_sample is not None:
        refs = list(ctx.references_by_sample)
        out["n_references"] = len(refs)
        out["reference_ids"] = [
            (r.get("reference_id") or r.get("recording_id"))
            if isinstance(r, dict) else None for r in refs[:16]]
        out["conditions"] = [
            _safe_meta_scalar(r.get("condition"))
            if isinstance(r, dict) else None for r in refs[:16]]
        out["valid_flags"] = [
            bool(r.get("valid", False)) if isinstance(r, dict) else False
            for r in refs[:64]]
        s_vals = []
        for r in refs[:64]:
            if isinstance(r, dict) and r.get("s") is not None:
                s_vals.append(_safe_meta_scalar(r.get("s")))
        if s_vals:
            out["s_per_sample_or_reference"] = s_vals
        out["note"] = ("references_by_sample may share one physical static "
                       "fragment across several dynamic windows; duplicates "
                       "are mappings, not independent static observations")
    if extra:
        out.update(_safe_meta_scalar(extra))
    return out


def _make_result(component_id, treatment_id, status, X_tilde, V_tilde, refs,
                 removed, formula, params, ctx, reference_info, axes,
                 restore_formula, exact, approximate, reason,
                 amplitude_degree=None, extra=None):
    assert status in STATUSES, status
    N_total = int(np.size(V_tilde)) if V_tilde is not None else 0
    N_valid = int(np.asarray(V_tilde, bool).sum()) if V_tilde is not None \
        else 0
    meta = {
        "component_id": component_id,
        "treatment_id": treatment_id,
        "treatment_name": TREATMENT_SPECS[treatment_id]["name"],
        "status": status,
        "formula": formula,
        "params": _safe_meta_scalar(params or {}),
        "reference": reference_info,
        "reference_source": (reference_info or {}).get("source")
        if isinstance(reference_info, dict) else None,
        "reference_units": (reference_info or {}).get("units")
        if isinstance(reference_info, dict) else None,
        "reference_available_conditions": (reference_info or {}).get(
            "valid", None) if isinstance(reference_info, dict) else None,
        "action_axes_broadcast": axes,
        "output_validity": {
            "n_valid": N_valid,
            "n_total": N_total,
            "validity_preserved": None if V_tilde is None else
            "V_tilde is output validity; intentional exclusion masks kept "
            "separately",
            "output_shape": None if X_tilde is None else list(X_tilde.shape),
        },
        "removed_quantities": {
            k: {"shape": list(np.shape(v)),
                "dtype": str(np.asarray(v).dtype)}
            for k, v in (removed or {}).items()
        },
        "removed_quantity_keys": sorted((removed or {}).keys()),
        "restore_formula": restore_formula,
        "restore_exact": bool(exact),
        "restore_approximately": bool(approximate),
        "applicability_reason": reason,
        "amplitude_degree": amplitude_degree,
        "shared_split_id": (ctx.shared_split_id if ctx is not None else None),
    }
    if extra:
        meta.update(_safe_meta_scalar(extra))
    return {
        "treatment_id": treatment_id,
        "component_id": component_id,
        "status": status,
        "applied": status in ("applied", "identity", "degenerate"),
        "X_tilde": X_tilde,
        "V_tilde": V_tilde,
        "removed": removed or {},
        "refs": refs or {},
        "meta": meta,
        "formula": formula,
        "restore": {
            "formula": restore_formula,
            "exact": bool(exact),
            "approximate": bool(approximate),
            "refs_keys": sorted((refs or {}).keys()),
        },
        "reason": reason,
    }


def _zero_status(status, X_tilde, V_tilde, reason="constant_zero_output"):
    if status == "applied" and X_tilde is not None and V_tilde is not None:
        V = np.asarray(V_tilde, dtype=bool)
        if V.any():
            if bool(np.all(np.asarray(X_tilde)[V] == 0)):
                return "degenerate", reason
        else:
            return "degenerate", "no_valid_output_observations"
    return status, reason


def _invalid_result(component_id, tid, status, reason, ctx, params, axes,
                    reference_info=None, amplitude_degree=None, extra=None,
                    restore_formula="not_available"):
    return _make_result(
        component_id, tid, status, None, None, {}, {},
        TREATMENT_SPECS[tid]["description"], params, ctx,
        reference_info or _reference_meta(ctx), axes, restore_formula,
        False, False, reason, amplitude_degree=amplitude_degree, extra=extra)


# ---------------------------------------------------------------------------
# N0 identity
# ---------------------------------------------------------------------------
def _apply_N0(cid, X, V, spec, ctx, params):
    X_out = np.array(X, copy=True)
    return _make_result(
        cid, "N0", "identity", X_out, V.copy(), {}, {},
        "X_tilde = X", params, ctx, _reference_meta(ctx),
        {"axes": "all unchanged", "broadcast": "none"},
        "X = X_tilde", True, False,
        "identity treatment is the common comparison control for all objects")


# ---------------------------------------------------------------------------
# N_s remove static amplitude scale
# ---------------------------------------------------------------------------
def _apply_N_s(cid, X, V, spec, ctx, params):
    rec = amplitude_degree_record(cid)
    d = rec["amplitude_degree"]
    axes = {"axes": "scalar scale per reference condition; broadcast over all "
                    "non-batch axes", "broadcast": "s^{d_k} per sample/condition"}
    if d is None:
        return _invalid_result(
            cid, "N_s", "not_applicable",
            rec["reason"] + ": binary/event/threshold-derived quantities are not "
            "mechanically divided by s", ctx, params, axes,
            amplitude_degree=d, extra={"amplitude_degree_record": rec})
    N = X.shape[0]
    s_check, s_valid_check = _s_array_from_ctx(ctx, N, cid)
    if s_check is None or not bool(s_valid_check.any()):
        return _invalid_result(
            cid, "N_s", "missing_reference",
            "positive static reference amplitude s is unavailable; no zero "
            "reference fabricated", ctx, params, axes,
            amplitude_degree=d, extra={"amplitude_degree_record": rec})
    if int(d) == 0:
        X_out = np.array(X, copy=True)
        return _make_result(
            cid, "N_s", "identity", X_out, V.copy(), {"d_k": d}, {},
            "X_tilde = X / s^0 = X", params, ctx, _reference_meta(ctx),
            axes, "X = s^0 X_tilde = X_tilde", True, False,
            "amplitude degree d_k=0: static scale removal is identity",
            amplitude_degree=d, extra={"amplitude_degree_record": rec})
    N = X.shape[0]
    s, s_valid = _s_array_from_ctx(ctx, N, cid)
    if s is None or not bool(s_valid.any()):
        return _invalid_result(
            cid, "N_s", "missing_reference",
            "positive static reference amplitude s is unavailable; no zero "
            "reference fabricated", ctx, params, axes,
            amplitude_degree=d, extra={"amplitude_degree_record": rec})
    s_safe = np.where(s_valid, s, 1.0)
    shp = (N,) + (1,) * (X.ndim - 1)
    s_b = s_safe.reshape(shp)
    s_pow = np.power(s_b, float(d))
    V_out = np.asarray(V, dtype=bool) & s_valid.reshape(shp)
    Xf = np.asarray(X, dtype=np.float64)
    X_out = np.where(V_out, Xf / s_pow, 0.0).astype(np.float32)
    status, reason = _zero_status(
        "applied", X_out, V_out, "constant_zero_output_after_static_scale")
    if not bool(V_out.any()):
        status, reason = "missing_reference", "no sample has valid positive s"
    refs = {
        "s": s.astype(np.float32),
        "s_valid": s_valid.astype(bool),
        "d_k": int(d),
        "s_power": np.where(s_valid, np.power(s_safe, float(d)),
                            0.0).astype(np.float32),
        "n_missing_reference_samples": int((~s_valid).sum()),
    }
    removed = {"reference_scale_s": s.astype(np.float32),
               "reference_scale_s_valid": s_valid.astype(bool)}
    extra = {
        "amplitude_degree_record": rec,
        "missing_reference_samples": np.where(~s_valid)[0].tolist(),
        "shared_fixed_s": bool(ctx.references_by_sample is None and
                               ctx.reference is not None) or s.ndim == 1,
    }
    return _make_result(
        cid, "N_s", status, X_out, V_out, refs, removed,
        "X_tilde = X / s^{d_k}", params, ctx, _reference_meta(ctx),
        axes, "X = s^{d_k} * X_tilde", True, False, reason,
        amplitude_degree=d, extra=extra)


# ---------------------------------------------------------------------------
# N_B remove static baseline
# ---------------------------------------------------------------------------
def _apply_N_B(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    mode = prop.get("static_baseline_mode")
    axes = {"axes": "same-type reference baseline b_k aligned/broadcast to "
                    "target shape", "broadcast": mode}
    if mode is None or spec.get("kind", "continuous") != "continuous":
        return _invalid_result(
            cid, "N_B", "not_applicable",
            "no same-type continuous static baseline is defined for this "
            "component (binary/event/threshold-derived)", ctx, params, axes)
    b, vmask, info = _baseline_from_ctx(ctx, cid, X, spec)
    if b is None:
        status = info.get("status", "missing_reference")
        if status not in ("missing_reference", "not_applicable"):
            status = "missing_reference"
        return _invalid_result(
            cid, "N_B", status, info.get("reason", "static baseline b_k "
                                                   "unavailable"),
            ctx, params, axes, extra={"baseline_info": info})
    V_out = np.asarray(V, dtype=bool) & np.asarray(vmask, dtype=bool)
    Xf = np.asarray(X, dtype=np.float64)
    X_out = np.where(V_out, Xf - b, 0.0).astype(np.float32)
    valid_samples = np.any(V_out, axis=tuple(range(1, V_out.ndim))) \
        if V_out.ndim > 1 else V_out
    status, reason = _zero_status(
        "applied", X_out, V_out, "constant_zero_residual_equals_baseline")
    if not bool(V_out.any()):
        status = "missing_reference"
        reason = "no valid samples have a valid aligned static baseline"
    b32 = np.where(vmask, b, 0.0).astype(np.float32)
    refs = {
        "b_k": b32,
        "b_k_valid": np.asarray(vmask, dtype=bool),
        "definition": info.get("definition"),
        "baseline_mode": mode,
        "s_l": info.get("s_l"),
    }
    removed = {"baseline_b_k": b32, "baseline_valid": np.asarray(vmask, bool)}
    extra = {
        "baseline_info": info,
        "baseline_shape_broadcast": list(b32.shape),
        "residual_allows_negative": True,
        "residual_does_not_inherit_nonnegativity_or_probability_semantics": True,
        "n_missing_baseline_samples": int(np.sum(
            ~np.any(np.asarray(vmask, bool), axis=tuple(
                range(1, np.asarray(vmask).ndim)))
            if np.asarray(vmask).ndim > 1 else (~np.asarray(vmask, bool)))),
    }
    return _make_result(
        cid, "N_B", status, X_out, V_out, refs, removed,
        "X_tilde = X - b_k", params, ctx, _reference_meta(ctx),
        axes, "X = b_k + X_tilde", True, False, reason,
        extra=extra)


# ---------------------------------------------------------------------------
# Region helpers for N_H
# ---------------------------------------------------------------------------
def _compute_region_removed_total(ctx, X, cid, N, T, mask):
    # explicit precomputed removed quantity for this component
    if ctx.region_removed_by_component is not None and \
            cid in ctx.region_removed_by_component:
        return np.asarray(ctx.region_removed_by_component[cid],
                          dtype=np.float64), "context precomputed removed"
    if ctx.raw_field_F is not None:
        F = np.asarray(ctx.raw_field_F, dtype=np.float64)
        if F.shape[:3] != (N, T, 2):
            raise ValueError(
                f"raw_field_F shape {F.shape} incompatible with X {X.shape}")
        H, W = F.shape[-2], F.shape[-1]
        m = _broadcast_spatial_mask(mask, F, "spatiotemporal_field")
        V = ctx.raw_field_V
        if V is not None:
            F = np.where(np.asarray(V, bool), F, 0.0)
        L_H = np.where(m, F, 0.0).sum(axis=(-2, -1))
        return L_H, "derived from original raw field sum over region m_H"
    return None, "regional total reference L_H unavailable (requires original " \
                 "raw field or precomputed region_removed_by_component)"


def _apply_N_H(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    mode = prop.get("region_mode")
    mask = _context_region_mask(ctx, cid, params)
    axes = {"axes": "fixed spatial layout region mask m_H", "broadcast": mode}
    if mode is None:
        return _invalid_result(
            cid, "N_H", "not_applicable",
            "spatial region exclusion is not defined for this compressed "
            "object (COP/spatial moment/event/summary without spatial axis); "
            "derive a regional version separately", ctx, params, axes)
    if mask is None:
        return _invalid_result(
            cid, "N_H", "missing_reference",
            "fixed spatial region mask m_H is unavailable", ctx, params, axes)
    X = np.asarray(X)
    N = X.shape[0]
    if mode == "spatial_field":
        m = _broadcast_spatial_mask(mask, X, spec.get("output_config"))
        info_out = np.asarray(V, dtype=bool)
        selection_mask = ~m
        Xf = np.where(info_out, X, 0.0)
        X_H = np.where(m, Xf, 0.0).astype(np.float32)
        X_out = np.where(selection_mask, Xf, 0.0).astype(np.float32)
        V_out = info_out.copy()
        status, reason = _zero_status(
            "applied", X_out, V_out, "constant_zero_after_region_exclusion")
        refs = {
            "region_mask": np.asarray(m, dtype=bool),
            "selection_mask": np.asarray(selection_mask, dtype=bool),
            "region_name": ctx.region_name or params.get("region_name"),
            "support_domain_note": "intentional region mask / support domain "
                                   "kept separate from V_k missing/contact "
                                   "validity; original layout and V_k "
                                   "preserved",
            "removed_quantity_key": "X_region_removed",
        }
        removed = {"X_region_removed": X_H}
        refs["X_region_removed"] = X_H
        extra = {
            "selection_mask_recorded": True,
            "validity_unchanged": True,
            "implicit_rethreshold_or_rederive": False,
            "removed_quantity_shape": list(X_H.shape),
        }
    elif mode == "total_additive":
        if cid != "load.total":
            return _invalid_result(
                cid, "N_H", "not_applicable",
                "additive total region exclusion not defined for this component",
                ctx, params, axes)
        T = X.shape[1]
        L_H, src = _compute_region_removed_total(ctx, X, cid, N, T, mask)
        if L_H is None:
            return _invalid_result(
                cid, "N_H", "missing_reference", src, ctx, params, axes)
        L_H = np.asarray(L_H, dtype=np.float64)
        if L_H.shape != X.shape:
            return _invalid_result(
                cid, "N_H", "not_applicable",
                f"regional total shape {L_H.shape} != component shape "
                f"{X.shape}", ctx, params, axes)
        V_out = np.asarray(V, dtype=bool).copy()
        X_out = np.where(V_out, np.asarray(X, np.float64) - L_H,
                         0.0).astype(np.float32)
        L_H32 = np.where(V_out, L_H, 0.0).astype(np.float32)
        status, reason = _zero_status(
            "applied", X_out, V_out, "constant_zero_after_region_exclusion")
        refs = {
            "region_mask": np.asarray(mask, dtype=bool),
            "removed_quantity_key": "removed_region_total",
            "reference_source": src,
            "L_negH_definition": "L_notH = L - L_H",
            "region_name": ctx.region_name or params.get("region_name"),
        }
        removed = {"removed_region_total_L_H": L_H32}
        refs["removed_region_total_L_H"] = L_H32
        extra = {
            "total_recovery": "L = L_notH + L_H",
            "reference_source": src,
        }
    elif mode == "region_vector":
        sensor = ctx.sensor
        rm = None
        if sensor is not None and sensor.get("region_masks") is not None:
            rm = np.asarray(sensor["region_masks"], dtype=bool)
        if rm is None:
            return _invalid_result(
                cid, "N_H", "missing_reference",
                "region layout masks unavailable for aggregated region-vector "
                "component", ctx, params, axes)
        R = rm.shape[0]
        if X.shape[-1] != R:
            return _invalid_result(
                cid, "N_H", "not_applicable",
                f"component region axis {X.shape[-1]} != layout R={R}",
                ctx, params, axes)
        m_full = np.asarray(mask, dtype=bool)
        if m_full.shape == (rm.shape[1], rm.shape[2]):
            m_b = np.broadcast_to(m_full, rm.shape)
        elif m_full.shape == rm.shape:
            m_b = m_full
        else:
            return _invalid_result(
                cid, "N_H", "not_applicable",
                f"region mask shape {m_full.shape} incompatible with layout "
                f"regions {rm.shape}", ctx, params, axes)
        # exact representability: every layout region is either fully selected
        # or fully excluded by m_H
        selected = []
        any_partial = False
        for r in range(R):
            m_r = m_b[r] if np.ndim(m_b) == 3 else m_b
            inter = bool(np.any(m_r & rm[r]))
            if inter and np.array_equal(m_r & rm[r], rm[r]):
                selected.append(True)
            elif inter:
                any_partial = True
                selected.append(False)
            else:
                selected.append(False)
        if any_partial:
            return _invalid_result(
                cid, "N_H", "not_applicable",
                "fixed region mask cuts through aggregated layout regions; "
                "cannot act without re-deriving regional loads from the field",
                ctx, params, axes)
        sel = np.asarray(selected, dtype=bool)
        if not bool(sel.any()):
            # mask outside represented layout regions -> identity with note
            return _make_result(
                cid, "N_H", "identity", np.array(X, copy=True), V.copy(), {},
                {}, "X_tilde = X (mask selects no layout region channel)",
                params, ctx, _reference_meta(ctx), axes, "X = X_tilde",
                True, False, "region mask selects no configured layout region")
        sel_b = sel.reshape((1,) * (X.ndim - 1) + (R,))
        V_out = np.asarray(V, dtype=bool).copy()
        Xf = np.where(V_out, X, 0.0)
        X_H = np.where(sel_b, Xf, 0.0).astype(np.float32)
        X_out = np.where(~sel_b, Xf, 0.0).astype(np.float32)
        status, reason = _zero_status(
            "applied", X_out, V_out, "constant_zero_after_region_exclusion")
        refs = {"selected_region_channels": sel,
                "region_mask": np.asarray(mask, dtype=bool),
                "region_name": ctx.region_name or params.get("region_name")}
        removed = {"region_selected_channels": X_H}
        refs["region_selected_channels"] = X_H
        extra = {"region_vector_policy": "only whole layout regions/channels "
                                         "can be selected or excluded"}
    elif mode == "bilateral_total":
        T = X.shape[1]
        L_H, src = _compute_region_removed_total(ctx, X, cid, N, T, mask)
        if L_H is None:
            return _invalid_result(
                cid, "N_H", "missing_reference", src, ctx, params, axes)
        L_H = np.asarray(L_H, dtype=np.float64)  # [N,T,2]
        if cid == "bilateral.split":
            rem = L_H
        elif cid == "bilateral.left":
            rem = L_H[:, :, 0:1]
        elif cid == "bilateral.right":
            rem = L_H[:, :, 1:2]
        elif cid == "bilateral.sum":
            rem = L_H.sum(axis=2, keepdims=True)
        elif cid == "bilateral.diff":
            rem = (L_H[:, :, 0:1] - L_H[:, :, 1:2])
        else:
            return _invalid_result(cid, "N_H", "not_applicable",
                                   "unhandled bilateral region mode",
                                   ctx, params, axes)
        if rem.shape != X.shape:
            return _invalid_result(
                cid, "N_H", "not_applicable",
                f"bilateral region removed shape {rem.shape} != {X.shape}",
                ctx, params, axes)
        V_out = np.asarray(V, dtype=bool).copy()
        X_out = np.where(V_out, np.asarray(X, np.float64) - rem,
                         0.0).astype(np.float32)
        rem32 = np.where(V_out, rem, 0.0).astype(np.float32)
        status, reason = _zero_status(
            "applied", X_out, V_out, "constant_zero_after_region_exclusion")
        refs = {"region_mask": np.asarray(mask, dtype=bool),
                "reference_source": src,
                "region_name": ctx.region_name or params.get("region_name")}
        removed = {"bilateral_region_removed": rem32}
        refs["bilateral_region_removed"] = rem32
        extra = {"reference_source": src}
    else:
        return _invalid_result(
            cid, "N_H", "not_applicable", f"unhandled region mode {mode}",
            ctx, params, axes)
    return _make_result(
        cid, "N_H", status, X_out, V_out, refs, removed,
        "X_tilde = (1 - m_H) * X; removed X_H = m_H * X (total: L_notH=L-L_H)",
        params, ctx, _reference_meta(ctx), axes,
        "X = X_tilde + X_H (total: L = L_notH + L_H)", True, False, reason)


# ---------------------------------------------------------------------------
# N_L per-frame single-foot share
# ---------------------------------------------------------------------------
def _apply_N_L(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    mode = prop.get("share_mode")
    axes = {"axes": "same-foot same-time original total curve L_l(t)",
            "broadcast": mode}
    if mode is None:
        return _invalid_result(
            cid, "N_L", "not_applicable",
            "per-frame single-foot share is not defined for this object "
            "(events/contact geometry/window summaries/rates are excluded)",
            ctx, params, axes)
    if mode == "already_share":
        X_out = np.array(X, copy=True)
        return _make_result(
            cid, "N_L", "identity", X_out, V.copy(), {}, {},
            "X_tilde = X (already a per-frame single-foot share; spatial sum "
            "normalization is identity)", params, ctx, _reference_meta(ctx),
            axes, "X = X_tilde", True, False,
            "component is already q/q_r per-frame share: normalization by "
            "its own spatial sum is identity")
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    N = X.shape[0]
    if X.ndim < 3:
        return _invalid_result(
            cid, "N_L", "not_applicable",
            "component lacks time/foot axes for per-frame share", ctx, params,
            axes)
    T = X.shape[1]
    L, linfo = _frame_total_ctx(ctx, N, T, X)
    if L is None:
        return _invalid_result(
            cid, "N_L", "missing_reference", linfo["reason"], ctx, params,
            axes)
    q_eps = float(params.get("q_eps", ctx.extra.get("q_eps", 1e-8)))
    if mode == "total_degenerate":
        L_align = _align_L_for_component(cid, L, X.shape)
        good = (L_align > q_eps) & np.isfinite(L_align)
        good_b = np.broadcast_to(good, X.shape).astype(bool)
        V_out = V & good_b
        X_out = np.where(V_out, 1.0, 0.0).astype(np.float32)
        if not bool(V_out.any()):
            return _invalid_result(
                cid, "N_L", "degenerate",
                "L/L=1 degenerate; no positive valid total L", ctx, params,
                axes, restore_formula="X = 1 * L")
        refs = {
            "L_reference": L.astype(np.float32),
            "L_valid": np.isfinite(L) & (L > q_eps),
            "L_broadcast_mode": mode,
            "broadcast_mode": mode,
            "L_over_L_constant_one": True,
            "reference_source": linfo["source"],
        }
        return _make_result(
            cid, "N_L", "degenerate", X_out, V_out, refs,
            {"L_reference": L.astype(np.float32)},
            "X_tilde = L_l(t)/L_l(t) = 1 (degenerate share)", params, ctx,
            _reference_meta(ctx), axes, "X = L_l(t) * X_tilde", True, False,
            "L/L=1 is degenerate; constant one retained with validity and L "
            "reference saved for exact restore",
            extra={"degenerate_kind": "L_over_L_equals_one",
                   "L_valid": (np.isfinite(L) & (L > q_eps)).tolist()
                   if L.size <= 64 else "see refs"})
    L_b = _broadcast_foot_time(L, X, mode)
    good = (np.abs(L_b) > q_eps) & np.isfinite(L_b)
    if mode in ("field", "region", "peak"):
        # require positive total per specification "要求正且足够大"
        good = good & (L_b > 0)
    good = np.broadcast_to(good, X.shape)
    V_out = V & good
    if not bool(V_out.any()):
        return _invalid_result(
            cid, "N_L", "degenerate",
            "no valid positive foot total L_l(t) above q_eps; share "
            "undefined/degenerate", ctx, params, axes,
            restore_formula="X = X_tilde * L_l(t)")
    denom = np.where(good, L_b, 1.0)
    X_out = np.where(V_out, X / denom, 0.0).astype(np.float32)
    L32 = L.astype(np.float32)
    status, reason = _zero_status(
        "applied", X_out, V_out, "constant_zero_share_output")
    refs = {
        "L_reference": L32,
        "L_valid": np.isfinite(L) & (L > q_eps),
        "L_broadcast_mode": mode,
        "q_eps": q_eps,
        "reference_source": linfo["source"],
        "reference_scope": "original per-foot total curve of same window/foot",
    }
    removed = {"L_reference": L32}
    extra = {
        "reference_is_window_sample_preprocessing": True,
        "not_an_independent_static_reference": True,
        "loading_rate_default_share": False,
        "regions_ratio_q_r_note": "L_r/L; no time-axis-free maps broadcast",
        "reference_source": linfo["source"],
        "reference_validity": "positive L_l(t)>q_eps required per element",
    }
    return _make_result(
        cid, "N_L", status, X_out, V_out, refs, removed,
        {"field": "F_{l i}(t)/L_l(t)", "region": "L_{l r}(t)/L_l(t)",
         "peak": "F_{l,max}(t)/L_l(t)"}[mode],
        params, ctx, _reference_meta(ctx), axes,
        "X = X_tilde * L_l(t)", True, False, reason, extra=extra)


# ---------------------------------------------------------------------------
# N_static_total static-map spatial total normalization
# ---------------------------------------------------------------------------
def _apply_N_static_total(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    axes = {"axes": "spatial cells (H,W) sum per sample per foot",
            "broadcast": "u_{k,l} [N,2]"}
    if not prop.get("static_total") or spec.get("output_config") != \
            "static_field" or spec.get("kind", "continuous") != "continuous":
        return _invalid_result(
            cid, "N_static_total", "not_applicable",
            "static map total normalization applies to nonnegative static "
            "continuous amplitude maps with positive spatial sum", ctx, params,
            axes)
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if X.ndim != 4 or X.shape[1] != 2:
        return _invalid_result(
            cid, "N_static_total", "not_applicable",
            f"expected static map [N,2,H,W], got {X.shape}", ctx, params, axes)
    N = X.shape[0]
    Vf = V
    neg = (X < -1e-7) & Vf
    if bool(neg.any()):
        return _invalid_result(
            cid, "N_static_total", "not_applicable",
            "static map contains negative valid values; normalization requires "
            "nonnegative map", ctx, params, axes)
    Xv = np.where(Vf, X, 0.0)
    u = Xv.sum(axis=(2, 3)).astype(np.float64)  # [N,2]
    has_valid = Vf.any(axis=(2, 3))
    group_good = np.isfinite(u) & (u > 0)
    zero_constant = (~group_good) & has_valid & \
        np.all((~Vf) | (np.abs(Xv) <= 0), axis=(2, 3))
    u_b = u[:, :, None, None]
    denom = np.where(group_good[:, :, None, None], u_b, 1.0)
    V_out = Vf.copy()
    X_out = np.where(group_good[:, :, None, None] & Vf,
                     Xv / denom, 0.0)
    X_out = X_out.astype(np.float32)
    # zero-constant groups: output zero but retain validity (degenerate)
    for n in range(N):
        for f in range(2):
            if zero_constant[n, f]:
                X_out[n, f] = 0.0
    status, reason = _zero_status(
        "applied", X_out, Vf, "constant_zero_static_map")
    any_good = bool(group_good.any())
    any_valid_obs = bool(Vf.any())
    if not any_valid_obs:
        status, reason = "degenerate", "no_valid_observations_in_static_map"
    elif not any_good:
        status, reason = "degenerate", "all_valid_maps_have_zero_spatial_sum_" \
                                       "constant_zero_output_validity_retained"
    elif not group_good.all():
        reason = ("some groups have zero spatial sum (constant zero, validity "
                  "retained as degenerate); others applied")
    refs = {
        "u": u.astype(np.float32),
        "u_valid": group_good.astype(bool),
        "group_degenerate_zero": zero_constant.astype(bool),
        "group_has_valid": has_valid.astype(bool),
        "broadcast_mode": "static_spatial_H_W",
        "nonnegativity_checked": True,
    }
    removed = {"spatial_total_u": u.astype(np.float32),
               "u_valid": group_good.astype(bool)}
    extra = {
        "definition": "u_{k,l}=sum_i X_{k,l i}; X_tilde=X/u per foot",
        "static_map_total_is_independent_of_per_frame_L_and_independent_s": True,
        "zero_constant_validity_retained": True,
        "group_degenerate_zero": zero_constant.tolist(),
    }
    return _make_result(
        cid, "N_static_total", status, X_out, Vf, refs, removed,
        "X_tilde_{k,l i} = X_{k,l i} / u_{k,l}, u_{k,l}=sum_i X_{k,l i}",
        params, ctx, _reference_meta(ctx), axes,
        "X_{k,l i} = u_{k,l} * X_tilde_{k,l i}", True, False, reason,
        extra=extra)


# ---------------------------------------------------------------------------
# N_r coordinate affine
# ---------------------------------------------------------------------------
def _parse_coordinate_params(ctx, params, X_shape):
    cp = dict(ctx.coordinate_params or {})
    for k in ("origin", "r0", "scale", "D"):
        if params and k in params and params[k] is not None:
            cp[k] = params[k]
    origin = cp.get("origin", cp.get("r0", [0.0, 0.0]))
    scale = cp.get("scale", cp.get("D", [1.0, 1.0]))
    origin = np.asarray(origin, dtype=np.float64).reshape(-1)
    if origin.shape != (2,):
        raise ValueError(f"coordinate origin must have length 2, got {origin}")
    S = np.asarray(scale, dtype=np.float64)
    if S.ndim == 0:
        S = np.eye(2) * float(S)
    elif S.ndim == 1 and S.shape[0] == 2:
        S = np.diag(S)
    elif S.shape == (2, 2):
        S = S.astype(np.float64)
    else:
        raise ValueError(f"coordinate scale must be length-2 or 2x2, got {S.shape}")
    if not np.isfinite(S).all() or abs(float(np.linalg.det(S))) <= 1e-12:
        raise ValueError("coordinate scale D must be finite and non-singular")
    D_inv = np.linalg.inv(S)
    is_identity = bool(np.allclose(origin, 0.0) and np.allclose(S, np.eye(2)))
    return origin, S, D_inv, is_identity


def _apply_N_r(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    role = prop.get("coordinate_role")
    origin, D, D_inv, is_identity = _parse_coordinate_params(
        ctx, params, np.shape(X))
    axes = {"axes": "coordinate axes (last 1/2 dims); spatial field metadata "
                    "only", "broadcast": "origin [2], diagonal/non-singular D"}
    cp = {
        "origin": origin.tolist(), "scale": D.tolist(),
        "scale_inverse": D_inv.tolist(), "identity": is_identity,
        "default_note": "default r0=0, D=I is identity; non-default must be "
                        "explicitly configured",
    }
    if role is None:
        return _invalid_result(
            cid, "N_r", "not_applicable",
            "component has no coordinate/central-moment axes; coordinate "
            "affine transform does not apply", ctx, params, axes)
    X = np.asarray(X)
    Xf = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if role == "spatial_field_metadata":
        if is_identity:
            return _make_result(
                cid, "N_r", "identity", np.array(X, copy=True), V.copy(),
                {"coord_params": cp}, {}, "r_tilde = D^{-1}(r-r0); D=I,r0=0",
                params, ctx, _reference_meta(ctx), axes, "r = D r_tilde + r0",
                True, False, "default r0=0, D=I is identity; spatial field "
                             "values/areas unchanged")
        # metadata only; no interpolation, no numeric change
        refs = {"coord_params": cp, "coordinate_metadata_only": True,
                "numeric_change": False, "area_change": False,
                "origin": origin.astype(np.float32),
                "scale": D.astype(np.float32),
                "scale_inverse": D_inv.astype(np.float32)}
        return _make_result(
            cid, "N_r", "applied", np.array(X, copy=True), V.copy(), refs,
            {}, "coordinate metadata r_tilde = D^{-1}(r-r0); spatial field "
                "numeric values and true areas unchanged (no interpolation)",
            params, ctx, _reference_meta(ctx), axes,
            "r = D r_tilde + r0 (metadata)", True, False,
            "spatial field coordinate transform is metadata-only; not a "
            "numeric/area intervention and encoder reading only tensor values "
            "gets no effective input change",
            extra={"numeric_change": False, "area_change": False,
                   "coordinate_metadata_change": True,
                   "effective_input_intervention": False})
    if role == "coord":
        if X.shape[-1] != 2:
            return _invalid_result(
                cid, "N_r", "not_applicable",
                f"coordinate component last axis {X.shape[-1]} != 2",
                ctx, params, axes)
        if is_identity:
            return _make_result(
                cid, "N_r", "identity", np.array(X, copy=True), V.copy(),
                {"coord_params": cp}, {},
                "c_tilde = D^{-1}(c-r0), D=I, r0=0", params, ctx,
                _reference_meta(ctx), axes, "c = D c_tilde + r0", True, False,
                "default r0=0, D=I is identity")
        shifted = Xf - origin[None, :]
        tilde = np.einsum("ij,...j->...i", D_inv, shifted)
        X_out = np.where(V, tilde, 0.0).astype(np.float32)
        status, reason = _zero_status("applied", X_out, V,
                                      "constant_zero_coordinate_output")
        refs = {"coord_params": cp, "coordinate_role": "coord",
                "origin": origin.astype(np.float32),
                "scale": D.astype(np.float32),
                "scale_inverse": D_inv.astype(np.float32)}
        return _make_result(
            cid, "N_r", status, X_out, V, refs, {"coordinate_reference_origin":
                                                  origin.astype(np.float32)},
            "c_tilde = D^{-1}(c - r0)", params, ctx, _reference_meta(ctx),
            axes, "c = D c_tilde + r0", True, False, reason)
    if role == "moment":
        if X.shape[-2:] != (2, 2):
            return _invalid_result(
                cid, "N_r", "not_applicable",
                f"central moment trailing shape {X.shape[-2:]} != (2,2)",
                ctx, params, axes)
        if is_identity:
            return _make_result(
                cid, "N_r", "identity", np.array(X, copy=True), V.copy(),
                {"coord_params": cp}, {},
                "K_tilde = D^{-1} K D^{-T}, D=I", params, ctx,
                _reference_meta(ctx), axes, "K = D K_tilde D^T", True, False,
                "default r0=0, D=I is identity")
        tilde = np.einsum("ai,...ab,bj->...ij", D_inv, Xf, D_inv)
        X_out = np.where(V, tilde, 0.0).astype(np.float32)
        status, reason = _zero_status("applied", X_out, V,
                                      "constant_zero_moment_output")
        refs = {"coord_params": cp, "coordinate_role": "moment",
                "scale": D.astype(np.float32),
                "scale_inverse": D_inv.astype(np.float32)}
        return _make_result(
            cid, "N_r", status, X_out, V, refs, {}, "K_tilde = D^{-1} K D^{-T}",
            params, ctx, _reference_meta(ctx), axes,
            "K = D K_tilde D^T", True, False, reason)
    if role == "coord_velocity":
        if X.shape[-1] != 2:
            return _invalid_result(
                cid, "N_r", "not_applicable",
                f"velocity coordinate last axis {X.shape[-1]} != 2",
                ctx, params, axes)
        if is_identity:
            return _make_result(
                cid, "N_r", "identity", np.array(X, copy=True), V.copy(),
                {"coord_params": cp}, {},
                "v_tilde = D^{-1} v, D=I", params, ctx, _reference_meta(ctx),
                axes, "v = D v_tilde", True, False,
                "default r0=0, D=I is identity")
        tilde = np.einsum("ij,...j->...i", D_inv, Xf)
        X_out = np.where(V, tilde, 0.0).astype(np.float32)
        refs = {"coord_params": cp, "coordinate_role": "coord_velocity",
                "scale": D.astype(np.float32),
                "scale_inverse": D_inv.astype(np.float32)}
        return _make_result(
            cid, "N_r", "applied", X_out, V, refs, {},
            "v_tilde = D^{-1} v (origin shift does not affect velocity)",
            params, ctx, _reference_meta(ctx), axes, "v = D v_tilde",
            True, False, "coordinate affine on velocity-like coordinate: "
                         "scale only, origin shift dropped by differentiation")
    return _invalid_result(
        cid, "N_r", "not_applicable", f"unhandled coordinate role {role}",
        ctx, params, axes)


# ---------------------------------------------------------------------------
# N_z per-window per-foot z-score (first-version axis contract)
# ---------------------------------------------------------------------------
def _zscore_axes(X, mode):
    """Return (group_axes, reduce_axes, describe, out_group_shape)."""
    shp = X.shape
    if mode == "spatiotemporal_field":
        if X.ndim != 5 or shp[2] != 2:
            return None
        return {"group_axes": (0, 2), "reduce_axes": (1, 3, 4),
                "describe": "per sample, per foot over T*H*W valid elements",
                "group_shape": (shp[0], 2), "foot_axis": 2}
    if mode == "static_field":
        if X.ndim != 4 or shp[1] != 2:
            return None
        return {"group_axes": (0, 1), "reduce_axes": (2, 3),
                "describe": "per sample, per foot over spatial H*W valid "
                            "elements",
                "group_shape": (shp[0], 2), "foot_axis": 1}
    if mode == "time_curve":
        if X.ndim < 3 or shp[2] != 2:
            if X.ndim >= 3 and shp[2] == 1:
                pass
            else:
                return None
        return {"group_axes": (0, 2),
                "reduce_axes": tuple(a for a in range(1, X.ndim) if a != 2),
                "describe": "per sample, per foot over the whole curve's "
                            "valid elements (time/feature axes)",
                "group_shape": (shp[0], shp[2]), "foot_axis": 2}
    if mode == "lowdim_foot_vector":
        if X.ndim != 3 or shp[1] != 2:
            return None
        return {"group_axes": (0, 1), "reduce_axes": (2,),
                "describe": "low-dim per sample per foot vector over trailing "
                            "feature elements",
                "group_shape": (shp[0], 2), "foot_axis": 1}
    if mode == "lowdim_foot_scalar":
        if X.ndim != 2 or shp[1] != 2:
            return None
        return {"group_axes": (0, 1), "reduce_axes": (),
                "describe": "low-dim per sample per foot scalar -> degenerate",
                "group_shape": (shp[0], 2), "foot_axis": 1}
    if mode == "lowdim_sample_vector":
        if X.ndim != 2:
            return None
        return {"group_axes": (0,), "reduce_axes": (1,),
                "describe": "low-dim per sample vector over valid elements",
                "group_shape": (shp[0],), "foot_axis": None}
    if mode == "lowdim_sample_scalar":
        if X.ndim != 1:
            return None
        return {"group_axes": (0,), "reduce_axes": (),
                "describe": "low-dim scalar per sample -> degenerate",
                "group_shape": (shp[0],), "foot_axis": None}
    return None


def _zscore_apply_from_axes(Xf, V, mu, sigma, sigma_eps, axis_info):
    """Broadcast group statistics back to X shape and transform."""
    X_ndim = Xf.ndim
    shp = axis_info["group_shape"]
    mode = axis_info.get("mode")
    # Build broadcast shape for group stats (N,2) or (N,)
    if len(shp) == 1:
        bshape = (shp[0],) + (1,) * (X_ndim - 1)
        mu_b = mu.reshape(bshape)
        sig_b = sigma_eps.reshape(bshape)
    else:
        # group per (sample, foot)
        bshape = [shp[0]] + [1] * (X_ndim - 1)
        ax = axis_info["foot_axis"]
        # map group dim1 to target foot axis ax
        if ax == 1:
            bshape[1] = shp[1]
        elif ax == 2:
            bshape[2] = shp[1]
        elif ax == 0:
            bshape[0] = shp[0]
        else:
            raise ValueError(f"unexpected foot axis {ax}")
        bshape = tuple(bshape)
        mu_b = mu.reshape(bshape)
        sig_b = sigma_eps.reshape(bshape)
    return mu_b, sig_b


def _apply_N_z(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    mode = prop.get("zscore_mode")
    axes = {"axes": "first-version axis rule by object structure",
            "broadcast": mode}
    if spec.get("kind", "continuous") != "continuous" or mode is None or \
            mode == "spatial_field_metadata":
        return _invalid_result(
            cid, "N_z", "not_applicable",
            "per-window per-foot z-score applies to continuous objects only "
            "with a defined first-version statistics axis; binary/event "
            "quantities are excluded from the first main comparison",
            ctx, params, axes)
    Xf = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if V.shape != Xf.shape:
        raise ValueError(f"V shape {V.shape} != X shape {Xf.shape}")
    info = _zscore_axes(Xf, mode)
    if info is None:
        return _invalid_result(
            cid, "N_z", "not_applicable",
            f"component shape {Xf.shape} does not match axis rule {mode}",
            ctx, params, axes)
    info["mode"] = mode
    eps = ctx.zscore_eps
    if params and params.get("eps") is not None:
        eps = params.get("eps")
    if eps is None:
        eps = ctx.extra.get("zscore_eps", 1e-6)
    eps = float(eps)
    if eps <= 0:
        raise ValueError("zscore sigma_eps must be positive")

    N = Xf.shape[0]
    gshape = info["group_shape"]
    red = info["reduce_axes"]
    ngroups = int(np.prod(gshape))
    mu = np.zeros(ngroups, dtype=np.float64)
    sigma = np.zeros(ngroups, dtype=np.float64)
    sigma_eps = np.zeros(ngroups, dtype=np.float64)
    group_valid = np.zeros(ngroups, dtype=np.int64)
    group_deg = np.zeros(ngroups, dtype=bool)
    group_axes = tuple(info["group_axes"])
    perm = group_axes + tuple(red)
    if red:
        X_perm = np.transpose(Xf, perm).reshape(gshape + (-1,))
        V_perm = np.transpose(V, perm).reshape(gshape + (-1,))
    else:
        X_perm = np.transpose(Xf, group_axes).reshape(gshape)
        V_perm = np.transpose(V, group_axes).reshape(gshape)
    for g in range(ngroups):
        gi = np.unravel_index(g, gshape)
        if red:
            xv = X_perm[gi]
            vv = V_perm[gi]
        else:
            xv = np.asarray([X_perm[gi]])
            vv = np.asarray([V_perm[gi]])
        cnt = int(vv.sum())
        group_valid[g] = cnt
        if cnt == 0:
            mu[g] = 0.0
            sigma[g] = 0.0
            sigma_eps[g] = eps
            group_deg[g] = True
            continue
        vals = xv[vv].astype(np.float64)
        m = float(vals.mean())
        sd = float(np.sqrt(np.mean((vals - m) ** 2)))
        se = max(sd, eps)
        mu[g] = m
        sigma[g] = sd
        sigma_eps[g] = se
        # constant/scalar groups are degenerate (constant output zero)
        if sd <= eps:
            group_deg[g] = True
    mu_g = mu.reshape(gshape)
    sigma_g = sigma.reshape(gshape)
    sigma_eps_g = sigma_eps.reshape(gshape)
    mu_b, sig_b = _zscore_apply_from_axes(Xf, V, mu_g, sigma_eps_g, sigma_eps_g,
                                          info)
    V_out = V.copy()
    X_out = np.where(V, (Xf - mu_b) / sig_b, 0.0).astype(np.float32)
    # for exact constant/scalar groups numerator is zero under the formula;
    # zero explicitly only where sigma == 0 to avoid numerical noise
    zero_groups = (sigma_g <= 0.0)
    zero_b = zero_groups.reshape(gshape)
    if len(gshape) == 1:
        zero_b = zero_b.reshape((gshape[0],) + (1,) * (Xf.ndim - 1))
    else:
        bshape = [gshape[0]] + [1] * (Xf.ndim - 1)
        bshape[info["foot_axis"]] = gshape[1]
        zero_b = zero_b.reshape(tuple(bshape))
    X_out = np.where(np.broadcast_to(zero_b, Xf.shape), 0.0, X_out).astype(
        np.float32)
    any_valid = bool(V.any())
    valid_groups = group_valid > 0
    if not any_valid:
        status, reason = "degenerate", "no_valid_observations_for_zscore"
    elif bool(np.all(group_deg[valid_groups])):
        status = "degenerate"
        reason = ("all valid groups are constant/scalar (sigma<=eps): "
                  "constant zero output with validity retained")
    else:
        status = "applied"
        reason = "z-score applied over valid elements per first-version axis rule"
        if bool(np.any(group_deg[valid_groups])):
            reason += "; some constant/scalar groups degenerate zero with " \
                      "validity retained"
    refs = {
        "mu": mu_g.astype(np.float32),
        "sigma": sigma_g.astype(np.float32),
        "sigma_eps": sigma_eps_g.astype(np.float32),
        "group_valid_count": group_valid.reshape(gshape).astype(np.int32),
        "group_degenerate": group_deg.reshape(gshape).astype(bool),
        "axis_mode": mode,
        "group_shape": list(gshape),
        "reduce_axes": list(red),
        "foot_axis": info["foot_axis"],
        "eps": eps,
        "sigma_rule": "sigma_eps=max(sigma, eps)",
        "stats_use_valid_elements_only": True,
    }
    removed = {"mu": mu_g.astype(np.float32),
               "sigma": sigma_g.astype(np.float32),
               "sigma_eps": sigma_eps_g.astype(np.float32)}
    extra = {
        "axis_description": info["describe"],
        "group_shape": list(gshape), "reduce_axes": list(red),
        "foot_axis": info["foot_axis"],
        "eps": eps,
        "constant_zero_validity_retained": True,
        "no_cross_sample_or_subject_stats": True,
        "degenerate_group_fraction": float(group_deg[valid_groups].mean())
        if valid_groups.any() else 0.0,
        "n_deg_groups": int(group_deg[valid_groups].sum())
        if valid_groups.any() else 0,
    }
    return _make_result(
        cid, "N_z", status, X_out, V_out, refs, removed,
        "X_tilde = (X - mu) / sigma_eps, sigma_eps=max(sigma, 1e-6); only "
        "valid elements used", params, ctx, _reference_meta(ctx), axes,
        "X = sigma_eps * X_tilde + mu", True, False, reason, extra=extra)


# ---------------------------------------------------------------------------
# N_tau complete single-event phase resampling
# ---------------------------------------------------------------------------
def _apply_N_tau(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    role = prop.get("phase_role")
    Tp = int(params.get("phase_steps", ctx.phase_steps))
    axes = {"axes": "time axis resampled onto 16 phase points by complete "
                    "single-event tau=(t-t_on)/D_t", "broadcast": "per foot"}
    if role != "time_series" or spec.get("kind", "continuous") != "continuous" or spec.get("output_config") not in (
        "time_curve", "spatiotemporal_field"):
        return _invalid_result(
            cid, "N_tau", "not_applicable",
            "complete-event phase resampling applies to continuous time-axis "
            "curves/spatiotemporal fields with foot-wise event definition",
            ctx, params, axes)
    X = np.asarray(X)
    V = np.asarray(V, dtype=bool)
    if X.ndim < 3 or X.shape[2] != 2:
        return _invalid_result(
            cid, "N_tau", "not_applicable",
            f"component shape {X.shape} lacks explicit foot axis size 2",
            ctx, params, axes)
    N, T, C = X.shape[:3]
    ev, ev_err = _resolve_event_intervals(ctx, N, T)
    if ev is None:
        return _invalid_result(
            cid, "N_tau", "missing_reference", ev_err["reason"], ctx, params,
            axes, restore_formula="approximate event-interval resampling; "
                                  "interval/outside-window details lost")
    tail = X.shape[3:]
    out = np.zeros((N, Tp, 2) + tail, dtype=np.float32)
    V_out = np.zeros((N, Tp, 2) + tail, dtype=bool)
    for n in range(N):
        for f in range(2):
            if not bool(ev["valid"][n, f]):
                continue
            i0, i1 = int(ev["i0"][n, f]), int(ev["i1"][n, f])
            L = i1 - i0 + 1
            src = np.asarray(X[n, i0:i1 + 1, f], dtype=np.float64)
            sv = np.asarray(V[n, i0:i1 + 1, f], dtype=bool)
            xp = np.linspace(0.0, L - 1.0, Tp)
            lo = np.floor(xp).astype(int)
            hi = np.minimum(lo + 1, L - 1)
            frac = xp - lo
            frac_b = frac.reshape((Tp,) + (1,) * len(tail))
            vals = src[lo] * (1.0 - frac_b) + src[hi] * frac_b
            need_hi = (hi != lo).reshape((Tp,) + (1,) * len(tail))
            v_interp = sv[lo] & (~need_hi | sv[hi])
            V_out[n, :, f] = v_interp
            out[n, :, f] = np.where(v_interp, vals, 0.0).astype(np.float32)
    any_valid = bool(V_out.any())
    if not any_valid:
        status_new, reason = "not_applicable", (
            "no complete single contact event (multi-contact/no-contact/"
            "truncated/zero-duration are not merged, filled or longest-run "
            "selected)")
    else:
        status_new, reason = _zero_status(
            "applied", out, V_out, "constant_zero_phase_output")
    refs = {
        "phase_steps": Tp,
        "phase_tau_grid": np.linspace(0.0, 1.0, Tp).astype(np.float32),
        "phase_intervals_frames": np.stack([ev["i0"], ev["i1"]], axis=-1)
        .astype(np.int64),
        "phase_t_on": ev["t_on"].astype(np.float32),
        "phase_durations": ev["durations"].astype(np.float32),
        "phase_intervals_valid": ev["valid"].astype(bool),
        "phase_invalid_reason_code": ev["invalid_reason_code"].astype(np.int8),
        "original_T": int(T),
        "original_shape": list(X.shape),
        "ds_tail_shape": list(tail),
        "sample_tail_shape": list(X.shape[1:]),
        "event_source": ev.get("source"),
        "interpolation": "linear in frame index between i0..i1 inclusive",
    }
    removed = {"phase_durations": ev["durations"].astype(np.float32),
               "phase_t_on": ev["t_on"].astype(np.float32),
               "phase_intervals_frames": refs["phase_intervals_frames"]}
    extra = {
        "event_scope": "complete_single_contact_event_only",
        "invalid_reason_codes": {
            "0": "valid_complete_single_event", "1": "no_contact",
            "2": "multi_contact_not_merged", "3": "zero_duration",
            "4": "truncated_at_window_boundary"},
        "n_valid_foot_samples": int(ev["valid"].sum()),
        "n_invalid_foot_samples": int((~ev["valid"]).sum()),
        "n_multi_contact_foot_samples": int((
            ev["invalid_reason_code"] == 2).sum()),
        "n_truncated_foot_samples": int((
            ev["invalid_reason_code"] == 4).sum()),
        "no_smoothing_gap_fill_or_longest_run": True,
        "phase_grid_compatible_with_legacy_phase_field": Tp == 16,
        "tau_definition": "(t - t_on)/D_t resampled on [0,1]",
        "absolute_duration_lost": True,
        "resampling_not_lossless": True,
        "n_valid_output_elements": int(V_out.sum()),
    }
    return _make_result(
        cid, "N_tau", status_new, out, V_out, refs, removed,
        "X_tilde(tau) = resample X(t) on tau=(t-t_on)/D_t, 16 phase points, "
        "complete single event only", params, ctx, _reference_meta(ctx), axes,
        "approximate event-interval resampling from saved onset/duration and "
        "phase grid; outside-event and lost detail cannot be restored",
        False, True, reason, extra=extra)


# ---------------------------------------------------------------------------
# N_time_rel event-relative time / time interval
# ---------------------------------------------------------------------------
def _apply_N_time_rel(cid, X, V, spec, ctx, params):
    prop = component_properties(cid)
    role = prop.get("event_time_role")
    axes = {"axes": "time values normalized by complete event onset/duration",
            "broadcast": "per sample, per foot"}
    if role is None:
        return _invalid_result(
            cid, "N_time_rel", "not_applicable",
            "event-relative time applies to low-dimensional event-time "
            "objects with explicit event semantics (not shape-only)", ctx,
            params, axes)
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if X.ndim < 2 or X.shape[1] != 2:
        return _invalid_result(
            cid, "N_time_rel", "not_applicable",
            f"component shape {X.shape} lacks per-sample foot axis 2",
            ctx, params, axes)
    N = X.shape[0]
    T = ctx.extra.get("T")
    if T is None and ctx.event_intervals is not None:
        T = int(ctx.event_intervals.get("T", int(
            np.max(ctx.event_intervals.get("i1", 0))) + 1)) if isinstance(
            ctx.event_intervals, dict) else None
    if T is None:
        T = int(ctx.extra.get("T_frames", 1))
    ev, ev_err = _resolve_event_intervals(ctx, N, T)
    if ev is None:
        return _invalid_result(
            cid, "N_time_rel", "missing_reference", ev_err["reason"], ctx,
            params, axes, restore_formula="t=t_on+D_t*tilde")
    valid_ev = np.asarray(ev["valid"], dtype=bool)
    D = np.asarray(ev["durations"], dtype=np.float64)
    t_on = np.asarray(ev["t_on"], dtype=np.float64)
    if X.ndim == 2:
        D_b = D
        t_on_b = t_on
        valid_b = valid_ev
    else:
        extra_dims = X.ndim - 2
        D_b = D.reshape(D.shape + (1,) * extra_dims)
        t_on_b = t_on.reshape(t_on.shape + (1,) * extra_dims)
        valid_b = valid_ev.reshape(valid_ev.shape + (1,) * extra_dims)
    V_out = V & valid_b
    if role == "absolute_time":
        X_out = np.where(V_out, (X - t_on_b) / np.where(D_b > 0, D_b, 1.0),
                         0.0).astype(np.float32)
        formula = "t_tilde = (t - t_on) / D_t"
        restore_formula = "t = t_on + D_t * t_tilde"
    elif role == "interval":
        X_out = np.where(V_out, X / np.where(D_b > 0, D_b, 1.0),
                         0.0).astype(np.float32)
        formula = "dt_tilde = dt / D_t"
        restore_formula = "dt = D_t * dt_tilde"
    else:
        return _invalid_result(
            cid, "N_time_rel", "not_applicable",
            f"unhandled event relative time role {role}", ctx, params, axes)
    if not bool(V_out.any()):
        status, reason = "not_applicable", (
            "no valid complete single contact event for event-relative time "
            "(multi-contact/no-contact/truncated/zero-duration unavailable)")
    else:
        status, reason = _zero_status("applied", X_out, V_out,
                                      "constant_zero_relative_time_output")
    refs = {
        "event_t_on": t_on.astype(np.float32),
        "event_durations": D.astype(np.float32),
        "event_valid": valid_ev.astype(bool),
        "event_invalid_reason_code": ev["invalid_reason_code"].astype(np.int8),
        "event_role": role,
        "event_source": ev.get("source"),
    }
    removed = {"event_t_on": t_on.astype(np.float32),
               "event_durations": D.astype(np.float32)}
    extra = {
        "role": role,
        "invalid_reason_codes": {
            "0": "valid_complete_single_event", "1": "no_contact",
            "2": "multi_contact_not_merged", "3": "zero_duration",
            "4": "truncated_at_window_boundary"},
        "no_time_axis_required": True,
        "operator_not_inferred_from_tensor_dims": True,
    }
    return _make_result(
        cid, "N_time_rel", status, X_out, V_out, refs, removed,
        formula, params, ctx, _reference_meta(ctx), axes, restore_formula,
        True, False, reason, extra=extra)


# ---------------------------------------------------------------------------
# N_w recorded-weight control (separate from main static signal s)
# ---------------------------------------------------------------------------
def _apply_N_w(cid, X, V, spec, ctx, params):
    rec = amplitude_degree_record(cid)
    d = rec["amplitude_degree"]
    axes = {"axes": "recorded body-weight control w^d per sample",
            "broadcast": "per sample"}
    if d is None:
        return _invalid_result(
            cid, "N_w", "not_applicable",
            rec["reason"] + ": weight control not applied to binary/event/"
            "threshold-derived quantities", ctx, params, axes,
            amplitude_degree=d)
    if int(d) == 0:
        return _make_result(
            cid, "N_w", "identity", np.array(X, copy=True), V.copy(),
            {"d_k": 0}, {}, "X_tilde = X / w^0 = X", params, ctx,
            _reference_meta(ctx), axes, "X = w^0 X_tilde", True, False,
            "amplitude degree 0: weight control is identity", amplitude_degree=d)
    N = X.shape[0]
    w = ctx.weight_by_sample
    if w is None:
        return _invalid_result(
            cid, "N_w", "missing_reference",
            "no recorded body weight w=mg supplied; optional weight control "
            "unavailable (not substituted from signal reference s)", ctx,
            params, axes, amplitude_degree=d)
    w = np.asarray(w, dtype=np.float64)
    if w.ndim == 0:
        w = np.full((N,), float(w))
    if w.shape != (N,):
        raise ValueError(f"weight_by_sample must be [N], got {w.shape}")
    w_valid = np.isfinite(w) & (w > 0)
    if not bool(w_valid.any()):
        return _invalid_result(
            cid, "N_w", "missing_reference",
            "no positive finite recorded body weight available", ctx, params,
            axes, amplitude_degree=d)
    w_safe = np.where(w_valid, w, 1.0)
    shp = (N,) + (1,) * (X.ndim - 1)
    w_pow = np.power(w_safe.reshape(shp), float(d))
    V_out = np.asarray(V, dtype=bool) & w_valid.reshape(shp)
    X_out = np.where(V_out, np.asarray(X, np.float64) / w_pow,
                     0.0).astype(np.float32)
    status, reason = _zero_status("applied", X_out, V_out,
                                  "constant_zero_weight_control")
    weight_unit = ctx.weight_unit or "unspecified_recorded_weight_unit"
    refs = {
        "weight": w.astype(np.float32),
        "weight_valid": w_valid.astype(bool),
        "weight_unit": weight_unit,
        "d_k": int(d),
        "weight_condition": ctx.weight_condition,
        "separate_from_signal_reference_s": True,
    }
    removed = {"recorded_weight": w.astype(np.float32),
               "recorded_weight_valid": w_valid.astype(bool)}
    extra = {
        "amplitude_degree_record": rec,
        "separate_from_signal_reference_s": True,
        "never_uses_s_as_measured_weight": True,
        "weight_unit_recorded": weight_unit,
        "output_unit": f"X_unit / ({weight_unit})^{int(d)}",
        "adc_numeric_study_allowed": True,
        "does_not_claim_dimensionless_physical_force": True,
        "unit_rule_recorded": True,
    }
    return _make_result(
        cid, "N_w", status, X_out, V_out, refs, removed,
        "X_tilde = X / w^{d_k} (recorded body weight w=mg, separate from s)",
        params, ctx, _reference_meta(ctx), axes, "X = w^{d_k} * X_tilde",
        True, False, reason, amplitude_degree=d, extra=extra)


# ---------------------------------------------------------------------------
# Dispatch API
# ---------------------------------------------------------------------------
_TREATMENT_FUNCS = {
    "N0": _apply_N0,
    "N_s": _apply_N_s,
    "N_B": _apply_N_B,
    "N_H": _apply_N_H,
    "N_L": _apply_N_L,
    "N_static_total": _apply_N_static_total,
    "N_r": _apply_N_r,
    "N_z": _apply_N_z,
    "N_tau": _apply_N_tau,
    "N_time_rel": _apply_N_time_rel,
    "N_w": _apply_N_w,
}


def list_treatments():
    return [{"treatment_id": k, **dict(v)} for k, v in TREATMENT_SPECS.items()]


def apply_treatment(treatment_id, component_id, X, V, spec=None,
                    context=None, params=None, shared_split_id=None):
    """Apply one component x treatment contract.

    Parameters
    ----------
    treatment_id : treatment name or alias (N0, N_s, N_B, N_H, N_L,
        N_static_total, N_r, N_z, N_tau, N_time_rel, N_w).
    component_id : registered component id or new object id.
    X : np.ndarray with batch/sample axis first ``[N, ...]``.
    V : bool validity mask with the same shape as X.
    spec : component spec dict (output_config, kind, shape, params, unit);
        sourced from the component registry when omitted.
    context : TreatmentContext or dict supplying references/region/events.
    params : explicit treatment parameters (e.g. region_mask, origin/scale,
        phase_steps, eps, q_eps, region_name).
    """
    tid = normalize_treatment_id(treatment_id)
    ctx = as_context(context)
    if shared_split_id is not None:
        ctx.shared_split_id = shared_split_id
    params = dict(params or {})
    X = np.asarray(X)
    V = np.asarray(V, dtype=bool)
    if X.ndim < 1:
        raise ValueError("X must have sample axis first")
    if V.shape != X.shape:
        raise ValueError(f"V shape {V.shape} != X shape {X.shape}")
    if spec is None:
        if component_id in TC.COMPONENT_REGISTRY:
            m = TC.COMPONENT_REGISTRY[component_id]["meta"]
            spec = {"component_id": component_id,
                    "output_config": m.get("output_config"),
                    "kind": m.get("kind", "continuous"),
                    "unit": m.get("unit_field"),
                    "params": dict(m.get("default_params", {}))}
            if component_id == "bilateral.event_diff":
                spec["shape"] = [2]
            if component_id in ("time.peak_time_foot",
                                "time.contact_duration_foot"):
                spec["shape"] = [2]
        else:
            raise KeyError(
                f"Unknown component {component_id}; supply explicit spec")
    else:
        spec = dict(spec)
        if component_id not in TC.COMPONENT_REGISTRY and \
                "output_config" not in spec:
            # infer from shape tail when possible
            spec.setdefault("kind", "continuous")
            if spec.get("output_config") is None:
                tail = X.shape[1:]
                if len(tail) == 4:
                    spec["output_config"] = "spatiotemporal_field"
                elif len(tail) == 3:
                    spec["output_config"] = "static_field"
                elif len(tail) >= 2:
                    spec["output_config"] = "time_curve"
                else:
                    spec["output_config"] = "low_dim"
    if component_id not in TC.COMPONENT_REGISTRY and \
            component_id not in _COMPONENT_PROPERTY_TABLE and \
            not component_id.startswith("field.region") and \
            component_id != "field.not_region":
        raise KeyError(f"No property/axis metadata registered for "
                       f"{component_id!r}")
    res = _TREATMENT_FUNCS[tid](component_id, X, V, spec, ctx, params)
    # augment meta with spec/params context
    res["meta"]["params"] = _safe_meta_scalar(params)
    res["meta"]["spec_output_config"] = spec.get("output_config")
    res["meta"]["spec_kind"] = spec.get("kind")
    res["meta"]["spec_unit"] = spec.get("unit") or spec.get("unit_field")
    return res


# ---------------------------------------------------------------------------
# Restoration helper (exact unless marked approximate)
# ---------------------------------------------------------------------------
def _broadcast_foot_stat_to_shape(arr, target_shape, foot_axis=None):
    """Broadcast [N,2] event stats to target shape using foot axis."""
    a = np.asarray(arr)
    if a.shape == target_shape:
        return a
    if a.ndim == 2 and a.shape[1] == 2 and len(target_shape) >= 2:
        if foot_axis is not None:
            shp = [a.shape[0]] + [1] * (len(target_shape) - 1)
            shp[foot_axis] = 2
            return np.broadcast_to(a.reshape(tuple(shp)), target_shape)
        # default: foot axis is dim 1 if target shape[1]==2 else dim 2
        if target_shape[1] == 2:
            return np.broadcast_to(a.reshape((a.shape[0], 2) + (1,) * (
                len(target_shape) - 2)), target_shape)
        if len(target_shape) >= 3 and target_shape[2] == 2:
            return np.broadcast_to(a.reshape((a.shape[0], 1, 2) + (1,) * (
                len(target_shape) - 3)), target_shape)
    try:
        return np.broadcast_to(a, target_shape)
    except ValueError as exc:
        raise ValueError(
            f"reference shape {a.shape} cannot broadcast to restore shape "
            f"{target_shape}") from exc


def restore_treatment(treatment_id, component_id, X_tilde, refs, V_tilde=None,
                      spec=None):
    """Invert a treatment using saved refs where the restoration relation is
    defined.  N_tau restoration is explicitly approximate."""
    tid = normalize_treatment_id(treatment_id)
    if X_tilde is None:
        return {"X": None, "V": None, "exact": False, "approximate": False,
                "formula": "not_available_no_treated_output",
                "reason": "treatment was not applicable/missing reference"}
    Xt = np.asarray(X_tilde)
    Vt = None if V_tilde is None else np.asarray(V_tilde, dtype=bool)
    if Vt is None:
        Vt = np.ones(Xt.shape, dtype=bool)
    if tid == "N0":
        return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                "approximate": False, "formula": "X = X_tilde"}
    if tid == "N_s":
        d = int(refs.get("d_k", 0))
        if d == 0:
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False, "formula": "X = s^0 X_tilde = X_tilde"}
        s = np.asarray(refs["s"], dtype=np.float64)
        sv = np.asarray(refs.get("s_valid", np.isfinite(s) & (s > 0)), bool)
        N = Xt.shape[0]
        if s.ndim == 0:
            s = np.full((N,), float(s))
        s_pow = np.power(np.where(sv, s, 1.0), float(d))
        s_b = _broadcast_ref_to_shape(
            s_pow.reshape((N,) + (1,) * (Xt.ndim - 1)), Xt.shape, "s_power")
        V = Vt & _broadcast_ref_to_shape(
            sv.reshape((N,) + (1,) * (Xt.ndim - 1)), Xt.shape, "s_valid")
        X = np.where(V, Xt.astype(np.float64) * s_b, 0.0).astype(np.float32)
        return {"X": X, "V": V, "exact": True, "approximate": False,
                "formula": "X = s^{d_k} * X_tilde"}
    if tid == "N_B":
        b = np.asarray(refs["b_k"], dtype=np.float64)
        bv = np.asarray(refs.get("b_k_valid", np.ones(b.shape, bool)), bool)
        b = np.broadcast_to(b, Xt.shape) if b.shape != Xt.shape else b
        bv = _broadcast_ref_to_shape(bv, Xt.shape, "b_k_valid")
        V = Vt & bv
        X = np.where(V, Xt.astype(np.float64) + b, 0.0).astype(np.float32)
        return {"X": X, "V": V, "exact": True, "approximate": False,
                "formula": "X = b_k + X_tilde"}
    if tid == "N_H":
        key = None
        for k in ("X_region_removed", "removed_region_total_L_H",
                  "region_selected_channels", "bilateral_region_removed"):
            if k in refs:
                key = k
                break
        if key is None:
            # fall back to removed output not stored in refs
            raise KeyError("N_H restore requires removed quantity in refs "
                           "(X_region_removed / removed_region_total_L_H / "
                           "region_selected_channels / bilateral_region_removed)")
        rem = np.asarray(refs[key], dtype=np.float64)
        rem = np.broadcast_to(rem, Xt.shape) if rem.shape != Xt.shape else rem
        X = np.where(Vt, Xt.astype(np.float64) + rem, 0.0).astype(np.float32)
        return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                "formula": "X = X_tilde + X_removed (total: L=L_notH+L_H)"}
    if tid == "N_L":
        if "L_reference" not in refs:
            # already_share identity
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False,
                    "formula": "X = X_tilde (already share)"}
        L = np.asarray(refs["L_reference"], dtype=np.float64)
        mode = refs.get("L_broadcast_mode")
        if mode == "already_share":
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False,
                    "formula": "X = X_tilde (already share)"}
        if mode == "total_degenerate":
            Lb = _align_L_for_component(component_id, L, Xt.shape)
            X = np.where(Vt, Lb * Xt.astype(np.float64), 0.0).astype(
                np.float32)
            return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                    "formula": "X = L_l(t) * X_tilde (X_tilde=1 degenerate)"}
        Lb = _broadcast_foot_time(L, Xt, mode)
        Lb = np.broadcast_to(Lb, Xt.shape)
        X = np.where(Vt, Xt.astype(np.float64) * Lb, 0.0).astype(np.float32)
        return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                "formula": "X = L_l(t) * X_tilde"}
    if tid == "N_static_total":
        u = np.asarray(refs["u"], dtype=np.float64)
        if u.ndim != 2 or u.shape[-1] != 2:
            raise ValueError(
                f"N_static_total restore requires per-sample u [N,2], got "
                f"{u.shape}")
        if "u_valid" in refs:
            u_valid = np.asarray(refs["u_valid"], dtype=bool)
        else:
            u_valid = np.isfinite(u) & (u > 0)
        if u_valid.shape != u.shape:
            raise ValueError(
                f"N_static_total restore u_valid shape {u_valid.shape} != "
                f"u shape {u.shape}")
        if Xt.ndim < 3 or int(Xt.shape[0]) != int(u.shape[0]):
            raise ValueError(
                f"N_static_total restore expected X_tilde with batch "
                f"{u.shape[0]} and spatial axes, got {Xt.shape}")
        bshape = (u.shape[0], 2) + (1,) * (Xt.ndim - 2)
        u_b = np.broadcast_to(u.reshape(bshape), Xt.shape)
        good = np.broadcast_to(u_valid.reshape(bshape), Xt.shape)
        # Invalid/never-valid entries are restored as 0 with validity False.
        # Degenerate constant-zero groups (u_valid=False, V_tilde=True) keep
        # their validity and restore to the original valid zeros; u_valid is
        # never confused with zero output of an applied group.
        valid_out = Vt.copy()
        X = np.where(valid_out & good, u_b * Xt.astype(np.float64),
                     0.0).astype(np.float32)
        return {"X": X, "V": valid_out, "exact": True, "approximate": False,
                "formula": "X_{k,l i} = u_{k,l} * X_tilde_{k,l i}"}
    if tid == "N_r":
        cp = refs.get("coord_params") or {}
        if refs.get("coordinate_metadata_only") or refs.get(
                "numeric_change") is False:
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False,
                    "formula": "spatial field coordinate metadata unchanged "
                               "numerically; X = X_tilde"}
        if cp.get("identity", True):
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False, "formula": "c = D c_tilde + r0 (D=I)"}
        prop_role = refs.get("coordinate_role") or \
            component_properties(component_id).get("coordinate_role")
        origin = np.asarray(cp.get("origin", refs.get("origin", [0., 0.])),
                            dtype=np.float64)
        D = np.asarray(cp.get("scale", refs.get("scale", np.eye(2))),
                       dtype=np.float64)
        if D.ndim == 1:
            D = np.diag(D)
        if prop_role == "coord":
            X = np.einsum("ij,...j->...i", D, Xt.astype(np.float64)) + \
                origin[None, :]
        elif prop_role == "moment":
            X = np.einsum("ai,...ab,bj->...ij", D, Xt.astype(np.float64), D)
        elif prop_role == "coord_velocity":
            X = np.einsum("ij,...j->...i", D, Xt.astype(np.float64))
        else:
            raise ValueError(f"unhandled coordinate role {prop_role}")
        X = np.where(Vt, X, 0.0).astype(np.float32)
        return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                "formula": "c=D c_tilde + r0; K=D K_tilde D^T"}
    if tid == "N_z":
        mu = np.asarray(refs["mu"], dtype=np.float64)
        se = np.asarray(refs["sigma_eps"], dtype=np.float64)
        gshape = tuple(refs.get("group_shape", mu.shape))
        foot_axis = refs.get("foot_axis")
        mu_b = _zscore_broadcast_stats(mu, gshape, foot_axis, Xt.shape, "mu")
        se_b = _zscore_broadcast_stats(se, gshape, foot_axis, Xt.shape,
                                       "sigma_eps")
        X = np.where(Vt, se_b * Xt.astype(np.float64) + mu_b, 0.0).astype(
            np.float32)
        return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                "formula": "X = sigma_eps * X_tilde + mu"}
    if tid == "N_time_rel":
        role = refs.get("event_role")
        t_on = np.asarray(refs["event_t_on"], dtype=np.float64)
        D = np.asarray(refs["event_durations"], dtype=np.float64)
        shape = Xt.shape
        if len(shape) == 2:
            D_b, t_on_b = D, t_on
        else:
            shp = D.shape + (1,) * (len(shape) - 2)
            D_b = D.reshape(shp)
            t_on_b = t_on.reshape(shp)
        if role == "absolute_time":
            X = t_on_b + D_b * Xt.astype(np.float64)
            formula = "t = t_on + D_t * t_tilde"
        elif role == "interval":
            X = D_b * Xt.astype(np.float64)
            formula = "dt = D_t * dt_tilde"
        else:
            raise ValueError(f"unknown event role {role}")
        X = np.where(Vt, X, 0.0).astype(np.float32)
        return {"X": X, "V": Vt.copy(), "exact": True, "approximate": False,
                "formula": formula}
    if tid == "N_w":
        d = int(refs.get("d_k", 0))
        if d == 0:
            return {"X": np.array(Xt, copy=True), "V": Vt.copy(), "exact": True,
                    "approximate": False, "formula": "X = w^0 X_tilde"}
        w = np.asarray(refs["weight"], dtype=np.float64)
        wv = np.asarray(refs.get("weight_valid", np.ones(w.shape, bool)), bool)
        N = Xt.shape[0]
        w_pow = np.power(np.where(wv, w, 1.0), float(d)).reshape(
            (N,) + (1,) * (Xt.ndim - 1))
        w_b = np.broadcast_to(w_pow, Xt.shape)
        V = Vt & np.broadcast_to(wv.reshape(
            (N,) + (1,) * (Xt.ndim - 1)), Xt.shape)
        X = np.where(V, w_b * Xt.astype(np.float64), 0.0).astype(np.float32)
        return {"X": X, "V": V, "exact": True, "approximate": False,
                "formula": "X = w^{d_k} * X_tilde"}
    if tid == "N_tau":
        orig_shape = tuple(refs["original_shape"])
        frames = np.asarray(refs["phase_intervals_frames"], dtype=np.int64)
        valid_ev = np.asarray(refs["phase_intervals_valid"], dtype=bool)
        Tp = int(refs["phase_steps"])
        out = np.zeros(orig_shape, dtype=np.float32)
        V_out = np.zeros(orig_shape, dtype=bool)
        N = orig_shape[0]
        T_orig = orig_shape[1]
        tail = orig_shape[3:]
        for n in range(N):
            for f in range(2):
                if not bool(valid_ev[n, f]):
                    continue
                i0, i1 = int(frames[n, f, 0]), int(frames[n, f, 1])
                L = i1 - i0 + 1
                if L <= 1 or i0 < 0 or i1 >= T_orig:
                    continue
                src = np.asarray(Xt[n, :, f], dtype=np.float64)
                sv = np.asarray(Vt[n, :, f], dtype=bool)
                grid = np.linspace(0.0, Tp - 1.0, L)
                lo = np.floor(grid).astype(int)
                hi = np.minimum(lo + 1, Tp - 1)
                frac = (grid - lo).reshape((L,) + (1,) * len(tail))
                vals = src[lo] * (1.0 - frac) + src[hi] * frac
                vv = sv[lo] & ((hi == lo).reshape(
                    (L,) + (1,) * len(tail)) | sv[hi])
                out[n, i0:i1 + 1, f] = np.where(vv, vals, 0.0)
                V_out[n, i0:i1 + 1, f] = vv
        return {"X": out, "V": V_out, "exact": False, "approximate": True,
                "formula": "approximate interpolation back onto saved complete "
                           "event interval [i0,i1]; outside-event data and "
                           "resampling detail cannot be restored",
                "note_only_event_interval_restored": True}
    raise KeyError(f"Unknown treatment {tid}")


def _align_L_for_component(component_id, L, X_shape):
    L = np.asarray(L, dtype=np.float64)
    if L.shape == X_shape:
        return L
    if component_id == "bilateral.left":
        return L[:, :, 0:1]
    if component_id == "bilateral.right":
        return L[:, :, 1:2]
    if component_id == "bilateral.sum":
        return L.sum(axis=2, keepdims=True)
    if component_id == "bilateral.diff":
        return L[:, :, 0:1] - L[:, :, 1:2]
    if component_id in ("load.total", "bilateral.split"):
        return L
    return np.broadcast_to(L, X_shape)


def _zscore_broadcast_stats(arr, gshape, foot_axis, target_shape, name):
    a = np.asarray(arr, dtype=np.float64)
    X_ndim = len(target_shape)
    if len(gshape) == 1:
        bshape = (gshape[0],) + (1,) * (X_ndim - 1)
    else:
        bshape = [gshape[0]] + [1] * (X_ndim - 1)
        if foot_axis is None:
            raise ValueError(f"{name}: group shape {gshape} needs foot_axis")
        bshape[int(foot_axis)] = gshape[1]
        bshape = tuple(bshape)
    return np.broadcast_to(a.reshape(bshape), target_shape)


def physical_restoration_check(result, X_original, V_original=None):
    """Compare treatment output restored via ``restore_treatment`` with the
    original component array on valid elements."""
    if result.get("X_tilde") is None:
        return {"status": result.get("status"), "restore_available": False,
                "exact": False, "approximate": False,
                "max_abs_error": None, "n_valid": 0}
    restored = restore_treatment(
        result["treatment_id"], result["component_id"], result["X_tilde"],
        result["refs"], result.get("V_tilde"))
    X = np.asarray(X_original, dtype=np.float64)
    V = np.ones(X.shape, dtype=bool) if V_original is None else \
        np.asarray(V_original, dtype=bool)
    Vr = restored["V"]
    if Vr is None:
        Vr = np.zeros(X.shape, dtype=bool)
    Vcomp = V & np.asarray(Vr, bool) & (np.asarray(restored["X"]).shape == X.shape)
    if restored["X"] is not None and np.asarray(restored["X"]).shape != X.shape:
        # approximate event resampling restores only event interval subset
        return {"status": result.get("status"), "restore_available": True,
                "exact": bool(restored["exact"]),
                "approximate": bool(restored["approximate"]),
                "max_abs_error": None, "n_valid": 0,
                "restored_shape": list(np.asarray(restored["X"]).shape),
                "original_shape": list(X.shape),
                "formula": restored["formula"],
                "note": "shape differs from original; approximate "
                        "event-interval restore only"}
    if not bool(Vcomp.any()):
        return {"status": result.get("status"), "restore_available": True,
                "exact": bool(restored["exact"]),
                "approximate": bool(restored["approximate"]),
                "max_abs_error": None, "n_valid": 0,
                "formula": restored["formula"]}
    err = float(np.max(np.abs(
        np.asarray(restored["X"], np.float64)[Vcomp] - X[Vcomp])))
    return {
        "status": result.get("status"),
        "restore_available": True,
        "exact": bool(restored["exact"]),
        "approximate": bool(restored["approximate"]),
        "max_abs_error": err,
        "n_valid": int(Vcomp.sum()),
        "formula": restored["formula"],
        "restored": restored,
    }
