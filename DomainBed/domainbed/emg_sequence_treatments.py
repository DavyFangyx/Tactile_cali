"""Native-time EMG Stage-2 treatments for complete-trial objects.

Treatments operate on already derived native complete-trial objects BEFORE
structure adaptation.  Each returned result carries explicit status
(``applied`` | ``identity`` | ``degenerate`` | ``not_applicable`` |
``missing_reference``), formula, restoration relation, removed quantity and
validity.  No external rest/MVC/fixed static reference exists in MovePort
EMG v1; reference-dependent treatments return ``missing_reference`` and never
fabricate a zero/other-subject reference.
"""
from __future__ import annotations

import numpy as np

from domainbed import emg_sequence_specs as SPECS

STATUSES = ("applied", "identity", "degenerate", "not_applicable",
            "missing_reference")
EVALUABLE_TREATMENT_STATUSES = ("applied", "identity", "degenerate")

TREATMENT_SPECS = {
    "N0": {
        "name": "identity",
        "description": "N0(X)=X complete native object identity control",
    },
    "N_cur_rms": {
        "name": "current_instance_per_channel_rms_normalization",
        "description": (
            "x_tilde[n,c] = x[n,c] / max(a_c, 1e-12) where a_c is the "
            "complete-trial per-channel RMS of centered waveform x; restore "
            "x = a_c * x_tilde.  Removes complete-instance RMS amplitude."),
    },
    "N_dc": {
        "name": "remove_dc_reference_offset",
        "description": (
            "r_tilde[n,c] = r[n,c] - mu_c with complete-trial mean mu_c; "
            "restore r = mu_c + r_tilde.  De-DC is not removal of sustained "
            "muscle activation."),
    },
    "N_spec_total": {
        "name": "spectral_total_normalization",
        "description": (
            "p_tilde = p / A_c or S_tilde = S / A_c (complete-trial channel "
            "mean-square A_c = sum_k p_c = sum_k S_c*df); restore "
            "p = A_c * p_tilde.  Removes spectral total scale; does not "
            "guarantee removal of identity."),
    },
    "N_group_left": {
        "name": "remove_left_leg_muscle_group",
        "description": (
            "X_tilde = (1-m_Omega) X with m_Omega = left_leg canonical mask; "
            "removed channels masked in V_tilde; restore X = X_tilde + "
            "m_Omega X (exact additive channel-group split)."),
    },
    "N_group_right": {
        "name": "remove_right_leg_muscle_group",
        "description": (
            "X_tilde = (1-m_Omega) X with m_Omega = right_leg canonical "
            "mask; restore X = X_tilde + m_Omega X."),
    },
    "N_ref_amp": {
        "name": "fixed_reference_amplitude_normalization",
        "description": (
            "X_tilde = X / max(a_c^0, eps) using an explicit external fixed "
            "reference amplitude a_c^0; restore a_c^0 * X_tilde.  Requires "
            "reference; missing_reference in EMG v1."),
    },
    "N_ref_baseline": {
        "name": "remove_reference_envelope_baseline",
        "description": (
            "e_tilde = e - e_c^0 using explicit reference envelope baseline; "
            "restore e = e_c^0 + e_tilde; residual not nonnegative envelope. "
            "Requires reference; missing_reference in EMG v1."),
    },
    "N_ref_q": {
        "name": "remove_reference_spectral_shape",
        "description": (
            "q_tilde = q - q_c^0 using explicit reference spectral shape; "
            "restore q = q_c^0 + q_tilde; difference not a probability "
            "distribution.  Requires reference; missing_reference in EMG v1."),
    },
}

REFERENCE_REQUIRED = {"N_ref_amp", "N_ref_baseline", "N_ref_q"}

CUR_RMS_APPLICABLE = {"wave.centered"}
DC_APPLICABLE = {"wave.raw"}
SPEC_TOTAL_APPLICABLE = {"spec.p", "spec.S"}
GROUP_APPLICABLE = {
    "wave.raw", "wave.centered", "wave.u", "wave.abs_v", "wave.square_z",
    "env.e", "env.v_env", "env.xi", "spec.D", "spec.p", "spec.S", "spec.q",
    "coord.eta",
}
REF_AMP_APPLICABLE = {"amp.a", "wave.centered"}
REF_BASELINE_APPLICABLE = {"env.e"}
REF_Q_APPLICABLE = {"spec.q"}

GROUP_MASKS_CANONICAL = {
    "left_leg": np.asarray([[1.0] * 8, [0.0] * 8], dtype=np.float64),
    "right_leg": np.asarray([[0.0] * 8, [1.0] * 8], dtype=np.float64),
}
GROUP_MASKS_FLAT16 = {
    "left_leg": [1] * 8 + [0] * 8,
    "right_leg": [0] * 8 + [1] * 8,
}


def normalize_treatment_id(treatment_id: str) -> str:
    if treatment_id in TREATMENT_SPECS:
        return treatment_id
    raise KeyError(f"Unknown EMG treatment {treatment_id!r}. Known: "
                   f"{list(TREATMENT_SPECS)}")


def applicability(component_id: str, treatment_id: str):
    tid = normalize_treatment_id(treatment_id)
    if tid == "N0":
        return "identity", "identity control X_tilde=X"
    if tid == "N_cur_rms":
        if component_id in CUR_RMS_APPLICABLE:
            return "applied", "complete-instance per-channel RMS normalization"
        return "not_applicable", (
            f"{component_id} is not centered waveform x=a*u; RMS "
            "normalization applies to wave.centered")
    if tid == "N_dc":
        if component_id in DC_APPLICABLE:
            return "applied", "complete-trial per-channel mean removal from r"
        return "not_applicable", (
            f"{component_id} is not raw waveform; de-DC applies to wave.raw")
    if tid == "N_spec_total":
        if component_id in SPEC_TOTAL_APPLICABLE:
            return "applied", "spectral total A_c normalization"
        return "not_applicable", (
            f"{component_id} is not spec.p/spec.S; spectral total "
            "normalization applies to power/PSD spectra")
    if tid in ("N_group_left", "N_group_right"):
        if component_id in GROUP_APPLICABLE:
            return "applied", ("remove canonical leg channel group via "
                               "additive mask")
        return "not_applicable", (
            f"{component_id} shape/semantics do not support additive "
            "canonical leg channel group removal")
    if tid == "N_ref_amp":
        if component_id in REF_AMP_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external fixed reference amplitude "
                "a_c^0 (rest/MVC/fixed) is available in EMG v1; still is a "
                "posture condition, not rest; zero/other-subject reference "
                "not fabricated")
        return "not_applicable", "not applicable to fixed reference amplitude"
    if tid == "N_ref_baseline":
        if component_id in REF_BASELINE_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external reference envelope baseline "
                "e_c^0 is available in EMG v1; zero reference not fabricated")
        return "not_applicable", "not applicable to envelope baseline"
    if tid == "N_ref_q":
        if component_id in REF_Q_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external reference spectral shape "
                "q_c^0 is available in EMG v1; zero reference not fabricated")
        return "not_applicable", "not applicable to spectral-shape reference"
    raise KeyError(tid)


def _result(component_id, tid, status, reason, X_tilde=None, V_tilde=None,
            formula="", restore=None, removed=None, refs=None,
            applied=False, identity=False, meta=None):
    return {
        "treatment_id": tid,
        "component_id": component_id,
        "status": status,
        "applied": bool(applied),
        "identity": bool(identity),
        "reason": reason,
        "formula": formula,
        "restore": restore or {},
        "X_tilde": X_tilde,
        "V_tilde": V_tilde,
        "removed": removed or {},
        "refs": refs or {},
        "meta": meta or {},
    }


def _channel_axes_mask(mask28, shape):
    if len(shape) < 2 or tuple(shape[-2:]) != (2, 8):
        raise ValueError(f"expected trailing channel axes (2,8), got "
                         f"shape {shape}")
    bshape = (1,) * (len(shape) - 2) + (2, 8)
    return np.broadcast_to(mask28.reshape(bshape), shape)


def apply_treatment(treatment_id: str, component_id: str, X, V, spec,
                    ops: dict | None = None, params=None) -> dict:
    tid = normalize_treatment_id(treatment_id)
    X = np.asarray(X)
    V = np.asarray(V, dtype=bool)
    if X.shape != V.shape:
        raise ValueError(f"X/V shape mismatch {X.shape} vs {V.shape}")
    st, reason = applicability(component_id, tid)
    if st in ("not_applicable", "missing_reference"):
        return _result(
            component_id, tid, st, reason,
            formula=TREATMENT_SPECS[tid]["description"],
            restore={"formula": "not_applicable_or_missing_reference",
                     "exact": False, "available": False},
            meta={
                "treatment_name": TREATMENT_SPECS[tid]["name"],
                "applicability_reason": reason,
                "reference_source": None,
                "reference_units": None,
                "reference_available_conditions": None,
                "missing_reference": tid in REFERENCE_REQUIRED,
                "no_reference_fabricated": tid in REFERENCE_REQUIRED,
            })
    if tid == "N0":
        return _result(
            component_id, tid, "identity", reason,
            X_tilde=X.copy(), V_tilde=V.copy(),
            formula="X_tilde = X",
            restore={"formula": "X = X_tilde", "exact": True,
                     "approximate": False, "available": True},
            applied=True, identity=True,
            meta={"treatment_name": TREATMENT_SPECS[tid]["name"],
                  "applicability_reason": reason,
                  "reference_source": None})
    Xf = np.asarray(X, dtype=np.float64) if not np.iscomplexobj(X) else X
    meta = {"treatment_name": TREATMENT_SPECS[tid]["name"],
            "applicability_reason": reason,
            "reference_source": None, "reference_units": None,
            "reference_available_conditions": None,
            "treatment_axis": "complete_native_time_axis",
            "applied_before_length_adaptation": True}
    if tid == "N_cur_rms":
        if Xf.ndim != 3 or Xf.shape[1:] != (2, 8):
            return _result(component_id, tid, "not_applicable",
                           "component shape does not have [N,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        a = np.sqrt(np.mean(Xf * Xf, axis=0))
        eps = SPECS.ZERO_RMS_THRESHOLD
        active = a > eps
        a_eps = np.maximum(a, eps)
        act_b = active[None, :, :]
        Xt = np.where(act_b, Xf / a_eps[None, :, :], 0.0)
        Vt = V & np.broadcast_to(act_b, V.shape)
        meta.update({
            "removed_quantities": {"a_c": [2, 8]},
            "removed_quantity_keys": ["a_curve", "a_eps"],
            "degenerate_rule": ("a_c<=1e-12 -> V_tilde=False, X_tilde stored "
                                "0 by convention (not observed zero)"),
            "amplitude_degree": {"input_component_degree": 1,
                                 "output_degree": 0,
                                 "scaler_degree": -1},
            "output_unit": "dimensionless",
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float64), V_tilde=Vt,
            formula="x_tilde[n,c]=x[n,c]/max(a_c,1e-12); "
                    "a_c=sqrt(mean_n x[n,c]^2) on complete trial",
            restore={"formula": "x = a_c * x_tilde on active channels",
                     "exact": True, "approximate": False, "available": True},
            removed={"a_curve": a, "a_eps": a_eps, "active_channel_mask": active},
            refs={"a_curve": a, "a_eps": a_eps, "active_channel_mask": active},
            applied=True, meta=meta)
    if tid == "N_dc":
        if Xf.ndim != 3 or Xf.shape[1:] != (2, 8):
            return _result(component_id, tid, "not_applicable",
                           "component shape does not have [N,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        mu = np.mean(Xf, axis=0, dtype=np.float64)
        Xt = Xf - mu[None, :, :]
        meta.update({
            "removed_quantities": {"mu_c": [2, 8]},
            "removed_quantity_keys": ["mu_curve"],
            "output_unit": "uV",
            "note": "de-DC is not removal of sustained activation",
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float64), V_tilde=V.copy(),
            formula="r_tilde[n,c]=r[n,c]-mu_c; mu_c=mean_n r[n,c]",
            restore={"formula": "r = mu_c + r_tilde",
                     "exact": True, "approximate": False, "available": True},
            removed={"mu_curve": mu}, refs={"mu_curve": mu},
            applied=True, meta=meta)
    if tid == "N_spec_total":
        if ops is None:
            return _result(component_id, tid, "not_applicable",
                           "native operators required for spectral total A_c",
                           formula=TREATMENT_SPECS[tid]["description"])
        A = np.asarray(ops["A"], dtype=np.float64)
        active = A > SPECS.ZERO_RMS_THRESHOLD
        A_eps = np.where(active, A, 1.0)
        if Xf.ndim != 3 or Xf.shape[1:] != (2, 8):
            return _result(component_id, tid, "not_applicable",
                           "spectral component shape not [K,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        Xt = np.zeros_like(Xf, dtype=np.float64)
        for s in range(2):
            for m in range(8):
                if active[s, m]:
                    Xt[:, s, m] = Xf[:, s, m] / A_eps[s, m]
        act_b = active[None, :, :]
        Vt = V & np.broadcast_to(act_b, V.shape)
        meta.update({
            "removed_quantities": {"A_c": [2, 8]},
            "removed_quantity_keys": ["A_c"],
            "output_unit": ("dimensionless" if component_id == "spec.p"
                            else "1/Hz"),
            "degenerate_rule": ("A_c=0 -> V_tilde=False, X_tilde stored 0, "
                                "not treated as observed shape"),
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float64), V_tilde=Vt,
            formula=("p_tilde = p / A_c, S_tilde = S / A_c with "
                     "A_c=sum_k p_c=sum_k S_c*delta_f_native"),
            restore={"formula": "X = A_c * X_tilde on active channels",
                     "exact": True, "approximate": False, "available": True},
            removed={"A_c": A, "active_channel_mask": active},
            refs={"A_c": A, "active_channel_mask": active},
            applied=True, meta=meta)
    if tid in ("N_group_left", "N_group_right"):
        group = "left_leg" if tid == "N_group_left" else "right_leg"
        mask28 = GROUP_MASKS_CANONICAL[group]
        try:
            mb = _channel_axes_mask(mask28, Xf.shape)
        except ValueError:
            return _result(component_id, tid, "not_applicable",
                           "shape lacks trailing [2,8] channel axes",
                           formula=TREATMENT_SPECS[tid]["description"])
        if np.iscomplexobj(Xf):
            Xt = Xf * (1.0 - mb)
            removed = Xf * mb
        else:
            Xt = Xf * (1.0 - mb)
            removed = Xf * mb
        Vt = V & ~(mb.astype(bool))
        meta.update({
            "removed_quantities": {"removed_channel_group": group},
            "removed_quantity_keys": ["removed_group_array"],
            "removed_group_name": group,
            "removed_group_mask_canonical": mask28.astype(int).tolist(),
            "removed_group_mask_flat16": GROUP_MASKS_FLAT16[group],
            "removed_entries_masked_in_validity": True,
            "output_unit": spec.get("unit") if isinstance(spec, dict)
            else None,
        })
        if np.iscomplexobj(Xt):
            X_tilde_out = Xt.astype(np.complex128)
        else:
            X_tilde_out = Xt.astype(np.float64)
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=X_tilde_out, V_tilde=Vt,
            formula=("X_tilde=(1-m_Omega)*X; removed channels masked in "
                     "V_tilde and saved as removed reference"),
            restore={"formula": "X = X_tilde + m_Omega*X_removed",
                     "exact": True, "approximate": False, "available": True},
            removed={"removed_group_array": removed},
            refs={"removed_group_array": removed},
            applied=True, meta=meta)
    raise KeyError(tid)


def restore_treatment(treatment_id: str, component_id: str, X_tilde, refs,
                      V_tilde=None, *, spec=None, ops=None,
                      V_original=None) -> dict:
    tid = normalize_treatment_id(treatment_id)
    Xt = np.asarray(X_tilde)
    refs = refs or {}
    st, _ = applicability(component_id, tid)
    if st in ("not_applicable", "missing_reference"):
        return {"X": None, "exact": False, "available": False,
                "reason": st}
    if tid == "N0":
        return {"X": np.array(Xt, copy=True), "exact": True, "available": True,
                "formula": "X = X_tilde"}
    if tid == "N_cur_rms":
        a = np.asarray(refs["a_curve"], dtype=np.float64)
        active = np.asarray(refs["active_channel_mask"], dtype=bool)
        Xr = np.zeros_like(Xt, dtype=np.float64)
        for s in range(2):
            for m in range(8):
                if active[s, m]:
                    Xr[:, s, m] = a[s, m] * Xt[:, s, m].astype(np.float64)
        return {"X": Xr, "exact": True, "available": True,
                "formula": "x = a_c * x_tilde"}
    if tid == "N_dc":
        mu = np.asarray(refs["mu_curve"], dtype=np.float64)
        Xr = Xt.astype(np.float64) + mu[None, :, :]
        return {"X": Xr, "exact": True, "available": True,
                "formula": "r = mu_c + r_tilde"}
    if tid == "N_spec_total":
        A = np.asarray(refs["A_c"], dtype=np.float64)
        active = np.asarray(refs["active_channel_mask"], dtype=bool)
        Xr = np.zeros_like(Xt, dtype=np.float64)
        for s in range(2):
            for m in range(8):
                if active[s, m]:
                    Xr[:, s, m] = A[s, m] * Xt[:, s, m].astype(np.float64)
        return {"X": Xr, "exact": True, "available": True,
                "formula": "X = A_c * X_tilde (zero for degenerate channels)"}
    if tid in ("N_group_left", "N_group_right"):
        removed = np.asarray(refs["removed_group_array"])
        if np.iscomplexobj(Xt) or np.iscomplexobj(removed):
            Xr = Xt.astype(np.complex128) + removed.astype(np.complex128)
        else:
            Xr = Xt.astype(np.float64) + removed.astype(np.float64)
        return {"X": Xr, "exact": True, "available": True,
                "formula": "X = X_tilde + removed_group_array"}
    raise KeyError(tid)


def list_treatments():
    return list(TREATMENT_SPECS.keys())
