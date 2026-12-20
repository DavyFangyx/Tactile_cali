"""EMG Stage-2 treatment contract (EMG-only module).

Mirrors the tactile component x treatment interface: every treatment returns
an explicit status (applied | identity | degenerate | not_applicable |
missing_reference), formula, restoration relation, removed quantities,
output validity and metadata.  Treatments operate on already derived Stage-1
components.  No external rest/MVC/fixed reference is available in EMG v1, so
reference-dependent treatments explicitly return missing_reference and are
never fabricated with zero references.
"""
from __future__ import annotations

import numpy as np

STATUSES = ("applied", "identity", "degenerate", "not_applicable",
            "missing_reference")

TREATMENT_SPECS = {
    "N0": {"name": "identity", "description": "N0(X)=X"},
    "N_cur_rms": {
        "name": "current_window_per_channel_rms_normalization",
        "description": "x_tilde = x / max(a_c, 1e-12) (per window per channel); restore a_c * x_tilde. Removes current-window RMS amplitude; degenerate channels V=0.",
    },
    "N_dc": {
        "name": "remove_dc_reference_offset",
        "description": "r_tilde = r - mu_c (window mean per channel); restore r = mu_c + r_tilde. De-DC is not removal of sustained activation.",
    },
    "N_spec_total": {
        "name": "spectral_total_normalization",
        "description": "p_tilde=p/A_c (or S_tilde=S/A_c); restore A_c * X_tilde; A_c=sum_k p_c[k] (Parseval). Removes total mean-square spectral scale; does not guarantee removal of identity.",
    },
    "N_group_left": {
        "name": "remove_left_leg_muscle_group",
        "description": "X_tilde=(1-m_Omega)X with m_Omega=left_leg mask (canonical flat16 left 8); restore X=X_tilde+m_Omega X; exact additive channel split.",
    },
    "N_group_right": {
        "name": "remove_right_leg_muscle_group",
        "description": "X_tilde=(1-m_Omega)X with m_Omega=right_leg mask; restore X=X_tilde+m_Omega X.",
    },
    "N_ref_amp": {
        "name": "fixed_reference_amplitude_normalization",
        "description": "X_tilde=X/max(a_c^0,eps) using an explicit external reference a_c^0; restore a_c^0 * X_tilde. Requires reference (missing_reference in v1).",
    },
    "N_ref_baseline": {
        "name": "remove_reference_envelope_baseline",
        "description": "e_tilde=e-e_c^0 with explicit reference envelope baseline; restore e=e_c^0+e_tilde; residual not a nonnegative envelope. Requires reference (missing_reference in v1).",
    },
    "N_ref_q": {
        "name": "remove_reference_spectral_shape",
        "description": "q_tilde=q_c-q_c^0 with explicit reference spectral shape; restore q=q_c^0+q_tilde; difference not a probability distribution. Requires reference (missing_reference in v1).",
    },
}

TREATMENT_ALIASES = {
    "identity": "N0", "id": "N0", "n0": "N0",
    "cur_rms": "N_cur_rms", "rms": "N_cur_rms", "N_r": "N_cur_rms",
    "dc": "N_dc", "dedc": "N_dc", "N_mu": "N_dc",
    "spec_total": "N_spec_total", "spectral_total": "N_spec_total",
    "group_left": "N_group_left", "left_leg": "N_group_left",
    "group_right": "N_group_right", "right_leg": "N_group_right",
    "ref_amp": "N_ref_amp", "ref_baseline": "N_ref_baseline",
    "ref_q": "N_ref_q",
}

REFERENCE_REQUIRED = {"N_ref_amp", "N_ref_baseline", "N_ref_q"}

# Applicability (component x treatment).  Unlisted combinations are
# explicitly not_applicable; N0 is identity for every component.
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

GROUP_MASKS_FLAT16 = {
    "left_leg": [1] * 8 + [0] * 8,
    "right_leg": [0] * 8 + [1] * 8,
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
    raise KeyError(f"Unknown EMG treatment {treatment_id!r}. Known: "
                   f"{list(TREATMENT_SPECS)}")


def applicability(component_id, treatment_id):
    """Return (status, reason) for component x treatment before data check."""
    tid = normalize_treatment_id(treatment_id)
    if tid == "N0":
        return "identity", "identity control X_tilde=X"
    if tid == "N_cur_rms":
        if component_id in CUR_RMS_APPLICABLE:
            return "applied", "current-window per-channel RMS normalization"
        return "not_applicable", (
            f"{component_id} is not a centered waveform component; RMS "
            "normalization applies to wave.centered (x=a*u)")
    if tid == "N_dc":
        if component_id in DC_APPLICABLE:
            return "applied", "window per-channel mean removal from raw r"
        return "not_applicable", (
            f"{component_id} is not raw waveform; de-DC applies to wave.raw")
    if tid == "N_spec_total":
        if component_id in SPEC_TOTAL_APPLICABLE:
            return "applied", "spectral total A_c normalization"
        return "not_applicable", (
            f"{component_id} is not spec.p/spec.S; spectral total "
            "normalization applies to power/PSD spectra")
    if tid == "N_group_left":
        if component_id in GROUP_APPLICABLE:
            return "applied", "remove left-leg channels via canonical mask"
        return "not_applicable", (
            f"{component_id} shape/semantics do not support additive "
            "left-leg channel group removal")
    if tid == "N_group_right":
        if component_id in GROUP_APPLICABLE:
            return "applied", "remove right-leg channels via canonical mask"
        return "not_applicable", (
            f"{component_id} shape/semantics do not support additive "
            "right-leg channel group removal")
    if tid == "N_ref_amp":
        if component_id in REF_AMP_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external fixed reference amplitude "
                "a_c^0 (rest/MVC/fixed) is registered in EMG v1; zero "
                "reference not fabricated")
        return "not_applicable", (
            f"{component_id} not applicable to fixed reference amplitude")
    if tid == "N_ref_baseline":
        if component_id in REF_BASELINE_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external reference envelope baseline "
                "e_c^0 is registered in EMG v1; zero reference not fabricated")
        return "not_applicable", (
            f"{component_id} not applicable to envelope baseline reference")
    if tid == "N_ref_q":
        if component_id in REF_Q_APPLICABLE:
            return "missing_reference", (
                "missing_reference: no external reference spectral shape "
                "q_c^0 is registered in EMG v1; zero reference not fabricated")
        return "not_applicable", (
            f"{component_id} not applicable to spectral-shape reference")
    raise KeyError(tid)


def _result(component_id, tid, status, reason, X_tilde=None, V_tilde=None,
            formula="", restore=None, removed=None, refs=None,
            applied=False, identity=False, meta=None):
    return {
        "treatment_id": tid, "component_id": component_id,
        "status": status, "applied": bool(applied),
        "identity": bool(identity), "reason": reason,
        "formula": formula, "restore": restore or {},
        "X_tilde": X_tilde, "V_tilde": V_tilde,
        "removed": removed or {}, "refs": refs or {},
        "meta": meta or {},
    }


def _binary_valid_mask(V, X_tilde_shape):
    return V


def apply_emg_treatment(treatment_id, component_id, X, V, spec,
                        params=None):
    """Apply one EMG treatment to component X (sample axis first) with V."""
    tid = normalize_treatment_id(treatment_id)
    params = dict(params or {})
    X = np.asarray(X)
    V = np.asarray(V, dtype=bool)
    if X.ndim < 1 or V.shape != X.shape:
        raise ValueError(f"X/V shape mismatch: {X.shape} vs {V.shape}")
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
            })
    if tid == "N0":
        return _result(
            component_id, tid, "identity", reason,
            X_tilde=X.copy(), V_tilde=V.copy(),
            formula="X_tilde = X",
            restore={"formula": "X = X_tilde", "exact": True,
                     "approximate": False, "available": True},
            refs={}, removed={},
            applied=True, identity=True,
            meta={"treatment_name": TREATMENT_SPECS[tid]["name"],
                  "applicability_reason": reason,
                  "reference_source": None})

    Xf = np.asarray(X, dtype=np.float64)
    removed = {}
    refs = {}
    meta = {"treatment_name": TREATMENT_SPECS[tid]["name"],
            "applicability_reason": reason,
            "reference_source": None, "reference_units": None,
            "reference_available_conditions": None}

    if tid == "N_cur_rms":
        if X.ndim != 4:
            return _result(component_id, tid, "not_applicable",
                           "component shape does not have time axis [N,T,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        a = np.sqrt(np.mean(Xf * Xf, axis=1))  # [N,2,8] uV
        eps = 1e-12
        active = a > eps
        a_eps = np.maximum(a, eps)
        # broadcasting active over time axis
        act_b = active[:, None, :, :]
        Xt = np.where(act_b, Xf / a_eps[:, None, :, :], 0.0)
        Vt = np.broadcast_to(act_b, V.shape).copy()
        removed = {"a_curve": a, "a_eps": a_eps,
                   "active_channel_mask": active}
        refs = {"a_curve": a, "a_eps": a_eps}
        meta.update({
            "removed_quantities": {"a_c": list(shape := a.shape)},
            "removed_quantity_keys": ["a_curve", "a_eps"],
            "degenerate_rule": "a_c<=1e-12 -> V_tilde=0, X_tilde stored 0 "
                               "by convention (not observed zero)",
            "amplitude_degree": {"input_component_degree": 1,
                                 "output_degree": 0,
                                 "scaler_degree": -1},
            "output_unit": "dimensionless",
            "output_validity": {"n_valid": int(Vt.sum()),
                                "n_total": int(Vt.size),
                                "n_degenerate_elements": int((~Vt).sum())},
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float32), V_tilde=Vt,
            formula="x_tilde[n,c] = x[n,c] / max(a_c, 1e-12); "
                    "a_c=sqrt(mean_n x[n,c]^2)",
            restore={"formula": "x = a_c * x_tilde (on V_tilde=True)",
                     "exact": True, "approximate": False, "available": True},
            removed={k: v for k, v in removed.items()},
            refs=refs, applied=True, meta=meta)

    if tid == "N_dc":
        if X.ndim != 4:
            return _result(component_id, tid, "not_applicable",
                           "raw waveform shape must be [N,T,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        mu = np.mean(Xf, axis=1)  # [N,2,8] (float64)
        Xt = Xf - mu[:, None, :, :]
        Vt = V.copy()
        removed = {"mu": mu}
        refs = {"mu": mu}
        meta.update({
            "removed_quantities": {"mu": list(mu.shape)},
            "removed_quantity_keys": ["mu"],
            "amplitude_degree": {"input_component_degree": 1,
                                 "output_degree": 1, "scaler_degree": 0},
            "output_unit": "uV",
            "note": "de-DC removes window per-channel mean only; it is not "
                    "removal of sustained muscle activation and near-zero "
                    "mean does not imply inactivity",
            "output_validity": {"n_valid": int(Vt.sum()),
                                "n_total": int(Vt.size)},
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float32), V_tilde=Vt,
            formula="r_tilde[n,c] = r[n,c] - mu_c, mu_c=mean_n r[n,c]",
            restore={"formula": "r = mu_c + r_tilde", "exact": True,
                     "approximate": False, "available": True},
            removed=removed, refs=refs, applied=True, meta=meta)

    if tid == "N_spec_total":
        # axis 0 is sample, axis 1 frequency k=0..500, axis 2 side, axis 3 muscle
        if X.ndim != 4:
            return _result(component_id, tid, "not_applicable",
                           "spectral component shape must be [N,K,2,8]",
                           formula=TREATMENT_SPECS[tid]["description"])
        delta_f = 2.0
        if component_id == "spec.S":
            A_c = np.sum(Xf, axis=1) * delta_f  # [N,2,8]
        else:
            A_c = np.sum(Xf, axis=1)
        eps = 1e-12
        active = A_c > eps
        A_eps = np.maximum(A_c, eps)
        act_b = active[:, None, :, :]
        Xt = np.where(act_b, Xf / A_eps[:, None, :, :], 0.0)
        Vt = np.broadcast_to(act_b, V.shape).copy()
        removed = {"A_c": A_c, "A_eps": A_eps, "active_channel_mask": active}
        refs = {"A_c": A_c, "A_eps": A_eps}
        meta.update({
            "removed_quantities": {"A_c": list(A_c.shape)},
            "removed_quantity_keys": ["A_c", "A_eps"],
            "amplitude_degree": {"input_component_degree": 2 if
                                 component_id == "spec.p" else 2,
                                 "output_degree": 0,
                                 "scaler_degree": -2},
            "output_unit": "dimensionless" if component_id == "spec.p"
            else "1/Hz",
            "degenerate_rule": "A_c<=1e-12 -> V_tilde=0",
            "note": "spectral total normalization removes mean-square scale; "
                    "it does not by itself guarantee removal of identity",
            "output_validity": {"n_valid": int(Vt.sum()),
                                "n_total": int(Vt.size)},
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float32), V_tilde=Vt,
            formula="p_tilde=p/A_c (S_tilde=S/A_c); A_c=sum_k p_c[k]",
            restore={"formula": "p = A_c * p_tilde (S=A_c*S_tilde)",
                     "exact": True, "approximate": False, "available": True},
            removed=removed, refs=refs, applied=True, meta=meta)

    if tid in ("N_group_left", "N_group_right"):
        if X.ndim < 3 or tuple(X.shape[-2:]) != (2, 8):
            return _result(component_id, tid, "not_applicable",
                           "component trailing shape must be (2,8)",
                           formula=TREATMENT_SPECS[tid]["description"])
        key = "left_leg" if tid == "N_group_left" else "right_leg"
        m = np.asarray(GROUP_MASKS_FLAT16[key], dtype=np.float64).reshape(2, 8)
        mb = m
        while mb.ndim < X.ndim:
            mb = mb[None, ...]
        removed_arr = Xf * mb
        Xt = Xf * (1.0 - mb)
        removed = {key: removed_arr, "mask": m}
        refs = {"mask": m}
        meta.update({
            "mask_id": key,
            "mask_flat16": GROUP_MASKS_FLAT16[key],
            "removed_quantities": {key: list(removed_arr.shape)},
            "removed_quantity_keys": [key],
            "amplitude_degree": {"input_component_degree": 1,
                                 "output_degree": 1, "scaler_degree": 0},
            "output_unit": spec.get("unit", "same_as_source"),
            "note": "X_tilde=(1-m_Omega)X; intentional masked zeros are "
                    "removal, not missing data; restore by matched-channel sum",
            "output_validity": {"n_valid": int(V.sum()),
                                "n_total": int(V.size)},
        })
        return _result(
            component_id, tid, "applied", reason,
            X_tilde=Xt.astype(np.float32), V_tilde=V.copy(),
            formula=f"X_tilde=(1-m_{key}) X; removed X_Omega=m_{key} X",
            restore={"formula": f"X = X_tilde + removed_{key}",
                     "exact": True, "approximate": False, "available": True},
            removed=removed, refs=refs, applied=True, meta=meta)

    raise RuntimeError(f"unhandled treatment {tid}")


def restore_emg_treatment(treatment_id, component_id, X_tilde, V_tilde,
                          refs, removed, spec=None):
    """Restore original component values on valid support."""
    tid = normalize_treatment_id(treatment_id)
    Xt = np.asarray(X_tilde, dtype=np.float64)
    Vt = np.asarray(V_tilde, dtype=bool) if V_tilde is not None else None
    if tid == "N0":
        return Xt.copy(), {
            "status": "applied", "restore_formula": "X = X_tilde",
            "restore_exact": True, "restore_approximate": False,
            "available": True}
    if tid == "N_cur_rms":
        a_eps = np.asarray(refs["a_eps"], dtype=np.float64)
        if a_eps.ndim == 3:
            a_eps = a_eps[:, None, :, :]
        Xr = a_eps * Xt
        return Xr, {
            "status": "applied",
            "restore_formula": "x = a_eps * x_tilde",
            "restore_exact": True, "restore_approximate": False,
            "available": True}
    if tid == "N_dc":
        mu = np.asarray(refs["mu"], dtype=np.float64)
        Xr = mu[:, None, :, :] + Xt
        return Xr, {
            "status": "applied", "restore_formula": "r = mu + r_tilde",
            "restore_exact": True, "restore_approximate": False,
            "available": True}
    if tid == "N_spec_total":
        A_eps = np.asarray(refs["A_eps"], dtype=np.float64)
        Xr = A_eps[:, None, :, :] * Xt
        return Xr, {
            "status": "applied", "restore_formula": "X = A_eps * X_tilde",
            "restore_exact": True, "restore_approximate": False,
            "available": True}
    if tid in ("N_group_left", "N_group_right"):
        key = "left_leg" if tid == "N_group_left" else "right_leg"
        rem = np.asarray(removed[key], dtype=np.float64)
        Xr = Xt + rem
        return Xr, {
            "status": "applied",
            "restore_formula": f"X = X_tilde + removed_{key}",
            "restore_exact": True, "restore_approximate": False,
            "available": True}
    raise KeyError(f"restore not applicable for treatment {tid}")


def restoration_check(treatment_id, component_id, X_original, V_original,
                      X_tilde, V_tilde, refs, removed, spec=None,
                      chunk=256):
    """Numerical restoration check on common valid support.

    Chunked over the sample axis to avoid multi-GB temporary arrays for full
    waveform/spectrum components.
    """
    Xo = np.asarray(X_original)
    Vo = np.asarray(V_original, dtype=bool)
    Vt = np.asarray(V_tilde, dtype=bool) if V_tilde is not None else Vo
    Xt = np.asarray(X_tilde)
    n = int(Xo.shape[0])

    def _slice_sample(arr, s, e):
        a = np.asarray(arr)
        if a.ndim > 0 and a.shape[0] == n:
            return a[s:e]
        return a

    max_err, mean_err, n_valid = 0.0, 0.0, 0
    sum_abs = 0.0
    info = None
    for s in range(0, n, max(1, int(chunk))):
        e = min(n, s + max(1, int(chunk)))
        xo = np.asarray(Xo[s:e], dtype=np.float64)
        co = Vo[s:e] & Vt[s:e]
        refs_c = {k: _slice_sample(v, s, e) for k, v in refs.items()}
        rem_c = {k: _slice_sample(v, s, e) for k, v in removed.items()}
        _, info = restore_emg_treatment(
            treatment_id, component_id, Xt[s:e], Vt[s:e], refs_c, rem_c,
            spec=spec)
        # restore_emg_treatment returns restored on full chunk; recompute on
        # common entries only using same formula via chunk result
        xr, _ = restore_emg_treatment(
            treatment_id, component_id, Xt[s:e], Vt[s:e], refs_c, rem_c,
            spec=spec)
        if co.any():
            d = np.abs(np.asarray(xr, dtype=np.float64)[co] - xo[co])
            max_err = max(max_err, float(np.nanmax(d)))
            sum_abs += float(np.nansum(d))
            n_valid += int(co.sum())
    if n_valid:
        mean_err = sum_abs / float(n_valid)
    info = info or {"status": "applied"}
    info.update({
        "max_abs_error": max_err,
        "mean_abs_error": mean_err,
        "n_valid": int(n_valid),
        "n_valid_elements": int(n_valid),
        "common_valid_support_used": True,
        "restoration_check_chunked": True,
    })
    return None, info
