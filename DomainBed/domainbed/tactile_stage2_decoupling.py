"""Stage-2 explicit decoupling pairings and native recovery records.

Implements the fixed first-batch pairings S1,S2,S3,T1,T2,T3,T4,T5,T6,B1,
D1,D2 on the new stage-1 axis operator context.  Each pair records mother X,
stage-1 factor(s) theta, remainder R, factor subterms, actual divisor and
raw std (standardization), units/dimensions, common valid support, coverage,
undefined/missing/degenerate states, and native recovery error/tolerance.

Fixed protocol points
---------------------
* Standardization floor ``EPS_STD = 1e-6`` is absolutely numeric in the
  current mother unit: ``sigma_eps = max(sigma, 1e-6)`` (not 1e-6 * amplitude).
  Raw std and actual divisor are saved; zero raw std is recorded as a
  constant group; recovery always uses the actual divisor.
* All standard deviations are population std ddof=0 on the specified axis.
* T2/T3/T4 statistics use the time axis over each element's valid
  observations (per spatial cell for T2/T3, per foot for T4); T2 does not
  subtract the mean; T3 subtracts the same-support temporal mean.
* T5 subtracts the COP process's own temporal mean only on COP-defined
  frames; undefined COP frames are never interpolated or filled.
* D1/D2 use instance support duration D only when the mother/remainder share
  a uniform common valid time support equal to D; partial/non-uniform
  effective support records ``pairing_unavailable`` and skips the pairing.
* Missing, zero/undefined denominator, constant degeneracy and factor
  absence are recorded separately; invalid entries remain NaN with
  valid=False and never enter recovery/statistics as zero.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_stage1_axis_objects as S1

EPS_STD = OPS.EPS_STD
DEFAULT_RTOL = OPS.DEFAULT_NATIVE_RTOL
DEFAULT_ATOL = OPS.DEFAULT_NATIVE_ATOL
PAIRING_IDS = ("S1", "S2", "S3", "T1", "T2", "T3", "T4", "T5", "T6",
               "B1", "D1", "D2")


def _spec_entry(pid, **kw):
    entry = {
        "pairing_id": pid,
        "name": kw.pop("name"),
        "mother_object_id": kw.pop("mother_object_id"),
        "mother_name": kw.pop("mother_name"),
        "factor_object_ids": kw.pop("factor_object_ids"),
        "factor_names": kw.pop("factor_names"),
        "factor_role": kw.pop("factor_role", "single_factor"),
        "factor_subterms": kw.pop("factor_subterms", {}),
        "axis": kw.pop("axis"),
        "operation_family": kw.pop("operation_family"),
        "formula": kw.pop("formula"),
        "remainder_object_id": kw.pop("remainder_object_id",
                                      f"stage2.{pid}.R"),
        "remainder_name": kw.pop("remainder_name"),
        "remainder_formula": kw.pop("remainder_formula"),
        "recovery_target_object_id": kw.pop(
            "recovery_target_object_id",
            kw.get("mother_object_id")),
        "recovery_target_name": kw.pop(
            "recovery_target_name", kw.get("mother_name")),
        "recovery_formula": kw.pop("recovery_formula"),
        "valid_condition": kw.pop("valid_condition"),
        "support_rule": kw.pop("support_rule"),
        "denominator_rule": kw.pop("denominator_rule"),
        "epsilon_rule": kw.pop("epsilon_rule",
                               "not_applicable (no std normalization)"),
        "units": kw.pop("units"),
        "dimensions": kw.pop("dimensions"),
        "factor_subterm_rule": kw.pop("factor_subterm_rule", None),
        "broadcast_rule": kw.pop("broadcast_rule"),
        "notes": kw.pop("notes", ""),
    }
    entry.update(kw)
    return entry


PAIRING_SPECS = OrderedDict([
    ("S1", _spec_entry(
        "S1", name="空间总量拆分",
        mother_object_id="field.load", mother_name="F_{l i}(t)",
        factor_object_ids=["spatial.load_total"],
        factor_names=["L_l(t)"], axis="space:in_foot",
        operation_family="multiplicative",
        formula="F_{l i}(t)=L_l(t) q_{l i}(t)",
        remainder_name="relative_load_distribution q",
        remainder_formula="q_{l i}(t)=F_{l i}(t)/L_l(t)",
        recovery_formula="F_{l i}=L_l * q_{l i}",
        valid_condition="valid active-cell support at t and L_l(t)>0; "
        "missing cells excluded; valid zero mother without denominator -> "
        "undefined zero-denom",
        support_rule="per-time valid active-cell support; denom broadcast "
                     "from [T,2] to [T,2,H,W]",
        denominator_rule="L_l(t)>0 (zero denominator undefined; negative "
                         "nonpositive undefined; no fabricated positive load)",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1 (load_unit/load_unit)",
               "recovery": "load_unit"},
        dimensions="L/L dimensionless remainder",
        broadcast_rule="factor [T,2] -> [T,2,1,1] broadcast over H,W",
        notes="At valid positive denominator sum_i q_li(t)=1 (diagnostic "
              "recorded)."))
    ,
    ("S2", _spec_entry(
        "S2", name="空间峰值拆分",
        mother_object_id="field.load", mother_name="F_{l i}(t)",
        factor_object_ids=["spatial.peak_load"], factor_names=["P_l(t)"],
        axis="space:in_foot", operation_family="multiplicative",
        formula="F_{l i}(t)=P_l(t) R_{l i}(t)",
        remainder_name="spatial_peak_normalized_field R",
        remainder_formula="R_{l i}=F_{l i}/P_l",
        recovery_formula="F_{l i}=P_l * R_{l i}",
        valid_condition="valid active-cell support at t and P_l(t)>0; "
        "missing cells excluded; max_i R=1 at valid positive denominator",
        support_rule="per-time valid active-cell support; factor [T,2] "
                     "broadcast to [T,2,H,W]",
        denominator_rule="P_l(t)=max_i F>0; zero/negative denominator "
                         "undefined",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless",
        broadcast_rule="factor [T,2] -> [T,2,1,1]"))
    ,
    ("S3", _spec_entry(
        "S3", name="平均图总量拆分",
        mother_object_id="time.field_mean", mother_name="\\bar F_{l i}",
        factor_object_ids=["time.load_total_mean"],
        factor_names=["\\bar L_l"], axis="space:in_foot",
        operation_family="multiplicative",
        formula="\\bar F_{l i}=\\bar L_l R_{l i}",
        remainder_name="mean_relative_load_map R",
        remainder_formula="R_{l i}=\\bar F_{l i}/\\bar L_l",
        recovery_formula="\\bar F_{l i}=\\bar L_l * R_{l i}",
        valid_condition="common complete active-frame time support for both "
        "\\bar F and \\bar L (equivalence path sum_i \\bar F=\\bar L); "
        "\\bar L_l>0 for ratio; incomplete-frame restriction recorded",
        support_rule="time mean computed on common complete active-cell "
                     "frames per foot; if some frames incomplete, support "
                     "restricted to common complete frames and recorded",
        denominator_rule="\\bar L_l>0; zero/negative undefined",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless",
        broadcast_rule="factor [2] -> [2,1,1] broadcast over H,W",
        notes="Different from Mean_t q; never merged with S1 remainder. "
              "sum_i R=1 on valid feet recorded as diagnostic."))
    ,
    ("T1", _spec_entry(
        "T1", name="时间均值拆分",
        mother_object_id="field.load", mother_name="F(t,l,i)",
        factor_object_ids=["time.field_mean"], factor_names=["\\bar F_{l i}"],
        axis="time", operation_family="additive",
        formula="F(t)=\\bar F + R(t)",
        remainder_name="temporal_fluctuation_field R",
        remainder_formula="R(t)=F(t)-\\bar F",
        recovery_formula="F(t)=\\bar F + R(t)",
        valid_condition="valid F observation and valid per-cell temporal "
        "mean (cell has >=1 valid observation); missing excluded, not zero",
        support_rule="temporal mean per cell over its valid observations; "
                     "broadcast over time; valid elements where both valid",
        denominator_rule="none (additive)",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "load_unit", "recovery": "load_unit"},
        dimensions="load_unit",
        broadcast_rule="factor [2,H,W] -> [1,2,H,W] broadcast over T",
        notes="Additive residual may be negative; no nonnegative load "
              "semantics inherited."))
    ,
    ("T2", _spec_entry(
        "T2", name="时间波动尺度拆分",
        mother_object_id="field.load", mother_name="F(t,l,i)",
        factor_object_ids=["time.field_std"],
        factor_names=["sigma_t(F)"], axis="time",
        operation_family="multiplicative_standardization_scale",
        formula="F(t)=\\sigma_{t,\\epsilon}(F) R(t)",
        remainder_name="fluctuation_scale_normalized_field R",
        remainder_formula="R(t)=F(t)/sigma_{t,eps}(F)",
        recovery_formula="F(t)=sigma_{t,eps}(F) * R(t)",
        valid_condition="valid F observation and cell/std defined (>=1 valid "
        "observation); T2 does not subtract mean",
        support_rule="temporal population std ddof=0 per spatial cell over "
                     "that cell's valid time observations; broadcast over T",
        denominator_rule="sigma_{t,eps}=max(sigma_t,1e-6) absolute in "
                         "load_unit; raw std saved; zero std is constant "
                         "group, not undefined; actual divisor used",
        epsilon_rule="EPS_STD=1e-6 absolute: sigma_eps=max(sigma_raw,1e-6)",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1 (load_unit/sigma_eps load_unit)",
               "divisor": "load_unit", "recovery": "load_unit"},
        dimensions="L/L dimensionless remainder; divisor in load_unit",
        broadcast_rule="factor [2,H,W] -> [1,2,H,W] broadcast over T",
        notes="Temporal std of R equals 1 only for cells not touching eps "
              "floor; floor records actual result."))
    ,
    ("T3", _spec_entry(
        "T3", name="时间标准化拆分",
        mother_object_id="field.load", mother_name="F(t,l,i)",
        factor_object_ids=["time.field_mean", "time.field_std"],
        factor_names=["\\bar F_{l i}", "sigma_t(F)"],
        factor_role="multi_stat_factor",
        factor_subterms={"mean": "time.field_mean",
                         "std": "time.field_std",
                         "joint": "pair(mean,std)"},
        axis="time", operation_family="standardization",
        formula="F(t)=\\sigma_{t,\\epsilon}(F) R(t)+\\bar F",
        remainder_name="temporal_standardized_field R",
        remainder_formula="R(t)=(F(t)-\\bar F)/sigma_{t,eps}(F)",
        recovery_formula="F(t)=sigma_{t,eps}(F)*R(t)+\\bar F",
        valid_condition="valid F observation and mean & std defined from "
        "same mother, same time axis, same valid support (>=1 obs)",
        support_rule="temporal mean and population std ddof=0 per cell "
                     "computed from the same per-cell valid observations; "
                     "broadcast over T",
        denominator_rule="sigma_{t,eps}=max(sigma_t,1e-6) absolute; raw "
                         "std saved; zero std constant group; actual "
                         "divisor used",
        epsilon_rule="EPS_STD=1e-6 absolute: sigma_eps=max(sigma_raw,1e-6)",
        units={"mother": "load_unit", "factor_mean": "load_unit",
               "factor_std": "load_unit", "divisor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless; mean/std in load_unit",
        factor_subterm_rule="evaluate mean alone, std alone, and "
                            "(mean,std) jointly as factor subterms",
        broadcast_rule="mean/std [2,H,W] -> [1,2,H,W] broadcast over T",
        notes="Not a z-score conditional on contact; whole-instance valid "
              "time support; mean of R is 0; std of R=1 unless eps floor."))
    ,
    ("T4", _spec_entry(
        "T4", name="总载荷曲线标准化",
        mother_object_id="spatial.load_total",
        mother_name="L_l(t)", factor_object_ids=["time.load_total_mean",
                                                 "time.load_total_std"],
        factor_names=["\\bar L_l", "sigma_t(L_l)"],
        factor_role="multi_stat_factor",
        factor_subterms={"mean": "time.load_total_mean",
                         "std": "time.load_total_std",
                         "joint": "pair(mean,std)"},
        axis="time", operation_family="standardization",
        formula="L_l(t)=sigma_{t,eps}(L_l) R_l(t)+\\bar L_l",
        remainder_name="standardized_total_load_curve R",
        remainder_formula="R_l(t)=(L_l(t)-\\bar L_l)/sigma_{t,eps}(L_l)",
        recovery_formula="L_l(t)=sigma_{t,eps}(L_l)*R_l(t)+\\bar L_l",
        valid_condition="valid load frame per foot and mean & std defined "
        "from same curve and same valid frames",
        support_rule="temporal mean/std population ddof=0 per foot over its "
        "valid load frames; broadcast over time; missing frames excluded",
        denominator_rule="sigma_{t,eps}=max(sigma_t,1e-6) absolute; raw std "
                         "saved; constant curve group recorded; actual "
                         "divisor used",
        epsilon_rule="EPS_STD=1e-6 absolute: sigma_eps=max(sigma_raw,1e-6)",
        units={"mother": "load_unit", "factor_mean": "load_unit",
               "factor_std": "load_unit", "divisor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless; factors in load_unit",
        factor_subterm_rule="evaluate mean alone, std alone, and "
                            "(mean,std) jointly as factor subterms",
        broadcast_rule="factor [2] -> [1,2] broadcast over T",
        notes="Recovery is per-foot curve; not a spatial field."))
    ,
    ("T5", _spec_entry(
        "T5", name="COP平均位置拆分",
        mother_object_id="spatial.cop", mother_name="c_l(t)",
        factor_object_ids=["time.cop_mean"], factor_names=["\\bar c_l"],
        axis="time", operation_family="additive",
        formula="c_l(t)=\\bar c_l + R_l(t)",
        remainder_name="cop_offset_process R",
        remainder_formula="R_l(t)=c_l(t)-\\bar c_l",
        recovery_formula="c_l(t)=\\bar c_l + R_l(t)",
        valid_condition="COP defined frames only (valid active-cell weights "
        "and positive denominator); subtracts COP's own temporal mean; "
        "undefined frames remain undefined, never interpolated",
        support_rule="COP-defined frame support only per foot/coord; mean "
                     "over valid COP frames; broadcast over time; no "
                     "interpolation over off-load gaps",
        denominator_rule="COP definition requires positive load total over "
                         "valid active cells (zero denominator undefined); "
                         "missing cells excluded, not filled",
        units={"mother": "coord_unit", "factor": "coord_unit",
               "remainder": "coord_unit", "recovery": "coord_unit"},
        dimensions="coord_unit; coordinate units consistent",
        broadcast_rule="factor [2,2] -> [1,2,2] broadcast over T",
        notes="No claim of recovering a gap-free whole-instance COP curve "
              "where COP itself is undefined."))
    ,
    ("T6", _spec_entry(
        "T6", name="时间峰值拆分",
        mother_object_id="field.load", mother_name="F_{l i}(t)",
        factor_object_ids=["time.field_max"], factor_names=["F^{max}_{l i}"],
        axis="time", operation_family="multiplicative",
        formula="F_{l i}(t)=F^{max}_{l i} R_{l i}(t)",
        remainder_name="temporal_peak_normalized_field R",
        remainder_formula="R_{l i}(t)=F_{l i}(t)/F^{max}_{l i}",
        recovery_formula="F_{l i}(t)=F^{max}_{l i} R_{l i}(t)",
        valid_condition="valid F observation and cell temporal max defined "
        "(>=1 valid obs) with Fmax>0; zero/negative denominator undefined",
        support_rule="temporal max per cell over valid time observations; "
                     "missing excluded; broadcast over T",
        denominator_rule="F^{max}>0; valid zero max gives zero denominator "
                         "undefined; not fabricated positive",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless",
        broadcast_rule="factor [2,H,W] -> [1,2,H,W] broadcast over T"))
    ,
    ("B1", _spec_entry(
        "B1", name="双脚总量拆分",
        mother_object_id="bilateral.load_pair",
        mother_name="(L_L(t),L_R(t))",
        factor_object_ids=["bilateral.load_sum"], factor_names=["L_+(t)"],
        axis="space:bilateral", operation_family="multiplicative",
        formula="(L_L,L_R)=L_+ * (L_L/L_+, L_R/L_+)",
        remainder_name="bilateral_load_shares R",
        remainder_formula="R=(L_L/L_+, L_R/L_+)",
        recovery_formula="L_L=L_+ R_L, L_R=L_+ R_R",
        valid_condition="both feet valid at frame and L_+>0; pair support "
        "requires both valid; zero total -> undefined; shares sum to 1",
        support_rule="common bilateral frame support where both foot total "
        "loads valid; factor [T] broadcast to [T,2]; missing foot not zero",
        denominator_rule="L_+=L_L+L_R>0; zero/negative undefined",
        units={"mother": "load_unit", "factor": "load_unit",
               "remainder": "1", "recovery": "load_unit"},
        dimensions="L/L dimensionless shares",
        broadcast_rule="factor [T] -> [T,1] broadcast over 2 feet",
        notes="R_L=(1+alpha)/2, R_R=(1-alpha)/2 on L_+>0; registered as "
              "equivalent expression not independent discovery; (L_+,L_-) "
              "reference kept on common support."))
    ,
    ("D1", _spec_entry(
        "D1", name="载荷累计与平均（支撑时长对照）",
        mother_object_id="time.field_integral", mother_name="J",
        factor_object_ids=["instance.duration_support"], factor_names=["D"],
        axis="support", operation_family="support_scale_contrast",
        formula="J = D R, R=J/D=\\bar F",
        remainder_name="support_scaled_mean_load_map R",
        remainder_formula="R=J/D (=\\bar F on uniform common support)",
        recovery_formula="J=D*R",
        valid_condition="D>0 and active cells share a uniform valid time "
        "support count; if full support use D=N*dt, if partial missing "
        "uniform across active cells use actual effective support D_eff="
        "n_valid*dt; if supports differ -> pairing_unavailable skipped",
        support_rule="per-active-cell effective support counts must be equal "
                     "and >0; D_scale = D_eff (equals D on full support); "
                     "non-uniform support -> do not force pairing",
        denominator_rule="D>0; non-uniform/common support mismatch -> "
                         "pairing unavailable",
        units={"mother": "load_unit*s", "factor": "s",
               "remainder": "load_unit", "recovery": "load_unit*s"},
        dimensions="(load_unit*s)/s = load_unit",
        broadcast_rule="scalar D broadcast to [2,H,W]",
        notes="D from instance time support, not derivable from J alone; "
              "not mixed with same-source single-axis core pairings. "
              "Factor requires accompanying time support."))
    ,
    ("D2", _spec_entry(
        "D2", name="接触累计与占用（支撑时长对照）",
        mother_object_id="time.contact_cumulative_duration", mother_name="C",
        factor_object_ids=["instance.duration_support"], factor_names=["D"],
        axis="support", operation_family="support_scale_contrast",
        formula="C = D R, R=C/D=rho",
        remainder_name="support_scaled_contact_occupancy_map R",
        remainder_formula="R=C/D (=rho on uniform common support)",
        recovery_formula="C=D*R",
        valid_condition="D>0, contact mask defined, and active cells share "
        "a uniform valid time support count; full support uses D=N*dt, "
        "uniform partial support uses actual effective D_eff=n_valid*dt; "
        "non-uniform -> pairing_unavailable skipped",
        support_rule="per-active-cell effective support counts must be equal "
                     "and >0; D_scale=D_eff (equals D on full support); "
                     "non-uniform support -> do not force pairing",
        denominator_rule="D>0; non-uniform/common support mismatch -> "
                         "pairing_unavailable",
        units={"mother": "s", "factor": "s", "remainder": "1",
               "recovery": "s"},
        dimensions="s/s dimensionless occupancy",
        broadcast_rule="scalar D broadcast to [2,H,W]",
        notes="D from instance time support; binary branch not mechanically "
              "normalized into redundant pairings beyond D2."))
    ,
])


@dataclass
class PairingResult:
    pairing_id: str
    name: str
    status: str
    executed: bool
    reason: Optional[str]
    mother: Optional[OPS.ObjectResult]
    factors: list
    factor_subterms: dict
    remainder: OPS.ObjectResult
    remainder_name: str
    remainder_unit: Optional[str]
    remainder_dimensions: Optional[str]
    actual_divisor: Optional[np.ndarray]
    raw_std: Optional[np.ndarray]
    standardization: dict
    recovery: dict
    support: dict
    states: dict
    units: dict
    broadcast: dict
    template_factor_object: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def get_factor(self, object_id):
        for f in self.factors:
            if getattr(f, "object_id", None) == object_id or \
                    (isinstance(f, dict) and f.get("object_id") == object_id):
                return f
        return None

    def summary(self) -> dict:
        def _sum_factor(f):
            if isinstance(f, OPS.ObjectResult):
                return f.summary()
            if isinstance(f, dict):
                return {k: (v if not isinstance(v, np.ndarray) else
                            {"shape": list(v.shape), "dtype": str(v.dtype)})
                        for k, v in f.items()}
            return str(f)
        stand = dict(self.standardization or {})
        for k in ("raw_std", "actual_divisor", "floor_applied_mask"):
            if isinstance(stand.get(k), np.ndarray):
                arr = stand[k]
                stand[k] = {"shape": list(arr.shape),
                            "dtype": str(arr.dtype),
                            "finite_count": int(np.isfinite(arr).sum())
                            if arr.dtype.kind in "fc" else int(arr.sum())}
        return {
            "pairing_id": self.pairing_id,
            "name": self.name,
            "status": self.status,
            "executed": bool(self.executed),
            "reason": self.reason,
            "mother": self.mother.summary() if self.mother is not None
            else None,
            "factors": [_sum_factor(f) for f in self.factors],
            "factor_subterms": {
                k: (v.summary() if isinstance(v, OPS.ObjectResult)
                    else str(v))
                for k, v in (self.factor_subterms or {}).items()},
            "remainder": self.remainder.summary(),
            "remainder_name": self.remainder_name,
            "remainder_unit": self.remainder_unit,
            "remainder_dimensions": self.remainder_dimensions,
            "epsilon": self.standardization.get("epsilon")
            if self.standardization else None,
            "standardization": stand,
            "recovery": self.recovery,
            "support": self.support,
            "states": self.states,
            "units": self.units,
            "broadcast": self.broadcast,
            "template_factor_object": self.template_factor_object,
            "meta": self.meta,
        }


def _broadcast_factor(values, valid, target_shape, pattern,
                      target_name="field"):
    """Broadcast a factor along the compressed axis with explicit metadata."""
    arr = np.asarray(values, dtype=np.float64)
    val = np.asarray(valid, dtype=bool)
    if arr.shape != val.shape:
        raise ValueError("factor value/valid shape mismatch")
    if pattern == "field_static":       # [2,H,W] -> [T,2,H,W]
        if arr.shape != (target_shape[1], target_shape[2], target_shape[3]):
            raise ValueError(f"{target_name}: static shape {arr.shape}")
        bv = arr[None]
        bm = val[None]
    elif pattern == "field_foottime":   # [T,2] -> [T,2,H,W]
        if arr.shape != (target_shape[0], 2):
            raise ValueError(f"{target_name}: foottime shape {arr.shape}")
        bv = arr[:, :, None, None]
        bm = val[:, :, None, None]
    elif pattern == "curve_foot":       # [2] -> [T,2]
        if arr.shape != (2,):
            raise ValueError(f"{target_name}: foot shape {arr.shape}")
        bv = arr[None, :]
        bm = val[None, :]
    elif pattern == "static_foot":      # [2] -> [2,H,W]
        if arr.shape != (2,):
            raise ValueError(f"{target_name}: static foot shape {arr.shape}")
        bv = arr[:, None, None]
        bm = val[:, None, None]
    elif pattern == "cop_mean":         # [2,2] -> [T,2,2]
        if arr.shape != (2, 2):
            raise ValueError(f"{target_name}: cop mean shape {arr.shape}")
        bv = arr[None, :, :]
        bm = val[None, :, :]
    elif pattern == "pair_time":        # [T] -> [T,2]
        if arr.shape != (target_shape[0],):
            raise ValueError(f"{target_name}: pair time shape {arr.shape}")
        bv = arr[:, None]
        bm = val[:, None]
    elif pattern == "scalar":
        bv = arr
        bm = val
    else:
        raise ValueError(f"unknown broadcast pattern {pattern!r}")
    out_v = np.broadcast_to(bv, target_shape).astype(np.float64).copy()
    out_m = np.broadcast_to(bm, target_shape).astype(bool).copy()
    out_v = np.where(out_m, out_v, np.nan)
    meta = {
        "pattern": pattern,
        "factor_shape": list(arr.shape),
        "target_shape": list(target_shape),
        "broadcast_only_aligns_does_not_add_information": True,
    }
    return out_v, out_m, meta


def _compare_recovery(recovered, target, valid, *, rtol=DEFAULT_RTOL,
                      atol=DEFAULT_ATOL, executed=True,
                      unavailable_reason=None,
                      recovery_formula=None, target_name=None):
    base = {
        "formula": recovery_formula,
        "target": target_name,
        "tolerance": {"rtol": float(rtol), "atol": float(atol)},
        "rtol": float(rtol),
        "atol": float(atol),
    }
    if not executed:
        base.update({
            "checked": False, "passed": None, "n_checked": 0,
            "max_abs_error": None, "max_rel_error": None,
            "mean_abs_error": None,
            "status": "not_executed_pairing_unavailable",
            "valid_support_coverage": None,
            "reason": unavailable_reason,
        })
        return base
    if recovered is None or target is None or valid is None:
        base.update({
            "checked": False, "passed": None, "n_checked": 0,
            "max_abs_error": None, "max_rel_error": None,
            "mean_abs_error": None, "status": "not_checked_missing",
            "valid_support_coverage": None, "reason": "missing_values",
        })
        return base
    rec = np.asarray(recovered, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    m = np.asarray(valid, dtype=bool)
    if rec.shape != tgt.shape or m.shape != tgt.shape:
        base.update({
            "checked": False, "passed": False, "n_checked": 0,
            "max_abs_error": None, "max_rel_error": None,
            "mean_abs_error": None, "status": "failed_shape_mismatch",
            "valid_support_coverage": None,
            "reason": f"shape recovered {rec.shape}, target {tgt.shape}, "
                      f"valid {m.shape}",
        })
        return base
    good = m & np.isfinite(rec) & np.isfinite(tgt)
    n = int(good.sum())
    if n == 0:
        base.update({
            "checked": False, "passed": None, "n_checked": 0,
            "max_abs_error": None, "max_rel_error": None,
            "mean_abs_error": None, "status": "not_checked_no_valid_elements",
            "valid_support_coverage": 0.0,
            "reason": "no_common_valid_elements",
        })
        return base
    diff = np.abs(rec[good] - tgt[good])
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    denom = np.maximum(np.abs(tgt[good]), atol)
    max_rel = float((diff / denom).max())
    passed = bool(np.allclose(rec[good], tgt[good], rtol=rtol, atol=atol,
                              equal_nan=False))
    base.update({
        "checked": True,
        "passed": passed,
        "n_checked": n,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "mean_abs_error": mean_abs,
        "status": "passed" if passed else "failed",
        "valid_support_coverage": float(n / max(int(m.size), 1)),
        "reason": None if passed else "recovery_error_exceeds_tolerance",
    })
    return base


def _standardization_record(raw_std, valid_std, *, eps=EPS_STD,
                            axis_name="time"):
    raw = np.asarray(raw_std, dtype=np.float64)
    valid = np.asarray(valid_std, dtype=bool)
    raw = np.where(valid, raw, np.nan)
    divisor = np.where(valid, np.maximum(raw, eps), np.nan)
    floor_mask = valid & (raw < eps)
    zero_mask = valid & (raw == 0)
    rec = {
        "epsilon": float(eps),
        "epsilon_rule": "sigma_eps=max(sigma_raw,1e-6) absolute numeric "
                        "lower bound in current mother unit; NOT 1e-6*amplitude",
        "ddof": 0,
        "statistics_axis": axis_name,
        "raw_std": raw.copy(),
        "actual_divisor": divisor.copy(),
        "floor_applied_mask": floor_mask.copy(),
        "n_valid_std_values": int(valid.sum()),
        "n_constant_zero_std_values": int(zero_mask.sum()),
        "n_floor_applied_values": int(floor_mask.sum()),
        "has_constant_group": bool(zero_mask.any()),
        "epsilon_floor_applied": bool(floor_mask.any()),
        "recovery_uses_actual_divisor": True,
    }
    return divisor, floor_mask, rec


def _states_record(mother_valid, remainder_valid, *,
                   denom_zero=None, denom_nonpos=None,
                   missing_factor=None, constant_cells=0,
                   floor_applied_cells=0, extra=None):
    mv = np.asarray(mother_valid, dtype=bool)
    rv = np.asarray(remainder_valid, dtype=bool)
    dz = np.zeros_like(mv) if denom_zero is None else np.asarray(
        denom_zero, dtype=bool)
    dn = np.zeros_like(mv) if denom_nonpos is None else np.asarray(
        denom_nonpos, dtype=bool)
    mf = np.zeros_like(mv) if missing_factor is None else np.asarray(
        missing_factor, dtype=bool)
    # denominator categories are reported within mother-valid domain and are
    # mutually exclusive with valid remainder (unless some other issue)
    n_mv = int(mv.sum())
    n_rv = int(rv.sum())
    n_zero = int((mv & dz & ~rv).sum())
    n_nonpos = int((mv & dn & ~rv).sum())
    n_miss = int((mv & mf & ~rv).sum())
    counts = {
        "defined": n_rv,
        "undefined_zero_denominator": n_zero,
        "undefined_nonpositive_denominator": n_nonpos,
        "missing_factor_support": n_miss,
    }
    other = n_mv - n_rv - n_zero - n_nonpos - n_miss
    if other < 0:
        other = 0
    if other:
        counts["other_invalid"] = int(other)
    out = {
        "n_mother_valid_elements": n_mv,
        "n_valid_remainder_elements": n_rv,
        "n_invalid_remainder_elements": int((mv & ~rv).sum()),
        "n_zero_denominator_elements": n_zero,
        "n_nonpositive_denominator_elements": n_nonpos,
        "n_missing_factor_elements": n_miss,
        "n_constant_group_cells": int(constant_cells),
        "n_epsilon_floor_applied_cells": int(floor_applied_cells),
        "has_constant_group": bool(constant_cells > 0),
        "epsilon_floor_applied": bool(floor_applied_cells > 0),
        "has_undefined_or_missing": bool(n_rv < n_mv),
        "partial_undefined": bool(0 < n_rv < n_mv),
        "fully_defined_on_mother_support": bool(n_mv > 0 and n_rv == n_mv),
        "element_status_counts": counts,
        "invalid_entries_stored_nan_not_zero": True,
    }
    if extra:
        out.update(extra)
    return out


def _pairing_status(executed, reason, mother_valid_count, remainder_valid_count,
                    states):
    if not executed:
        return ("pairing_unavailable" if reason else "pairing_unavailable"), \
            reason
    if remainder_valid_count > 0:
        return "defined", None
    if mother_valid_count == 0:
        return "missing", "mother_has_no_valid_elements"
    if states.get("n_zero_denominator_elements", 0) > 0 or \
            states.get("n_nonpositive_denominator_elements", 0) > 0:
        return "undefined", "all_valid_mother_elements_zero_or_nonpositive_denominator"
    if states.get("n_missing_factor_elements", 0) > 0:
        return "undefined", "factor_support_missing_for_all_mother_elements"
    return "undefined", "no_valid_remainder_elements"


def _support_base(ctx):
    counts = ctx.V.sum(axis=0)  # [2,H,W]
    active = ctx.active_mask
    full_cells = (counts == ctx.T) & active
    n_active = int(active.sum())
    return {
        "N_native": ctx.T,
        "dt": ctx.dt,
        "D_instance": ctx.D,
        "time_axis": "native_complete_instance",
        "spatial_shape": [ctx.H, ctx.W],
        "active_cell_count": n_active,
        "all_active_cells_full_time_support": bool(
            active.any() and full_cells[active].all()),
        "n_active_cells_full_time_support": int(full_cells.sum()),
        "effective_support_counts_min": int(counts[active].min())
        if n_active else None,
        "effective_support_counts_max": int(counts[active].max())
        if n_active else None,
        "missing_not_zero_filled": True,
        "invalid_entries_nan": True,
    }


def _field_mother(ctx):
    Fval = np.where(ctx.V, ctx.F, np.nan)
    return OPS.ObjectResult(
        "field.load", Fval, ctx.V.copy(),
        status=OPS.STATUS_DEFINED if ctx.V.any() else OPS.STATUS_MISSING,
        reason=None if ctx.V.any() else "no_valid_field_observations",
        unit=ctx.load_unit,
        meta=ctx._meta_common({"definition": "F complete load field"}))


def _run_pairing(ctx, pid, tol=None):
    spec = PAIRING_SPECS[pid]
    rtol = float((tol or {}).get("rtol", DEFAULT_RTOL))
    atol = float((tol or {}).get("atol", DEFAULT_ATOL))
    base_support = _support_base(ctx)
    standardization = {}
    raw_std_arr = None
    divisor_arr = None
    factor_subterms = {}
    broadcast = {}
    executed = True
    unavailable_reason = None

    def _finish(mother, factors, remainder, *, executed=True, reason=None,
                states=None, support_extra=None, factor_subterms=None,
                recovery=None, actual_divisor=None, raw_std=None,
                standardization=None, broadcast_meta=None):
        sup = dict(base_support)
        if support_extra:
            sup.update(support_extra)
        states = states or {}
        mv = int(states.get("n_mother_valid_elements", 0))
        rv = int(states.get("n_valid_remainder_elements", 0))
        sup.update({
            "n_mother_valid_elements": mv,
            "n_remainder_valid_elements": rv,
            "n_common_evaluable_elements": rv,
            "n_undefined_or_missing_elements": int(max(mv - rv, 0)),
            "coverage_fraction_of_mother_valid": (
                float(rv) / float(mv) if mv > 0 else None),
            "n_zero_denominator_elements": int(
                states.get("n_zero_denominator_elements", 0)),
            "n_nonpositive_denominator_elements": int(
                states.get("n_nonpositive_denominator_elements", 0)),
            "n_missing_factor_elements": int(
                states.get("n_missing_factor_elements", 0)),
            "common_evaluable_support": bool(rv > 0),
            "missing_not_zero_filled": True,
        })
        status, stat_reason = _pairing_status(
            executed, reason, mv, rv, states)
        remainder.status = status
        remainder.reason = stat_reason if reason is None else reason
        remainder.meta.update({
            "pairing_id": pid,
            "pairing_name": spec["name"],
            "formula": spec["formula"],
            "recovery_formula": spec["recovery_formula"],
            "axis": spec["axis"],
            "operation_family": spec["operation_family"],
            "states": states,
        })
        return PairingResult(
            pairing_id=pid,
            name=spec["name"],
            status=status,
            executed=bool(executed),
            reason=stat_reason if reason is None else reason,
            mother=mother,
            factors=factors,
            factor_subterms=factor_subterms or {},
            remainder=remainder,
            remainder_name=spec["remainder_name"],
            remainder_unit=remainder.unit,
            remainder_dimensions=spec["dimensions"],
            actual_divisor=actual_divisor,
            raw_std=raw_std,
            standardization=standardization or {},
            recovery=recovery or {},
            support=sup,
            states=states,
            units=dict(spec["units"]),
            broadcast=broadcast_meta or {},
            meta={
                "spec": {k: v for k, v in spec.items()
                         if k not in ("units",)},
                "epsilon": EPS_STD if standardization else None,
            })

    # ------------------------------------------------------------------
    # S1 / S2 / S3 / T1 / T2 / T3 / T6 field-shape pairings
    # ------------------------------------------------------------------
    if pid in ("S1", "S2", "S3"):
        if pid == "S1":
            mother = _field_mother(ctx)
            f_res = ctx.load_total()
            factor_input = f_res
            f_obj_id = "spatial.load_total"
            f_name = "L_l(t)"
        elif pid == "S2":
            mother = _field_mother(ctx)
            factor_input = ctx.peak_load()
            f_obj_id = "spatial.peak_load"
            f_name = "P_l(t)"
        else:
            # S3 restricted to common complete active frames (equivalence
            # support); construct mother \bar F and factor \bar L on the same
            # support.
            f_obj_id = "time.load_total_mean"
            f_name = "\\bar L_l"
            cw = ctx.frame_complete_valid  # [T,2]
            n_frames = cw.sum(axis=0)  # [2]
            barF = np.full((2, ctx.H, ctx.W), np.nan)
            barF_valid = np.zeros((2, ctx.H, ctx.W), dtype=bool)
            barL = np.full(2, np.nan)
            barL_valid = np.zeros(2, dtype=bool)
            for f in range(2):
                if not ctx.active_mask[f].any() or n_frames[f] == 0:
                    continue
                frames = cw[:, f]
                Ff = np.where(ctx.V[:, f] & frames[:, None, None],
                              ctx.F[:, f], 0.0)
                sm = Ff[frames].sum(axis=0)
                barF[f] = np.where(ctx.active_mask[f],
                                   sm / float(n_frames[f]), np.nan)
                barF_valid[f] = ctx.active_mask[f]
                Lv = ctx.load_total().value[frames, f]
                barL[f] = float(np.mean(Lv))
                barL_valid[f] = True
            support_restricted = bool(not ctx.frame_complete_valid.all())
            mother = OPS.ObjectResult(
                "time.field_mean", barF, barF_valid,
                status=OPS.STATUS_DEFINED if barF_valid.any()
                else OPS.STATUS_MISSING,
                reason=None if barF_valid.any() else "no_complete_frames",
                unit=ctx.load_unit,
                meta=ctx._meta_common({
                    "definition": "S3 mean load map on common complete "
                                  "active-cell frame support (equivalent to "
                                  "stage1 per-cell mean when support uniform)",
                    "common_complete_frames_per_foot": n_frames.tolist(),
                    "support_restricted_to_common_complete_frames":
                        support_restricted,
                }))
            factor_input = OPS.ObjectResult(
                f_obj_id, barL, barL_valid,
                status=OPS.STATUS_DEFINED if barL_valid.any()
                else OPS.STATUS_MISSING,
                reason=None if barL_valid.any() else "no_complete_frames",
                unit=ctx.load_unit,
                meta=ctx._meta_common({
                    "definition": "\\bar L_l = sum_i \\bar F_li on common "
                                  "complete frame support",
                    "common_complete_frames_per_foot": n_frames.tolist(),
                    "support_restricted": support_restricted,
                    "equivalence_condition": "same time support across "
                                             "active cells",
                }))
            f_name = "\\bar L_l"
            # store for later use
            _s3_barF = barF
            _s3_barF_valid = barF_valid
            _s3_barL = barL
            _s3_barL_valid = barL_valid
            _s3_support_extra = {
                "S3_common_complete_frames_per_foot": n_frames.tolist(),
                "S3_support_restricted_to_common_complete_frames":
                    support_restricted,
                "S3_equivalence_condition_common_time_support": True,
                "stage1_unrestricted_field_mean_object":
                    "time.field_mean (identical when all active frames "
                    "complete and per-cell supports match)",
            }
        target_shape = ((ctx.T, 2, ctx.H, ctx.W) if pid in ("S1", "S2")
                        else (2, ctx.H, ctx.W))
        pattern = ("field_foottime" if pid in ("S1", "S2")
                   else "static_foot")
        fb_val, fb_valid, bmeta = _broadcast_factor(
            factor_input.value, factor_input.valid, target_shape, pattern,
            f_name)
        broadcast = {"factor": bmeta}
        # mother valid mask and factor broadcast
        if pid in ("S1", "S2"):
            mother_valid = mother.valid.copy()
            mother_val = mother.value
        else:
            mother_valid = _s3_barF_valid.copy()
            mother_val = _s3_barF
        domain = mother_valid
        missing_factor = domain & ~fb_valid
        if pid == "S3":
            # factor broadcast target is [2,H,W] with per-foot bar L value
            denom_b = fb_val  # [2,H,W] (constant within foot H,W)
            denom_zero = mother_valid & fb_valid & \
                (np.nan_to_num(denom_b, nan=0.0) == 0)
            denom_nonpos = mother_valid & fb_valid & \
                (np.nan_to_num(denom_b, nan=0.0) < 0)
            good_denom = mother_valid & fb_valid & \
                (np.nan_to_num(denom_b, nan=0.0) > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                R_val = np.where(good_denom,
                                 np.divide(mother_val,
                                           np.where(good_denom, denom_b, 1.0)),
                                 np.nan)
            R_valid = good_denom
            # factors list
            fac = OPS.ObjectResult(
                f_obj_id, factor_input.value, factor_input.valid,
                status=factor_input.status, reason=factor_input.reason,
                unit=factor_input.unit, meta=dict(factor_input.meta))
            factors = [fac]
            # recovery barF = barL * R
            recov_val = np.where(
                R_valid, denom_b * R_val, np.nan)
            valid_comp = R_valid & mother_valid
            recovery = _compare_recovery(
                recov_val, mother_val, valid_comp, rtol=rtol, atol=atol,
                recovery_formula=spec["recovery_formula"],
                target_name=spec["recovery_target_name"])
            # sum_i R = 1 diagnostic on valid feet
            sum_dev = None
            if R_valid.any():
                sums = []
                for f in range(2):
                    act = ctx.active_mask[f]
                    if act.any() and np.all(R_valid[f][act]):
                        sums.append(float(np.sum(R_val[f][act]) - 1.0))
                if sums:
                    sum_dev = float(np.max(np.abs(sums)))
            states = _states_record(
                mother_valid, R_valid, denom_zero=denom_zero,
                denom_nonpos=denom_nonpos, missing_factor=missing_factor)
            ysum = {k: v for k, v in zip(
                ["sum_remainder_minus_1_per_foot_max_abs"], [sum_dev])}
            support_extra = dict(_s3_support_extra)
            support_extra.update({
                "S3_remainder_sum_equals_1_max_abs_deviation": sum_dev,
                "S3_remainder_not_merged_with_mean_of_q": True,
            })
            rem = OPS.ObjectResult(
                f"stage2.{pid}.R", R_val, R_valid, unit="1",
                meta=ctx._meta_common({
                    "definition": spec["remainder_formula"],
                    "remainder_name": spec["remainder_name"],
                    "support_restricted_s3": support_restricted,
                    "sum_remainder_minus_1_max_abs_deviation": sum_dev,
                }))
            return _finish(
                mother, factors, rem, executed=True, states=states,
                support_extra=support_extra, recovery=recovery,
                broadcast_meta=broadcast)
        # S1/S2 field shape
        denom_b = fb_val  # [T,2,H,W] broadcasted
        denom_zero = domain & fb_valid & \
            (np.nan_to_num(denom_b, nan=0.0) == 0)
        denom_nonpos = domain & fb_valid & \
            (np.nan_to_num(denom_b, nan=0.0) < 0)
        good_denom = domain & fb_valid & \
            (np.nan_to_num(denom_b, nan=0.0) > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            R_val = np.where(
                good_denom,
                np.divide(mother_val,
                          np.where(good_denom, denom_b, 1.0)),
                np.nan)
        R_valid = good_denom
        fac = OPS.ObjectResult(
            f_obj_id, factor_input.value, factor_input.valid,
            status=factor_input.status, reason=factor_input.reason,
            unit=factor_input.unit, meta=dict(factor_input.meta))
        factors = [fac]
        recov_val = np.where(R_valid, denom_b * R_val, np.nan)
        recovery = _compare_recovery(
            recov_val, mother_val, R_valid & mother_valid,
            rtol=rtol, atol=atol,
            recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        # diagnostic max_i R or sum_i R = 1 for S2/S1 on fully defined frames
        diag_max_dev = None
        if R_valid.any():
            devs = []
            for f in range(2):
                act = ctx.active_mask[f]
                if not act.any():
                    continue
                ok_frames = R_valid[:, f][:, act].all(axis=1)
                if not ok_frames.any():
                    continue
                if pid == "S1":
                    sums = R_val[ok_frames, f][:, act].sum(axis=1)
                    devs.append(float(np.max(np.abs(sums - 1.0))))
                else:
                    mx = R_val[ok_frames, f][:, act].max(axis=1)
                    devs.append(float(np.max(np.abs(mx - 1.0))))
            if devs:
                diag_max_dev = max(devs)
        states = _states_record(
            mother_valid, R_valid, denom_zero=denom_zero,
            denom_nonpos=denom_nonpos, missing_factor=missing_factor)
        rem = OPS.ObjectResult(
            f"stage2.{pid}.R", R_val, R_valid, unit="1",
            meta=ctx._meta_common({
                "definition": spec["remainder_formula"],
                "remainder_name": spec["remainder_name"],
                "normalization_diagnostic_max_abs_dev":
                    diag_max_dev,
                "normalization_diagnostic": (
                    "max dev of sum_i q from 1" if pid == "S1"
                    else "max dev of max_i R from 1"),
            }))
        sup_extra = {
            "normalization_diagnostic_max_abs_dev": diag_max_dev,
        }
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra=sup_extra, recovery=recovery,
            broadcast_meta=broadcast)

    if pid in ("T1", "T2", "T3", "T6"):
        mother = _field_mother(ctx)
        mother_valid = mother.valid.copy()
        mother_val = mother.value
        target_shape = (ctx.T, 2, ctx.H, ctx.W)
        if pid == "T1":
            f_res = ctx.field_mean()
            fb_val, fb_valid, bmeta = _broadcast_factor(
                f_res.value, f_res.valid, target_shape, "field_static",
                "\\bar F")
            broadcast = {"factor": bmeta}
            missing_factor = mother_valid & ~fb_valid
            R_valid = mother_valid & fb_valid
            R_val = np.where(R_valid, mother_val - fb_val, np.nan)
            factors = [f_res]
            recov = np.where(R_valid, fb_val + R_val, np.nan)
            recovery = _compare_recovery(
                recov, mother_val, R_valid & mother_valid, rtol=rtol,
                atol=atol, recovery_formula=spec["recovery_formula"],
                target_name=spec["recovery_target_name"])
            states = _states_record(
                mother_valid, R_valid, missing_factor=missing_factor)
            rem = OPS.ObjectResult(
                f"stage2.{pid}.R", R_val, R_valid, unit=ctx.load_unit,
                meta=ctx._meta_common({
                    "definition": spec["remainder_formula"],
                    "additive_residual_may_be_negative": True,
                    "missing_not_zero_filled": True}))
            return _finish(
                mother, factors, rem, executed=True, states=states,
                support_extra={
                    "per_cell_effective_time_support_counts_summary":
                        "recorded in factor meta",
                }, recovery=recovery, broadcast_meta=broadcast)
        if pid in ("T2", "T3"):
            mean_res = ctx.field_mean() if pid == "T3" else None
            std_res = ctx.field_std()
            raw_std_arr = np.asarray(std_res.value, dtype=np.float64)
            divisor_arr, floor_mask, srec = _standardization_record(
                raw_std_arr, std_res.valid, eps=EPS_STD, axis_name="time")
            if pid == "T3":
                standardization = srec
            else:
                standardization = srec
            if pid == "T3":
                mu_val, mu_valid, bmeta_mu = _broadcast_factor(
                    mean_res.value, mean_res.valid, target_shape,
                    "field_static", "\\bar F")
                sigma_val, sigma_valid, bmeta_sig = _broadcast_factor(
                    std_res.value, std_res.valid, target_shape,
                    "field_static", "sigma_t(F)")
                div_val, div_valid, bmeta_div = _broadcast_factor(
                    divisor_arr, std_res.valid, target_shape,
                    "field_static", "sigma_eps")
                broadcast = {"mean": bmeta_mu, "std": bmeta_sig,
                             "divisor": bmeta_div}
                missing_factor = mother_valid & ~(mu_valid & sigma_valid)
                R_valid = mother_valid & mu_valid & sigma_valid & div_valid
                with np.errstate(invalid="ignore", divide="ignore"):
                    R_val = np.where(
                        R_valid,
                        (mother_val - mu_val) / np.where(R_valid, div_val, 1.0),
                        np.nan)
                factors = [mean_res, std_res]
                factor_subterms = {
                    "mean": mean_res, "std": std_res,
                    "joint": spec["factor_subterms"].get("joint")}
                recov = np.where(
                    R_valid, div_val * R_val + mu_val, np.nan)
                recovery = _compare_recovery(
                    recov, mother_val, R_valid & mother_valid,
                    rtol=rtol, atol=atol,
                    recovery_formula=spec["recovery_formula"],
                    target_name=spec["recovery_target_name"])
                # temporal mean of R on unfloored/defined cells
                mean_dev = None
                if R_valid.any():
                    rmean, rmv, _ = OPS.time_mean(
                        R_val, R_valid, dt=ctx.dt)
                    ok = rmv & std_res.valid & (~floor_mask)
                    if ok.any():
                        mean_dev = float(np.nanmax(np.abs(rmean[ok])))
                states = _states_record(
                    mother_valid, R_valid, missing_factor=missing_factor,
                    constant_cells=int(srec["n_constant_zero_std_values"]),
                    floor_applied_cells=int(srec["n_floor_applied_values"]))
                rem = OPS.ObjectResult(
                    f"stage2.{pid}.R", R_val, R_valid, unit="1",
                    meta=ctx._meta_common({
                        "definition": spec["remainder_formula"],
                        "remainder_name": spec["remainder_name"],
                        "standardization": {
                            "epsilon": EPS_STD,
                            "n_floor_applied": srec[
                                "n_floor_applied_values"],
                            "n_constant": srec[
                                "n_constant_zero_std_values"]},
                        "temporal_mean_of_remainder_unfloored_max_abs":
                            mean_dev,
                    }))
                sup_extra = {
                    "standardization_axis": "time",
                    "statistics_support": "same per-cell valid time "
                                          "observations for mean and std",
                    "temporal_mean_of_R_unfloored_max_abs_deviation": mean_dev,
                    "mean_of_R_zero_claim": "holds algebraically on defined "
                                            "valid support; diagnostic on "
                                            "unfloored cells",
                }
                return _finish(
                    mother, factors, rem, executed=True, states=states,
                    support_extra=sup_extra, recovery=recovery,
                    actual_divisor=divisor_arr, raw_std=raw_std_arr,
                    standardization=standardization,
                    factor_subterms=factor_subterms,
                    broadcast_meta=broadcast)
            else:
                # T2 no mean subtraction
                sigma_val, sigma_valid, bmeta_sig = _broadcast_factor(
                    std_res.value, std_res.valid, target_shape,
                    "field_static", "sigma_t(F)")
                div_val, div_valid, bmeta_div = _broadcast_factor(
                    divisor_arr, std_res.valid, target_shape,
                    "field_static", "sigma_eps")
                broadcast = {"std": bmeta_sig, "divisor": bmeta_div}
                missing_factor = mother_valid & ~sigma_valid
                R_valid = mother_valid & sigma_valid & div_valid
                with np.errstate(invalid="ignore", divide="ignore"):
                    R_val = np.where(
                        R_valid,
                        mother_val / np.where(R_valid, div_val, 1.0),
                        np.nan)
                factors = [std_res]
                recov = np.where(R_valid, div_val * R_val, np.nan)
                recovery = _compare_recovery(
                    recov, mother_val, R_valid & mother_valid,
                    rtol=rtol, atol=atol,
                    recovery_formula=spec["recovery_formula"],
                    target_name=spec["recovery_target_name"])
                std_dev = None
                if R_valid.any():
                    rstd, rsv, _ = OPS.time_std(R_val, R_valid, dt=ctx.dt)
                    ok = rsv & std_res.valid & (~floor_mask)
                    if ok.any():
                        std_dev = float(np.nanmax(np.abs(rstd[ok] - 1.0)))
                states = _states_record(
                    mother_valid, R_valid, missing_factor=missing_factor,
                    constant_cells=int(srec["n_constant_zero_std_values"]),
                    floor_applied_cells=int(srec["n_floor_applied_values"]))
                rem = OPS.ObjectResult(
                    f"stage2.{pid}.R", R_val, R_valid, unit="1",
                    meta=ctx._meta_common({
                        "definition": spec["remainder_formula"],
                        "remainder_name": spec["remainder_name"],
                        "not_zscore_no_mean_subtraction": True,
                        "standardization": {
                            "epsilon": EPS_STD,
                            "n_floor_applied": srec[
                                "n_floor_applied_values"],
                            "n_constant": srec[
                                "n_constant_zero_std_values"]},
                        "temporal_std_of_remainder_unfloored_max_abs_from_1":
                            std_dev,
                    }))
                sup_extra = {
                    "standardization_axis": "time",
                    "T2_no_mean_subtraction": True,
                    "temporal_std_of_R_unfloored_max_abs_deviation_from_1":
                        std_dev,
                    "std_one_claim": "std_t(R)=1 only where raw sigma_t > "
                                     "eps; floor records actual result",
                }
                return _finish(
                    mother, factors, rem, executed=True, states=states,
                    support_extra=sup_extra, recovery=recovery,
                    actual_divisor=divisor_arr, raw_std=raw_std_arr,
                    standardization=standardization,
                    broadcast_meta=broadcast)
        # T6 peak normalization
        f_res = ctx.field_max()
        fb_val, fb_valid, bmeta = _broadcast_factor(
            f_res.value, f_res.valid, target_shape, "field_static", "Fmax")
        broadcast = {"factor": bmeta}
        missing_factor = mother_valid & ~fb_valid
        denom_zero = mother_valid & fb_valid & \
            (np.nan_to_num(fb_val, nan=0.0) == 0)
        denom_nonpos = mother_valid & fb_valid & \
            (np.nan_to_num(fb_val, nan=0.0) < 0)
        good_denom = mother_valid & fb_valid & \
            (np.nan_to_num(fb_val, nan=0.0) > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            R_val = np.where(
                good_denom,
                np.divide(mother_val,
                          np.where(good_denom, fb_val, 1.0)),
                np.nan)
        R_valid = good_denom
        factors = [f_res]
        recov = np.where(R_valid, fb_val * R_val, np.nan)
        recovery = _compare_recovery(
            recov, mother_val, R_valid & mother_valid, rtol=rtol,
            atol=atol, recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        states = _states_record(
            mother_valid, R_valid, denom_zero=denom_zero,
            denom_nonpos=denom_nonpos, missing_factor=missing_factor)
        rem = OPS.ObjectResult(
            f"stage2.{pid}.R", R_val, R_valid, unit="1",
            meta=ctx._meta_common({
                "definition": spec["remainder_formula"],
                "remainder_name": spec["remainder_name"],
                "max_remainder_diagnostic": "equals 1 on fully defined "
                                            "cell trajectories"}))
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra={
                "per_cell_max_support": "valid time observations only; "
                                        "missing excluded not zero",
            }, recovery=recovery, broadcast_meta=broadcast)

    # ------------------------------------------------------------------
    # T4 standardized total-load curve
    # ------------------------------------------------------------------
    if pid == "T4":
        L_res = ctx.load_total()
        if L_res.value is None:
            mother = L_res
            rem = OPS.ObjectResult(
                "stage2.T4.R", None, None, unit="1",
                status=OPS.STATUS_MISSING, reason="load_total_unavailable",
                meta=ctx._meta_common())
            return _finish(
                mother, [], rem, executed=False,
                reason="load_total_unavailable",
                recovery=_compare_recovery(
                    None, None, None, rtol=rtol, atol=atol, executed=False,
                    unavailable_reason="load_total_unavailable",
                    recovery_formula=spec["recovery_formula"]),
                states=_states_record(np.zeros(1, bool), np.zeros(1, bool)))
        mother = L_res
        mean_res = ctx.result("time.load_total_mean")
        std_res = ctx.result("time.load_total_std")
        raw_std_arr = np.asarray(std_res.value, dtype=np.float64)
        divisor_arr, floor_mask, srec = _standardization_record(
            raw_std_arr, std_res.valid, eps=EPS_STD,
            axis_name="time_per_foot_curve")
        standardization = srec
        # broadcast factors [2] -> [T,2]
        fb_mu, fb_mu_valid, bmeta_mu = _broadcast_factor(
            mean_res.value, mean_res.valid, (ctx.T, 2), "curve_foot",
            "\\bar L")
        fb_sig, fb_sig_valid, bmeta_sig = _broadcast_factor(
            std_res.value, std_res.valid, (ctx.T, 2), "curve_foot",
            "sigma_t(L)")
        fb_div, fb_div_valid, bmeta_div = _broadcast_factor(
            divisor_arr, std_res.valid, (ctx.T, 2), "curve_foot",
            "sigma_eps(L)")
        broadcast = {"mean": bmeta_mu, "std": bmeta_sig, "divisor": bmeta_div}
        mother_valid = mother.valid.copy()
        mother_val = mother.value
        missing_factor = mother_valid & ~(fb_mu_valid & fb_sig_valid)
        R_valid = mother_valid & fb_mu_valid & fb_sig_valid & fb_div_valid
        with np.errstate(invalid="ignore", divide="ignore"):
            R_val = np.where(
                R_valid,
                (mother_val - fb_mu) / np.where(R_valid, fb_div, 1.0),
                np.nan)
        factors = [mean_res, std_res]
        factor_subterms = {
            "mean": mean_res, "std": std_res,
            "joint": spec["factor_subterms"].get("joint")}
        recov = np.where(R_valid, fb_div * R_val + fb_mu, np.nan)
        recovery = _compare_recovery(
            recov, mother_val, R_valid & mother_valid, rtol=rtol, atol=atol,
            recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        mean_dev = None
        if R_valid.any():
            rmean, rmv, _ = OPS.time_mean(R_val, R_valid, dt=ctx.dt)
            ok = rmv & std_res.valid & (~floor_mask)
            if ok.any():
                mean_dev = float(np.nanmax(np.abs(rmean[ok])))
        states = _states_record(
            mother_valid, R_valid, missing_factor=missing_factor,
            constant_cells=int(srec["n_constant_zero_std_values"]),
            floor_applied_cells=int(srec["n_floor_applied_values"]))
        rem = OPS.ObjectResult(
            "stage2.T4.R", R_val, R_valid, unit="1",
            meta=ctx._meta_common({
                "definition": spec["remainder_formula"],
                "remainder_name": spec["remainder_name"],
                "standardization": {
                    "epsilon": EPS_STD,
                    "n_floor_applied": srec["n_floor_applied_values"],
                    "n_constant": srec["n_constant_zero_std_values"]},
                "temporal_mean_of_remainder_unfloored_max_abs": mean_dev,
            }))
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra={
                "standardization_axis": "time_per_foot_curve",
                "statistics_support": "same valid load frames for mean/std",
                "temporal_mean_of_R_unfloored_max_abs_deviation": mean_dev,
            }, recovery=recovery, actual_divisor=divisor_arr,
            raw_std=raw_std_arr, standardization=standardization,
            factor_subterms=factor_subterms, broadcast_meta=broadcast)

    # ------------------------------------------------------------------
    # T5 COP offset process, COP-defined support only
    # ------------------------------------------------------------------
    if pid == "T5":
        cop_res = ctx.cop()
        if cop_res.valid is None or not cop_res.valid.any():
            mother = cop_res
            rem = OPS.ObjectResult(
                "stage2.T5.R", None, None, unit=ctx.coords_unit,
                status=OPS.STATUS_PAIRING_UNAVAILABLE,
                reason="cop_defined_support_empty",
                meta=ctx._meta_common({
                    "cop_support_only": True, "interpolation_used": False}))
            return _finish(
                mother, [], rem, executed=False,
                reason="cop_defined_support_empty",
                support_extra={
                    "cop_support_only": True,
                    "interpolation_used": False,
                    "n_cop_valid_frames_per_foot": [0, 0],
                    "cop_defined_support_empty": True,
                },
                states=_states_record(
                    np.zeros_like(cop_res.valid, dtype=bool)
                    if cop_res.valid is not None else
                    np.zeros((ctx.T, 2, 2), dtype=bool),
                    np.zeros_like(cop_res.valid, dtype=bool)
                    if cop_res.valid is not None else
                    np.zeros((ctx.T, 2, 2), dtype=bool)),
                recovery=_compare_recovery(
                    None, None, None, rtol=rtol, atol=atol, executed=False,
                    unavailable_reason="cop_defined_support_empty",
                    recovery_formula=spec["recovery_formula"]))
        mother = cop_res
        mean_res = ctx.result("time.cop_mean")
        fb_val, fb_valid, bmeta = _broadcast_factor(
            mean_res.value, mean_res.valid, (ctx.T, 2, 2), "cop_mean",
            "\\bar c")
        broadcast = {"factor": bmeta}
        mother_valid = mother.valid.copy()
        mother_val = mother.value
        missing_factor = mother_valid & ~fb_valid
        R_valid = mother_valid & fb_valid
        R_val = np.where(R_valid, mother_val - fb_val, np.nan)
        factors = [mean_res]
        recov = np.where(R_valid, fb_val + R_val, np.nan)
        recovery = _compare_recovery(
            recov, mother_val, R_valid & mother_valid, rtol=rtol, atol=atol,
            recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        cop_valid_frames = mother.valid.any(axis=-1)  # [T,2]
        n_cop_valid = [int(cop_valid_frames[:, f].sum()) for f in range(2)]
        n_cop_undef = [int(ctx.T - n_cop_valid[f]) for f in range(2)]
        states = _states_record(
            mother_valid, R_valid, missing_factor=missing_factor)
        rem = OPS.ObjectResult(
            "stage2.T5.R", R_val, R_valid, unit=ctx.coords_unit,
            meta=ctx._meta_common({
                "definition": spec["remainder_formula"],
                "remainder_name": spec["remainder_name"],
                "cop_support_only": True,
                "interpolation_used": False,
                "invalid_cop_frames_remain_nan": True}))
        support_extra = {
            "cop_support_only": True,
            "interpolation_used": False,
            "n_cop_valid_frames_per_foot": n_cop_valid,
            "n_cop_undefined_frames_per_foot": n_cop_undef,
            "cop_support_fraction_per_foot": [
                float(n_cop_valid[f]) / float(ctx.T) for f in range(2)],
            "no_gap_free_curve_claim": True,
        }
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra=support_extra, recovery=recovery,
            broadcast_meta=broadcast)

    # ------------------------------------------------------------------
    # B1 bilateral total/load shares
    # ------------------------------------------------------------------
    if pid == "B1":
        bil = ctx.bilateral_objects()
        pair_res = bil["bilateral.load_pair"]
        sum_res = bil["bilateral.load_sum"]
        alpha_res = bil["bilateral.load_asymmetry"]
        diff_res = bil["bilateral.load_diff"]
        L = pair_res.value
        if L is None:
            mother = pair_res
            rem = OPS.ObjectResult(
                "stage2.B1.R", None, None, unit="1",
                status=OPS.STATUS_MISSING, reason="load_pair_unavailable",
                meta=ctx._meta_common())
            return _finish(
                mother, [], rem, executed=False,
                reason="load_pair_unavailable",
                recovery=_compare_recovery(
                    None, None, None, rtol=rtol, atol=atol, executed=False,
                    unavailable_reason="load_pair_unavailable",
                    recovery_formula=spec["recovery_formula"]),
                states=_states_record(np.zeros(1, bool), np.zeros(1, bool)))
        Vpair = pair_res.valid  # [T,2] per foot valid
        both = Vpair[:, 0] & Vpair[:, 1]
        pair_vals = np.where(both[:, None] & Vpair,
                             L, np.nan)
        pair_valid_b = both[:, None] & np.ones((1, 2), dtype=bool)
        mother = OPS.ObjectResult(
            "bilateral.load_pair", pair_vals, pair_valid_b,
            status=OPS.STATUS_DEFINED if pair_valid_b.any()
            else OPS.STATUS_UNDEFINED,
            reason=None if pair_valid_b.any() else "incomplete_pair_support",
            unit=ctx.load_unit,
            meta=ctx._meta_common({
                "definition": "(L_L,L_R) on common pair support where both "
                              "feet valid",
                "requires_both_feet_valid": True}))
        mother_valid = pair_valid_b.copy()
        mother_val = pair_vals
        lplus = sum_res.value  # [T]
        lplus_valid = sum_res.valid  # [T]
        fb_val, fb_valid, bmeta = _broadcast_factor(
            lplus, lplus_valid, (ctx.T, 2), "pair_time", "L_+")
        broadcast = {"factor": bmeta}
        missing_factor = mother_valid & ~fb_valid
        denom = fb_val
        denom_zero = mother_valid & fb_valid & \
            (np.nan_to_num(denom, nan=0.0) == 0)
        denom_nonpos = mother_valid & fb_valid & \
            (np.nan_to_num(denom, nan=0.0) < 0)
        good_denom = mother_valid & fb_valid & \
            (np.nan_to_num(denom, nan=0.0) > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            R_val = np.where(
                good_denom,
                np.divide(mother_val, np.where(good_denom, denom, 1.0)),
                np.nan)
        R_valid = good_denom
        factors = [sum_res]
        recov = np.where(R_valid, denom * R_val, np.nan)
        recovery = _compare_recovery(
            recov, mother_val, R_valid & mother_valid, rtol=rtol, atol=atol,
            recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        # alphs equivalence on L_+>0 common support
        alpha_eq_err = None
        sum_diff_err = None
        if R_valid.any():
            good_pair = R_valid[:, 0] & R_valid[:, 1] & both & \
                lplus_valid & (lplus > 0)
            if good_pair.any():
                a = alpha_res.value[good_pair]
                rL = R_val[good_pair, 0]
                rR = R_val[good_pair, 1]
                e1 = max(float(np.max(np.abs(rL - (1 + a) / 2))),
                         float(np.max(np.abs(rR - (1 - a) / 2))))
                alpha_eq_err = e1
                # sum/diff reference relation
                Lp = sum_res.value[good_pair]
                Lm = diff_res.value[good_pair]
                recL = (Lp + Lm) / 2
                recR = (Lp - Lm) / 2
                e2 = max(float(np.max(np.abs(recL - pair_vals[good_pair, 0]))),
                         float(np.max(np.abs(recR - pair_vals[good_pair, 1]))))
                sum_diff_err = e2
        sum_dev = None
        if R_valid.any():
            s = R_val[R_valid[:, 0] & R_valid[:, 1]].sum(axis=1)
            if s.size:
                sum_dev = float(np.max(np.abs(s - 1.0)))
        states = _states_record(
            mother_valid, R_valid, denom_zero=denom_zero,
            denom_nonpos=denom_nonpos, missing_factor=missing_factor)
        rem = OPS.ObjectResult(
            "stage2.B1.R", R_val, R_valid, unit="1",
            meta=ctx._meta_common({
                "definition": "R=(L_L/L_+, L_R/L_+)",
                "shares_sum_equals_1_max_abs_deviation": sum_dev,
                "alpha_equivalence_max_abs_error": alpha_eq_err,
                "alpha_share_equivalence": "R_L=(1+alpha)/2, "
                                           "R_R=(1-alpha)/2 on L_+>0",
            }))
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra={
                "n_invalid_pair_frames": int((~both).sum()),
                "n_valid_pair_frames": int(both.sum()),
                "missing_foot_not_zero_filled": True,
                "share_sum_equals_1_max_abs_deviation": sum_dev,
                "alpha_equivalence_max_abs_error": alpha_eq_err,
                "alpha_equivalence_condition": "L_+>0 common support",
                "sum_diff_reference_max_abs_error": sum_diff_err,
                "alpha_and_shares_equivalent_expression": True,
            }, recovery=recovery, broadcast_meta=broadcast)

    # ------------------------------------------------------------------
    # D1 / D2 support-duration contrast
    # ------------------------------------------------------------------
    if pid in ("D1", "D2"):
        D_res = ctx.instance_duration()
        mother = (ctx.field_integral() if pid == "D1"
                  else ctx.mask_integral())
        if pid == "D2" and not ctx.M_supplied:
            rem = OPS.ObjectResult(
                "stage2.D2.R", None, None, unit="1",
                status=OPS.STATUS_MISSING,
                reason="contact_mask_not_supplied",
                meta=ctx._meta_common())
            return _finish(
                mother, [D_res], rem, executed=False,
                reason="contact_mask_not_supplied",
                states=_states_record(base_support and
                                      np.zeros((2, ctx.H, ctx.W), bool),
                                      np.zeros((2, ctx.H, ctx.W), bool)),
                recovery=_compare_recovery(
                    None, None, None, rtol=rtol, atol=atol, executed=False,
                    unavailable_reason="contact_mask_not_supplied",
                    recovery_formula=spec["recovery_formula"]))
        counts = ctx.V.sum(axis=0)  # [2,H,W]
        active = ctx.active_mask
        active_counts = counts[active] if active.any() else np.array([], dtype=int)
        uniform_support = bool(
            active.any() and active_counts.size > 0 and
            np.all(active_counts == active_counts[0]) and
            int(active_counts[0]) > 0)
        n_valid_uniform = int(active_counts[0]) if uniform_support else 0
        full_support = bool(uniform_support and n_valid_uniform == ctx.T)
        D = ctx.D
        D_eff = float(n_valid_uniform) * ctx.dt if uniform_support else 0.0
        D_scale = D if full_support else D_eff
        if not uniform_support or not (D > 0):
            rem = OPS.ObjectResult(
                f"stage2.{pid}.R", None, None, unit=spec["units"]["remainder"],
                status=OPS.STATUS_PAIRING_UNAVAILABLE,
                reason="non_uniform_time_support_for_common_D",
                meta=ctx._meta_common({
                    "pairing_skipped": True,
                    "common_uniform_time_support": False,
                    "all_active_cells_full_time_support": False,
                    "D_instance": D,
                    "per_cell_effective_time_support_counts_min":
                        int(active_counts.min()) if active_counts.size else None,
                    "per_cell_effective_time_support_counts_max":
                        int(active_counts.max()) if active_counts.size else None,
                    "raw_std": None, "actual_divisor": None}))
            states = {
                "n_mother_valid_elements": int(
                    (mother.valid.sum() if mother.valid is not None else 0)),
                "n_valid_remainder_elements": 0,
                "n_zero_denominator_elements": 0,
                "n_nonpositive_denominator_elements": 0,
                "n_missing_factor_elements": 0,
                "pairing_unavailable": True,
                "reason": "non_uniform_time_support_for_common_D",
            }
            return _finish(
                mother, [D_res], rem, executed=False,
                reason="non_uniform_time_support_for_common_D",
                support_extra={
                    "common_uniform_time_support": False,
                    "all_active_cells_full_time_support": False,
                    "pairing_skipped": True,
                    "per_cell_effective_time_support_counts_min":
                        int(active_counts.min()) if active_counts.size else None,
                    "per_cell_effective_time_support_counts_max":
                        int(active_counts.max()) if active_counts.size else None,
                    "D_instance": D,
                    "requires_uniform_common_support_counts": True,
                }, states=states,
                recovery=_compare_recovery(
                    None, None, None, rtol=rtol, atol=atol, executed=False,
                    unavailable_reason="non_uniform_time_support_for_common_D",
                    recovery_formula=spec["recovery_formula"],
                    target_name=spec["recovery_target_name"]))
        # Uniform support (full D=N*dt, or uniform partial D_eff=n_valid*dt)
        D_val = np.asarray(D_scale, dtype=np.float64)
        # Keep the stage-1 D object semantics explicit, while the pairing
        # factor uses the actual support scale consistent with integral/mean.
        D_factor = OPS.ObjectResult(
            "instance.duration_support", np.asarray(D_scale, dtype=np.float64),
            np.asarray(True),
            status=OPS.STATUS_DEFINED,
            reason=None, unit="s",
            meta=ctx._meta_common({
                "definition": "D_scale = D (full support N*dt) or actual "
                              "effective support n_valid*dt when partial "
                              "missing is uniform across active cells",
                "D_instance": D,
                "D_effective": D_eff,
                "uses_effective_support": bool(not full_support),
                "common_valid_counts_per_active_cell": n_valid_uniform,
                "all_active_cells_full_time_support": full_support,
                "support_convention": "dt * valid observation count",
            }))
        fb_val, fb_valid, bmeta = _broadcast_factor(
            D_val, np.asarray(True), (2, ctx.H, ctx.W), "scalar", "D")
        broadcast = {"factor": bmeta}
        mother_valid = (mother.valid.copy() if mother.valid is not None
                        else np.zeros((2, ctx.H, ctx.W), bool))
        mother_val = mother.value
        missing_factor = mother_valid & ~fb_valid
        R_valid = mother_valid & fb_valid & (D_scale > 0) & ctx.active_mask
        with np.errstate(invalid="ignore", divide="ignore"):
            R_val = np.where(R_valid, mother_val / D_scale, np.nan)
        factors = [D_factor]
        recov = np.where(R_valid, D_scale * R_val, np.nan)
        recovery = _compare_recovery(
            recov, mother_val, R_valid & mother_valid, rtol=rtol, atol=atol,
            recovery_formula=spec["recovery_formula"],
            target_name=spec["recovery_target_name"])
        states = _states_record(
            mother_valid, R_valid, missing_factor=missing_factor)
        # diagnostic R equals mean / rho
        compare_obj = (ctx.field_mean() if pid == "D1" else ctx.mask_mean())
        eq_err = None
        if compare_obj.value is not None and R_valid.any():
            valid_eq = R_valid & compare_obj.valid
            if valid_eq.any():
                eq_err = float(np.nanmax(np.abs(
                    R_val[valid_eq] - compare_obj.value[valid_eq])))
        rem = OPS.ObjectResult(
            f"stage2.{pid}.R", R_val, R_valid, unit=spec["units"]["remainder"],
            meta=ctx._meta_common({
                "definition": spec["remainder_formula"],
                "remainder_name": spec["remainder_name"],
                "equals_stage1_mean_or_rho_max_abs_diff": eq_err,
                "support_common_uniform_D_required": True,
                "uses_full_instance_D": bool(full_support),
                "uses_effective_uniform_D": bool(not full_support),
                "D_scale": float(D_scale),
                "D_instance": float(D),
                "D_effective": float(D_eff)}))
        return _finish(
            mother, factors, rem, executed=True, states=states,
            support_extra={
                "common_uniform_time_support": True,
                "all_active_cells_full_time_support": full_support,
                "D_instance": D,
                "D_effective": D_eff,
                "D_scale_used": float(D_scale),
                "uses_effective_uniform_D": bool(not full_support),
                "common_valid_counts_per_active_cell": n_valid_uniform,
                "support_is_consistent_with_D": True,
                "equals_stage1_mean_or_rho_max_abs_diff": eq_err,
                "pairing_not_same_source_single_axis_core": True,
            }, recovery=recovery, broadcast_meta=broadcast)

    raise KeyError(f"unknown pairing {pid!r}")


def build_pairing(pairing_id, ctx: OPS.AxisFieldContext, *, tol=None):
    if pairing_id not in PAIRING_SPECS:
        raise KeyError(f"unknown pairing {pairing_id!r}")
    return _run_pairing(ctx, pairing_id, tol=tol)


def build_all_pairings(ctx: OPS.AxisFieldContext, *, tol=None):
    return OrderedDict((pid, build_pairing(pid, ctx, tol=tol))
                       for pid in PAIRING_IDS)


def validate_stage2_registry():
    req_spec = [
        "pairing_id", "name", "mother_object_id", "mother_name",
        "factor_object_ids", "factor_names", "axis", "operation_family",
        "formula", "remainder_object_id", "remainder_name",
        "remainder_formula", "recovery_target_object_id",
        "recovery_target_name", "recovery_formula", "valid_condition",
        "support_rule", "denominator_rule", "epsilon_rule", "units",
        "dimensions", "broadcast_rule",
    ]
    errors = []
    for pid, e in PAIRING_SPECS.items():
        for k in req_spec:
            if k not in e:
                errors.append(f"{pid}: missing {k}")
        if pid not in PAIRING_IDS:
            errors.append(f"{pid}: extra pairing id")
    missing = [p for p in PAIRING_IDS if p not in PAIRING_SPECS]
    if missing:
        errors.append(f"missing pairings {missing}")
    if EPS_STD != 1e-6:
        errors.append("EPS_STD must be 1e-6")
    for pid in ("T2", "T3", "T4"):
        if "1e-6" not in PAIRING_SPECS[pid]["epsilon_rule"]:
            errors.append(f"{pid}: epsilon rule missing 1e-6")
    for pid in ("T3", "T4"):
        st = PAIRING_SPECS[pid]["factor_subterms"]
        if not all(k in st for k in ("mean", "std", "joint")):
            errors.append(f"{pid}: missing factor subterms")
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "n_pairings": len(PAIRING_SPECS),
        "pairing_ids": list(PAIRING_IDS),
        "epsilon_std": EPS_STD,
    }
