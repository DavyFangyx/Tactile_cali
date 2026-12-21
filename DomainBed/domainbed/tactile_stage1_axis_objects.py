"""Stage-1 object registry, representative grid and native identity checks.

The registry covers the fixed first-batch representative grid of the new
stage-1 design: value branches F/M, intra-foot spatial objects, temporal
objects, left/right sub-axis objects, contact branch objects, instance
support duration, and temporal position/expansion objects that are outside
the current first-batch representative output grid scope (the single-contact
event boundaries themselves are defined by the fixed per-foot contiguous
contact-interval rule).  Each entry registers value branch, axis, operator family, parent,
path, coordinate/time reference, unit, validity/undefined conditions, output
structure and layout exceptions (UnderPressure 1x16 grid gradient is
``layout_not_applicable``).

Relations are registered into three separate tables: equivalence, compression
and joint recoverability.  Equivalence identities are checked natively only
when their stated support/weight conditions hold; non-equivalent paths are
never merged.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from domainbed import tactile_axis_operators as OPS

R2_SPACE = ("R2: registered in-foot coordinates/areas/regions; layout config "
            "per dataset; UnderPressure 1x16 sparse cell storage is not an "
            "image grid and is never interpolated")
R4_TIME = ("R4: complete instance real native time support; t=0 at instance "
           "start, native dt=1/hz, D=N*dt half-open support")
R5_EVENT = ("R5: fixed-instance first/last observed contact time; not a "
            "single complete contact event boundary")
R3_BILATERAL = ("R3: left/right channel order preserved; paired support "
                "requires both feet valid; no missing-foot zero fill")

_PLACEHOLDER = "__OBJECT_ID__"


def _reg_entry(object_id, **kw):
    base = {
        "object_id": object_id,
        "name": kw.pop("name", object_id),
        "symbol": kw.pop("symbol", None),
        "description": kw.pop("description", ""),
        "value_branch": kw.pop("value_branch", "load"),
        "axis": kw.pop("axis", "none"),
        "operator_family": kw.pop("operator_family", "retain"),
        "statistical_type": kw.pop("statistical_type", None),
        "parent_object_id": kw.pop("parent_object_id", None),
        "path": kw.pop("path", []),
        "coordinate_rule": kw.pop("coordinate_rule", R2_SPACE),
        "time_reference": kw.pop("time_reference", R4_TIME),
        "unit": kw.pop("unit", "load_unit"),
        "valid_condition": kw.pop("valid_condition", ""),
        "invalid_undefined_conditions": kw.pop(
            "invalid_undefined_conditions", "missing observations excluded; "
            "undefined/zero-denominator entries are NaN with valid=False; "
            "never filled with zero"),
        "degenerate_conditions": kw.pop(
            "degenerate_conditions", "single-observation/constant groups "
            "recorded; no silent zero denominator"),
        "output_structure": kw.pop("output_structure", "array"),
        "shape_desc": kw.pop("shape_desc", ""),
        "layout_exception": kw.pop("layout_exception", None),
        "implementation": kw.pop("implementation", ""),
        "representative": kw.pop("representative", True),
        "status": kw.pop("status", "implemented"),
        "coverage_fields": kw.pop(
            "coverage_fields", ["n_valid_elements", "n_total_elements",
                                "valid_fraction"]),
        "notes": kw.pop("notes", ""),
    }
    base.update(kw)
    return base


def _build_registry():
    R = OrderedDict()
    def add(oid, **kw):
        R[oid] = _reg_entry(oid, **kw)

    # value branches
    add("field.load", name="F", symbol="F", description="Complete load field",
        value_branch="load", axis="none", operator_family="retain",
        statistical_type="value_field", parent_object_id=None,
        path=["complete native sequence field"],
        unit="load_unit (ADC_amplitude / N / psi_cell_proxy)",
        valid_condition="V = finite & active layout cell; valid non-contact "
                        "zero retained; missing stored NaN/valid=False",
        output_structure="spatiotemporal_field", shape_desc="[T,2,H,W]",
        implementation="AxisFieldContext.F", representative=True,
        coverage_fields=["n_valid_elements", "n_total_elements",
                         "valid_fraction"])
    add("mask.contact", name="M", symbol="M", description="Binary contact mask",
        value_branch="contact", axis="none", operator_family="retain",
        statistical_type="binary_mask", parent_object_id="field.load",
        path=["F", "R1 contact threshold rule"],
        unit="1 (binary)", valid_condition="threshold rule on raw input per "
        "dataset (fixed or per-cell p95) & valid raw observation; invalid "
        "observations are not contact zero",
        output_structure="spatiotemporal_binary_mask",
        shape_desc="[T,2,H,W]", implementation="AxisFieldContext.M",
        representative=True,
        coverage_fields=["n_valid_elements", "valid_fraction"])

    # spatial objects
    add("spatial.load_total", name="L_l(t)", symbol="L_l(t)",
        description="Single-foot total load curve", value_branch="load",
        axis="space:in_foot", operator_family="quantity",
        statistical_type="quantity", parent_object_id="field.load",
        path=["F", "space sum over active cells", "retain time & foot"],
        unit="load_unit", valid_condition="at least one valid active layout "
        "cell at t; sum over valid active cells; missing cells excluded and "
        "never zero-filled; valid non-contact zeros participate",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.load_total", representative=True)
    add("spatial.contact_area", name="A_l(t)", symbol="A_l(t)",
        description="Single-foot contact area curve", value_branch="contact",
        axis="space:in_foot", operator_family="quantity",
        statistical_type="quantity", parent_object_id="mask.contact",
        path=["M", "area weighted sum", "retain time & foot"],
        unit="cell_area_unit", valid_condition="contact mask defined and at "
        "least one valid active cell at t; sum over valid active cells; "
        "no contact in valid support -> valid 0; missing cells excluded", output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.contact_area", representative=True)
    add("spatial.load_nonsmoothness", name="sigma_r(F)",
        symbol="sigma_r(F)", description="Spatial load nonsmoothness over "
        "valid contact cells", value_branch="load", axis="space:in_foot",
        operator_family="value_dispersion", statistical_type="dispersion",
        parent_object_id="field.load",
        path=["F", "restrict to valid contact support M=1",
              "cell-equal population std ddof=0"],
        unit="load_unit", valid_condition="at least one valid contact cell "
        "(M=1 & V) per frame-foot; other missing cells excluded; no valid "
        "contact -> undefined; one contact cell -> 0 with n_contact_cells=1 "
        "recorded; cell-equal weights",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.load_nonsmoothness",
        representative=True)
    add("spatial.peak_load", name="P_l(t)", symbol="P_l(t)",
        description="Peak cell load curve", value_branch="load",
        axis="space:in_foot", operator_family="extremum",
        statistical_type="extremum", parent_object_id="field.load",
        path=["F", "max_i over active cells", "retain time & foot"],
        unit="load_unit", valid_condition="at least one valid active cell at "
        "t; max over valid active cells; missing cells excluded",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.peak_load", representative=True)
    add("spatial.cop", name="c_l(t)", symbol="c_l(t)",
        description="Load-weighted centre of pressure process",
        value_branch="load", axis="space:in_foot",
        operator_family="position", statistical_type="position",
        parent_object_id="field.load",
        path=["F", "weighted first spatial moment", "retain time & foot"],
        unit="coord_unit", valid_condition="weights over valid active cells "
        "at t; denominator > 0 (zero denominator -> undefined, not "
        "interpolated); missing cells excluded",
        output_structure="time_vector_curve", shape_desc="[T,2,2]",
        implementation="AxisFieldContext.cop", representative=True,
        notes="Component order follows registered coords_order (AP,ML).")
    add("spatial.contact_center", name="c_M,l(t)", symbol="c_M(t)",
        description="Contact geometric centre", value_branch="contact",
        axis="space:in_foot", operator_family="position",
        statistical_type="position", parent_object_id="mask.contact",
        path=["M", "area weighted first spatial moment", "retain time & foot"],
        unit="coord_unit", valid_condition="weights over valid active "
        "contact cells at t; A(t)>0; no valid contact -> undefined",
        output_structure="time_vector_curve", shape_desc="[T,2,2]",
        implementation="AxisFieldContext.contact_center", representative=True)
    add("spatial.load_expansion", name="K_l(t)", symbol="K",
        description="Load-weighted spatial second central moment",
        value_branch="load", axis="space:in_foot",
        operator_family="expansion", statistical_type="expansion",
        parent_object_id="field.load",
        path=["F", "load-weighted spatial expansion", "retain time & foot"],
        unit="coord_unit^2",
        valid_condition="weights over valid active cells at t; denominator "
        ">0; zero denominator -> undefined; missing cells excluded",
        output_structure="time_matrix3_curve", shape_desc="[T,2,3]",
        implementation="AxisFieldContext.load_expansion", representative=True,
        notes="Stored as 3 independent components [AP_AP, AP_ML, ML_ML] "
              "following registered coords_order.")
    add("spatial.contact_expansion", name="K_M,l(t)", symbol="K_M",
        description="Area-weighted contact spatial second central moment",
        value_branch="contact", axis="space:in_foot",
        operator_family="expansion", statistical_type="expansion",
        parent_object_id="mask.contact",
        path=["M", "area-weighted spatial expansion", "retain time & foot"],
        unit="coord_unit^2", valid_condition="weights over valid active "
        "contact cells at t; A(t)>0; no valid contact -> undefined",
        output_structure="time_matrix3_curve", shape_desc="[T,2,3]",
        implementation="AxisFieldContext.contact_expansion",
        representative=True)
    grad_valid = ("output position and all required stencil cells valid; "
                  "valid non-contact zero participates; missing/layout-out "
                  "not zero-filled; invalid stencil or output -> NaN/invalid")
    grad_exc = {
        "TactileUnderPressureAction": "layout_not_applicable: native 1x16 "
        "sparse cell storage is not an insole image grid; no interpolation "
        "or new adjacency algorithm introduced",
        "generic_axis_dim_lt_2": "layout_not_applicable",
    }
    add("spatial.grad_grid_row", name="(nabla_grid F)_h",
        symbol="G_h", description="Signed grid gradient along row axis h "
        "(grid spacing 1; interior central, boundary one-sided)",
        value_branch="load", axis="space:in_foot",
        operator_family="variation", statistical_type="variation",
        parent_object_id="field.load",
        path=["F", "grid row difference: interior (F(h+1)-F(h-1))/2, "
              "boundary F(1)-F(0) / F(H-1)-F(H-2)"],
        unit="load_unit/grid_cell", valid_condition=grad_valid,
        output_structure="spatiotemporal_field", shape_desc="[T,2,H,W]",
        layout_exception=grad_exc,
        implementation="AxisFieldContext.grid_gradient_component('h')",
        representative=True,
        notes="Rows follow original tensor layout; AP/ML interpretation "
              "follows registered coordinate layout; grid spacing 1.")
    add("spatial.grad_grid_col", name="(nabla_grid F)_w",
        symbol="G_w", description="Signed grid gradient along column axis w "
        "(grid spacing 1; interior central, boundary one-sided)",
        value_branch="load", axis="space:in_foot",
        operator_family="variation", statistical_type="variation",
        parent_object_id="field.load",
        path=["F", "grid col difference: interior (F(w+1)-F(w-1))/2, "
              "boundary F(1)-F(0) / F(W-1)-F(W-2)"],
        unit="load_unit/grid_cell", valid_condition=grad_valid,
        output_structure="spatiotemporal_field", shape_desc="[T,2,H,W]",
        layout_exception=grad_exc,
        implementation="AxisFieldContext.grid_gradient_component('w')",
        representative=True)
    add("spatial.region_load", name="L_{lr}(t)", symbol="L_{lr}(t)",
        description="Fixed-region load curve per foot",
        value_branch="load", axis="space:in_foot",
        operator_family="quantity", statistical_type="quantity",
        parent_object_id="field.load",
        path=["F", "R2 fixed regions Omega_r", "region sum",
              "retain time, foot, region"],
        unit="load_unit", valid_condition="at least one valid active cell "
        "inside region at t; sum over valid active cells in region; missing "
        "cells excluded, never zero-filled; region with no active cells "
        "missing",
        output_structure="time_region_curve", shape_desc="[T,2,R]",
        implementation="AxisFieldContext.region_load", representative=True)
    add("spatial.region_contact_area", name="A_{lr}(t)",
        symbol="A_{lr}(t)", description="Fixed-region contact area curve",
        value_branch="contact", axis="space:in_foot",
        operator_family="quantity", statistical_type="quantity",
        parent_object_id="mask.contact",
        path=["M", "R2 fixed regions Omega_r", "area weighted region sum",
              "retain time, foot, region"],
        unit="cell_area_unit", valid_condition="at least one valid active "
        "cell inside region at t and contact mask defined; sum over valid "
        "active cells; missing cells excluded",
        output_structure="time_region_curve", shape_desc="[T,2,R]",
        implementation="AxisFieldContext.region_contact_area",
        representative=True)

    # temporal objects on field
    add("time.field_mean", name="\\bar F", symbol="Fbar",
        description="Temporal mean load map", value_branch="load",
        axis="time", operator_family="quantity", statistical_type="mean",
        parent_object_id="field.load",
        path=["F", "time mean over each cell's valid observations"],
        unit="load_unit", valid_condition="each cell has >=1 valid time "
        "observation; missing time excluded, not zero",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_mean", representative=True,
        notes="Fixed name \\bar F; J=D\\bar F only on consistent common "
              "support.")
    add("time.field_std", name="sigma_t(F)", symbol="sigma_t(F)",
        description="Temporal population std load map", value_branch="load",
        axis="time", operator_family="value_dispersion",
        statistical_type="dispersion", parent_object_id="field.load",
        path=["F", "time population std ddof=0 over valid observations"],
        unit="load_unit", valid_condition="each cell has >=1 valid time "
        "observation; valid non-contact zeros/swing zeros participate; "
        "missing not zero; single obs -> 0",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_std", representative=True)
    add("time.field_max", name="max_t F", symbol="Fmax",
        description="Temporal peak load map", value_branch="load",
        axis="time", operator_family="extremum",
        statistical_type="extremum", parent_object_id="field.load",
        path=["F", "max over valid time observations"],
        unit="load_unit", valid_condition="each cell has >=1 valid time "
        "observation; missing excluded; valid zeros participate",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_max", representative=True,
        notes="Distinct from spatial peak curve P_l(t); time max includes "
              "valid non-contact frames.")
    add("time.field_integral", name="J", symbol="J",
        description="Temporal integral load map", value_branch="load",
        axis="time", operator_family="quantity", statistical_type="integral",
        parent_object_id="field.load",
        path=["F", "dt * sum over valid observations"],
        unit="load_unit*s", valid_condition="cell has >=1 valid time "
        "observation; effective support recorded; J=D_eff*mean per cell",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_integral", representative=True,
        notes="Full-instance cumulative / contains collection-duration "
              "factor when complete; D1 stage-2 pairing requires uniform "
              "common support.")
    add("time.field_diff", name="Delta_t F", symbol="Delta_t F",
        description="Forward temporal difference load field",
        value_branch="load", axis="time", operator_family="variation",
        statistical_type="variation", parent_object_id="field.load",
        path=["F", "forward adjacent difference (F[t+1]-F[t])/dt"],
        unit="load_unit/s", valid_condition="both adjacent frames valid; no "
        "cross-missing bridging; endpoint intervals invalid if either "
        "missing",
        output_structure="spatiotemporal_field", shape_desc="[T-1,2,H,W]",
        implementation="AxisFieldContext.field_diff", representative=True)
    add("time.field_first_contact", name="t^{first}", symbol="t_first",
        description="First observed contact time map per cell",
        value_branch="contact", axis="time", operator_family="event",
        statistical_type="event", parent_object_id="mask.contact",
        path=["M", "R5 min valid observed contact time per cell"],
        time_reference=R5_EVENT, unit="s",
        valid_condition="cell observes contact within instance valid support; "
        "no contact -> undefined (not zero); invalid time not contact",
        output_structure="static_time_map", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_first_contact",
        representative=True,
        notes="Instance observation, not single-contact touchdown.")
    add("time.field_last_contact", name="t^{last}", symbol="t_last",
        description="Last observed contact time map per cell",
        value_branch="contact", axis="time", operator_family="event",
        statistical_type="event", parent_object_id="mask.contact",
        path=["M", "R5 max valid observed contact time per cell"],
        time_reference=R5_EVENT, unit="s",
        valid_condition="cell observes contact within instance valid support; "
        "no contact -> undefined",
        output_structure="static_time_map", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.field_last_contact",
        representative=True)
    add("time.contact_occupancy_ratio", name="rho", symbol="rho",
        description="Contact occupancy ratio map", value_branch="contact",
        axis="time", operator_family="quantity", statistical_type="mean",
        parent_object_id="mask.contact",
        path=["M", "time mean over valid observations"],
        unit="1", valid_condition="cell has >=1 valid time observation; "
        "missing excluded from denominator; no obs -> missing",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.mask_mean", representative=True,
        notes="Fixed name rho; C=D_eff*rho per cell.")
    add("time.contact_cumulative_duration", name="C", symbol="C",
        description="Cumulative contact duration map", value_branch="contact",
        axis="time", operator_family="quantity", statistical_type="integral",
        parent_object_id="mask.contact",
        path=["M", "dt * sum over valid observations"],
        unit="s", valid_condition="cell has >=1 valid time observation; "
        "no contact -> valid 0 if cell observed valid times; missing "
        "observation not included",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.mask_integral", representative=True,
        notes="Fixed name C; full-instance cumulative when complete; D2 "
              "stage-2 pairing requires uniform common support.")
    add("time.contact_mask_std_derived", name="sigma_t(M)",
        symbol="sigma_t(M)", description="Derived temporal std of binary "
        "contact mask", value_branch="contact", axis="time",
        operator_family="value_dispersion", statistical_type="dispersion",
        parent_object_id="time.contact_occupancy_ratio",
        path=["rho", "sqrt(rho(1-rho))"],
        unit="1", valid_condition="binary M, equal time weights, same valid "
        "time support, population std ddof=0",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.mask_std_time_derived",
        representative=False, status="derived_equivalence",
        notes="Equivalence dedup; not a new independent representative.")
    add("time.contact_mask_max_derived", name="max_t M",
        symbol="max_t M", description="Derived temporal max of binary mask",
        value_branch="contact", axis="time", operator_family="extremum",
        statistical_type="extremum",
        parent_object_id="time.contact_occupancy_ratio",
        path=["rho", "1[rho>0]"], unit="1",
        valid_condition="at least one valid observation; binary M",
        output_structure="static_field", shape_desc="[2,H,W]",
        implementation="AxisFieldContext.mask_max_time_derived",
        representative=False, status="derived_equivalence",
        notes="Equivalence dedup; not a new independent representative.")
    add("spatial.contact_mask_std_derived", name="sigma_{r,a}(M)",
        symbol="sigma_{r,a}(M)",
        description="Derived area-weighted spatial std of contact mask",
        value_branch="contact", axis="space:in_foot",
        operator_family="value_dispersion", statistical_type="dispersion",
        parent_object_id="spatial.contact_area",
        path=["p=A/A_grid", "sqrt(p(1-p))"],
        unit="1", valid_condition="same fixed valid grid support, positive "
        "area weights for mean/std, population std ddof=0; unweighted cell "
        "std equal only when cell areas equal",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.spatial_mask_std_derived",
        representative=False, status="derived_equivalence",
        notes="Equivalence dedup; not a new independent representative.")
    add("spatial.contact_mask_max_derived", name="max_i M",
        symbol="max_i M", description="Derived spatial max of contact mask",
        value_branch="contact", axis="space:in_foot",
        operator_family="extremum", statistical_type="extremum",
        parent_object_id="spatial.contact_area",
        path=["A", "1[A>0]"], unit="1",
        valid_condition="complete valid grid support",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.spatial_mask_max_derived",
        representative=False, status="derived_equivalence",
        notes="Equivalence dedup; not a new independent representative.")

    # temporal reductions of load curve / cop / global peak
    add("time.load_total_mean", name="\\bar L_l", symbol="Lbar",
        description="Mean per-foot total load", value_branch="load",
        axis="time", operator_family="quantity", statistical_type="mean",
        parent_object_id="spatial.load_total",
        path=["L_l(t)", "time mean over valid frames"], unit="load_unit",
        valid_condition="foot has >=1 valid load frame; missing frames "
        "excluded not zero", output_structure="foot_vector",
        shape_desc="[2]", implementation="AxisFieldContext.time_reduce")
    add("time.load_total_std", name="sigma_t(L_l)",
        symbol="sigma_t(L)", description="Temporal population std of total "
        "load curve", value_branch="load", axis="time",
        operator_family="value_dispersion", statistical_type="dispersion",
        parent_object_id="spatial.load_total",
        path=["L_l(t)", "time population std ddof=0"], unit="load_unit",
        valid_condition="foot has >=1 valid load frame",
        output_structure="foot_vector", shape_desc="[2]",
        implementation="AxisFieldContext.time_reduce", representative=True)
    add("time.load_total_max", name="max_t L_l",
        symbol="max_t L", description="Temporal peak total load",
        value_branch="load", axis="time", operator_family="extremum",
        statistical_type="extremum", parent_object_id="spatial.load_total",
        path=["L_l(t)", "max over valid frames"], unit="load_unit",
        valid_condition="foot has >=1 valid load frame",
        output_structure="foot_vector", shape_desc="[2]",
        implementation="AxisFieldContext.time_reduce", representative=True)
    add("time.load_total_integral", name="J_{L_l}",
        symbol="J_L", description="Temporal integral of total load curve",
        value_branch="load", axis="time", operator_family="quantity",
        statistical_type="integral", parent_object_id="spatial.load_total",
        path=["L_l(t)", "dt * sum over valid frames"], unit="load_unit*s",
        valid_condition="foot has >=1 valid load frame; effective support "
        "recorded", output_structure="foot_vector", shape_desc="[2]",
        implementation="AxisFieldContext.time_reduce", representative=False)
    add("time.load_total_diff", name="Delta_t L_l",
        symbol="Delta_t L", description="Forward difference of total load",
        value_branch="load", axis="time", operator_family="variation",
        statistical_type="variation", parent_object_id="spatial.load_total",
        path=["L_l(t)", "forward adjacent difference / dt"],
        unit="load_unit/s", valid_condition="both adjacent frames valid; no "
        "cross-missing bridging", output_structure="time_curve",
        shape_desc="[T-1,2]", implementation="AxisFieldContext.time_reduce",
        representative=True)
    add("time.global_peak", name="max_t,max_i F",
        symbol="global_peak",
        description="Global peak per foot (max_t P_l(t))",
        value_branch="load", axis="time",
        operator_family="extremum", statistical_type="extremum",
        parent_object_id="spatial.peak_load",
        path=["P_l(t)=max_i F", "max over valid frames"], unit="load_unit",
        valid_condition="foot has >=1 complete valid frame; equals "
        "max_i max_t F under common valid time support",
        output_structure="foot_vector", shape_desc="[2]",
        implementation="AxisFieldContext.time_reduce", representative=True)
    add("time.cop_mean", name="\\bar c_l", symbol="cbar",
        description="Time-mean COP (equal-time mean of COP process)",
        value_branch="load", axis="time", operator_family="quantity",
        statistical_type="mean", parent_object_id="spatial.cop",
        path=["c_l(t)", "time mean over COP-defined frames"],
        unit="coord_unit", valid_condition="foot/coord has >=1 valid COP "
        "frame; COP undefined frames excluded, not interpolated",
        output_structure="foot_coord_vector", shape_desc="[2,2]",
        implementation="AxisFieldContext.time_reduce", representative=True,
        notes="Distinct from c(Fbar)=time.field_mean_cop; not merged.")
    add("time.cop_std", name="sigma_t(c_l)", symbol="sigma_t(c)",
        description="Component-wise temporal std of COP process",
        value_branch="load", axis="time", operator_family="value_dispersion",
        statistical_type="dispersion", parent_object_id="spatial.cop",
        path=["c_l(t)", "time population std ddof=0 over COP-defined frames"],
        unit="coord_unit", valid_condition="coord has >=1 valid COP frame; "
        "not mixed with spatial expansion matrix",
        output_structure="foot_coord_vector", shape_desc="[2,2]",
        implementation="AxisFieldContext.time_reduce", representative=True,
        notes="Reported per registered coordinate component; not a spatial "
              "expansion matrix.")
    add("time.cop_diff", name="Delta_t c_l", symbol="Delta_t c",
        description="COP velocity forward difference", value_branch="load",
        axis="time", operator_family="variation",
        statistical_type="variation", parent_object_id="spatial.cop",
        path=["c_l(t)", "forward adjacent difference / dt"],
        unit="coord_unit/s", valid_condition="both adjacent COP frames "
        "defined; no bridging over undefined COP frames",
        output_structure="time_coord_curve", shape_desc="[T-1,2,2]",
        implementation="AxisFieldContext.time_reduce", representative=True)
    add("time.field_mean_cop", name="c(\\bar F)", symbol="c(Fbar)",
        description="COP of the mean load map", value_branch="load",
        axis="space+time", operator_family="position",
        statistical_type="position", parent_object_id="time.field_mean",
        path=["F", "time mean", "spatial position statistic"],
        unit="coord_unit", valid_condition="at least one valid mean cell in "
        "active layout and sum > 0; weights over valid mean cells; distinct "
        "from time.cop_mean",
        output_structure="foot_coord_vector", shape_desc="[2,2]",
        implementation="AxisFieldContext.field_mean_cop",
        representative=True,
        notes="Relation c(Fbar)=Mean_t[L c]/Mean_t L requires joint L,c "
              "inputs and common support.")

    # temporal position/expansion: single-contact event boundaries are
    # already fixed by event.contact_intervals; these map outputs are outside
    # the current first-batch representative output grid scope.
    add("time.temporal_centroid", name="t_center(F)",
        symbol="t_center", description="Temporal centroid of load within a "
        "single-contact contact interval (outside first-batch output scope)",
        value_branch="load", axis="time", operator_family="position",
        statistical_type="position", parent_object_id="field.load",
        path=["event.contact_intervals event window",
              "normalized first time moment"],
        unit="s", valid_condition="single-contact event boundaries are "
        "defined by event.contact_intervals (per-foot maximal contiguous "
        "contact state 1 intervals, with missing/boundary truncation "
        "recorded); not computed on the full multi-contact instance",
        output_structure="not_produced_first_batch_scope",
        shape_desc="not produced in current first-batch output grid",
        implementation="outside_first_batch_output_scope",
        representative=False, status="not_in_first_batch_scope",
        notes="Single-contact event definition is fixed by "
              "event.contact_intervals; this temporal centroid map is simply "
              "outside the current first-batch representative output grid, "
              "not an undecided event-definition issue.")
    add("time.temporal_expansion", name="K_t(F)",
        symbol="K_t", description="Temporal expansion of load within a "
        "single-contact contact interval (outside first-batch output scope)",
        value_branch="load", axis="time", operator_family="expansion",
        statistical_type="expansion", parent_object_id="field.load",
        path=["event.contact_intervals event window",
              "normalized second central time moment"],
        unit="s^2", valid_condition="single-contact event boundaries are "
        "defined by event.contact_intervals; not computed on the full "
        "instance",
        output_structure="not_produced_first_batch_scope",
        shape_desc="not produced in current first-batch output grid",
        implementation="outside_first_batch_output_scope",
        representative=False, status="not_in_first_batch_scope",
        notes="Single-contact event definition is fixed by "
              "event.contact_intervals; this temporal expansion map is "
              "outside the current first-batch representative output grid, "
              "not an undecided event-definition issue.")

    # instance duration
    add("instance.duration_support", name="D", symbol="D",
        description="Instance support duration", value_branch="support",
        axis="support", operator_family="duration",
        statistical_type="duration", parent_object_id=None,
        path=["native sampling support N*dt"],
        time_reference="R4 native half-open support t_i=i*dt, D=N*dt",
        unit="s", valid_condition="N_native>=1 and dt>0; partial missing "
        "observations use actual effective support per object and do not "
        "change instance D",
        output_structure="scalar", shape_desc="[]",
        implementation="AxisFieldContext.instance_duration",
        representative=True)

    # bilateral objects
    add("bilateral.load_pair", name="(L_L,L_R)", symbol="(L_L,L_R)",
        description="Left and right foot total load pair", value_branch="load",
        axis="space:bilateral", operator_family="retain",
        statistical_type="quantity", parent_object_id="spatial.load_total",
        path=["L_l(t)", "split left/right", "retain time"],
        coordinate_rule=R3_BILATERAL, unit="load_unit",
        valid_condition="each foot valid per frame; pair sums/differences "
        "require both feet valid",
        output_structure="time_curve", shape_desc="[T,2]",
        implementation="AxisFieldContext.bilateral_objects",
        representative=True)
    add("bilateral.load_sum", name="L_+", symbol="L_+",
        description="Bilateral total load", value_branch="load",
        axis="space:bilateral", operator_family="quantity",
        statistical_type="quantity", parent_object_id="bilateral.load_pair",
        path=["(L_L,L_R)", "sum along bilateral axis", "retain time"],
        coordinate_rule=R3_BILATERAL, unit="load_unit",
        valid_condition="both feet valid at frame; missing foot not zero",
        output_structure="time_curve", shape_desc="[T]",
        implementation="AxisFieldContext.bilateral_objects",
        representative=True)
    add("bilateral.load_diff", name="L_-", symbol="L_-",
        description="Bilateral load difference L_L-L_R", value_branch="load",
        axis="space:bilateral", operator_family="quantity",
        statistical_type="quantity", parent_object_id="bilateral.load_pair",
        path=["(L_L,L_R)", "difference L_L-L_R", "retain time"],
        coordinate_rule=R3_BILATERAL, unit="load_unit",
        valid_condition="both feet valid at frame",
        output_structure="time_curve", shape_desc="[T]",
        implementation="AxisFieldContext.bilateral_objects",
        representative=True)
    add("bilateral.load_asymmetry", name="alpha", symbol="alpha",
        description="Relative bilateral load asymmetry L_-/L_+",
        value_branch="load", axis="space:bilateral",
        operator_family="position", statistical_type="ratio",
        parent_object_id="bilateral.load_pair",
        path=["(L_L,L_R)", "relative difference", "retain time"],
        coordinate_rule=R3_BILATERAL, unit="1",
        valid_condition="both feet valid and L_+ != 0; L_+=0 undefined; "
        "positive-total condition L_+>0 for B1/joint recovery",
        invalid_undefined_conditions="L_+=0 -> undefined (NaN, valid=False); "
        "missing foot -> invalid, not zero",
        output_structure="time_curve", shape_desc="[T]",
        implementation="AxisFieldContext.bilateral_objects",
        representative=True)
    return R


STAGE1_OBJECT_REGISTRY = _build_registry()

STAGE1_REPRESENTATIVE_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("representative") and e.get("status") == "implemented"
]
STAGE1_DERIVED_EQUIVALENCE_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "derived_equivalence"
]
STAGE1_DEFERRED_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "not_in_first_batch_scope"
]
STAGE1_LISTED_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "implemented"
]


# Register the contact state / contact interval base objects (new fixed
# definition, left/right independent maximal contiguous runs without
# smoothing or missing bridging).
STAGE1_OBJECT_REGISTRY["event.foot_contact_state"] = _reg_entry(
    "event.foot_contact_state",
    name="m_l(t)", symbol="m_l(t)",
    description="Per-foot contact state sequence (left/right independent)",
    value_branch="contact", axis="time", operator_family="event",
    statistical_type="event_state",
    parent_object_id="mask.contact",
    path=["M", "foot contact 1[exists valid active cell M=1]; 0 only if "
          "all active cells valid and none contact; missing otherwise"],
    unit="state_code", valid_condition="per foot independently; state 1 if "
    "any valid active cell contacts; state 0 only if all active cells valid "
    "and none contact; if no valid contact and some active cell invalid -> "
    "missing/unknown (not 1, not valid 0)",
    invalid_undefined_conditions="missing foot state stored NaN/valid=False; "
    "missing is not zero or one; no smoothing/filling",
    output_structure="foot_state_time_series", shape_desc="[T,2]",
    implementation="AxisFieldContext.foot_contact_state",
    representative=True,
    coverage_fields=["n_valid_elements", "valid_fraction",
                     "per_foot n_missing_frames"])
STAGE1_OBJECT_REGISTRY["event.contact_intervals"] = _reg_entry(
    "event.contact_intervals",
    name="contact_intervals_l", symbol="I_l",
    description="Per-foot maximal contiguous contact intervals "
    "(base observation intervals)",
    value_branch="contact", axis="time", operator_family="event",
    statistical_type="event_interval",
    parent_object_id="event.foot_contact_state",
    path=["m_l(t)", "maximal contiguous runs of state 1; 0 separates; "
          "missing separates without filling/merging/smoothing"],
    time_reference="R4/R5: frame indices/times relative to instance start; "
    "native uniform dt; observed duration n*dt",
    unit="interval_table (times in s, duration s)",
    valid_condition="left/right independent; maximal contiguous 1 runs; "
    "valid 0 separates; missing state separates and is never bridged or "
    "filled; record start/end observed time/frame, contact frame count, "
    "observed duration n*dt; interval touching missing or recording "
    "boundary marked truncated with distinct endpoint reason",
    invalid_undefined_conditions="all-zero valid foot -> defined empty "
    "interval list; missing foot state not treated as 0/1; truncated "
    "interval keeps observed part with endpoint reasons "
    "missing_observation vs recording_boundary",
    degenerate_conditions="single-frame contact interval supported "
    "(n=1, duration=dt)",
    output_structure="interval_table_plus_list",
    shape_desc="[K,7] table + meta.intervals list",
    implementation="AxisFieldContext.contact_intervals",
    representative=True,
    coverage_fields=["n_intervals", "n_truncated_intervals",
                     "per_foot n_intervals",
                     "per_foot n_truncated_intervals"],
    notes="The fixed contact-interval rule is the single-contact event "
          "definition (per-foot maximal contiguous contact state 1 runs; "
          "missing/boundary truncation recorded; no smoothing/filling/"
          "merging or phase resampling). Temporal centroid/expansion maps "
          "remain outside the current first-batch output grid scope, not "
          "because event boundaries are undecided.")
STAGE1_REPRESENTATIVE_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("representative") and e.get("status") == "implemented"
]
STAGE1_DERIVED_EQUIVALENCE_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "derived_equivalence"
]
STAGE1_DEFERRED_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "not_in_first_batch_scope"
]
STAGE1_LISTED_OBJECT_IDS = [
    oid for oid, e in STAGE1_OBJECT_REGISTRY.items()
    if e.get("status") == "implemented"
]

# Single-contact event boundaries are fixed by event.contact_intervals;
# temporal centroid/expansion maps are outside the first-batch output scope.
for _oid in ("time.temporal_centroid", "time.temporal_expansion"):
    STAGE1_OBJECT_REGISTRY[_oid]["notes"] = (
        "Single-contact event boundaries are defined by "
        "event.contact_intervals (per-foot maximal contiguous contact state "
        "1 intervals, with truncation reasons recorded); the temporal "
        "centroid/expansion map itself is outside the current first-batch "
        "representative output grid, not an undecided event-definition "
        "issue; no phase resampling is introduced here.")


# ---------------------------------------------------------------------------
# Derived relation tables (separate by relation type)
# ---------------------------------------------------------------------------
STAGE1_EQUIVALENCE_RELATIONS = OrderedDict([
    ("eq_sum_mean_commute", {
        "relation_type": "equivalence",
        "formula": "sum_i Mean_t F_li = Mean_t sum_i F_li = \\bar L_l",
        "objects": ["time.field_mean", "spatial.load_total",
                    "time.load_total_mean"],
        "condition": "all active cells of the foot share the same valid time "
                     "support (same per-cell valid time mask); missing "
                     "excluded from both paths; consistent units",
        "verified_natively": True,
        "merge_policy": "same statistical object registered once; paths "
                        "recorded; not merged when condition fails",
    }),
    ("eq_max_commute", {
        "relation_type": "equivalence",
        "formula": "max_t max_i F_li(t) = max_i max_t F_li(t)",
        "objects": ["time.global_peak", "time.field_max"],
        "condition": "common valid time support across active cells "
                     "(identical per-cell valid time masks) so complete-frame "
                     "spatial peak and per-cell temporal max cover the same "
                     "valid observations; valid zeros participate",
        "verified_natively": True,
    }),
    ("eq_mask_time_std_dedup", {
        "relation_type": "equivalence",
        "formula": "sigma_t(M)=sqrt(rho(1-rho))",
        "objects": ["time.contact_occupancy_ratio",
                    "time.contact_mask_std_derived"],
        "condition": "binary M with M^2=M, same valid time support, equal "
                     "time weights per cell, population std ddof=0; derived "
                     "object not listed as new independent representative",
        "verified_natively": True,
        "not_bidirectional_inference": "std/mean cannot generally recover "
                                       "contact occupancy/pattern",
    }),
    ("eq_mask_time_max_dedup", {
        "relation_type": "equivalence",
        "formula": "max_t M = 1[rho>0]",
        "objects": ["time.contact_occupancy_ratio",
                    "time.contact_mask_max_derived"],
        "condition": "binary M, at least one valid time observation",
        "verified_natively": True,
    }),
    ("eq_mask_space_std_dedup", {
        "relation_type": "equivalence",
        "formula": "sigma_{r,a}(M)=sqrt(p(1-p)), p=A/A_grid",
        "objects": ["spatial.contact_area",
                    "spatial.contact_mask_std_derived"],
        "condition": "same valid active-cell support for mask spatial mean "
                     "and total area weights per frame; positive area "
                     "weights; A_grid>0; population std ddof=0. Unweighted "
                     "cell-equal std is NOT merged/assumed equal when valid "
                     "cell areas differ.",
        "verified_natively": True,
    }),
    ("eq_mask_space_max_dedup", {
        "relation_type": "equivalence",
        "formula": "max_i M = 1[A>0]",
        "objects": ["spatial.contact_area",
                    "spatial.contact_mask_max_derived"],
        "condition": "at least one valid active cell and positive area "
                     "weights",
        "verified_natively": True,
    }),
])

STAGE1_CONDITIONAL_JOINT_RELATIONS = OrderedDict([
    ("cond_cop_of_mean_field", {
        "relation_type": "conditional_joint_relation",
        "formula": "c(\\bar F) = Mean_t[L(t) c(t)] / Mean_t L(t)",
        "inputs": ["spatial.load_total", "spatial.cop"],
        "target": "time.field_mean_cop",
        "condition": "common valid support across active cells and time; "
                     "Mean_t L != 0; not derivable from time.cop_mean alone",
        "verified_natively": True,
    }),
])

STAGE1_COMPRESSION_RELATIONS = OrderedDict([
    ("comp_F_to_L", {
        "relation_type": "compression", "mother": "field.load",
        "child": "spatial.load_total",
        "operator": "spatial sum over active cells",
        "eliminated": "intra-foot spatial distribution",
        "recoverable": False, "condition": "valid active-cell support",
    }),
    ("comp_F_to_cop", {
        "relation_type": "compression", "mother": "field.load",
        "child": "spatial.cop",
        "operator": "load-weighted spatial first moment",
        "eliminated": "spatial distribution except first moment",
        "recoverable": False, "condition": "valid active support & L>0",
    }),
    ("comp_F_to_Fbar", {
        "relation_type": "compression", "mother": "field.load",
        "child": "time.field_mean",
        "operator": "temporal mean per cell",
        "eliminated": "temporal variation structure",
        "recoverable": False, "condition": "valid per cell",
    }),
    ("comp_F_to_sigma_t_F", {
        "relation_type": "compression", "mother": "field.load",
        "child": "time.field_std",
        "operator": "temporal population std ddof=0 per cell",
        "eliminated": "temporal mean/order/shape except scale",
        "recoverable": False, "condition": "valid per cell",
    }),
    ("comp_M_to_C", {
        "relation_type": "compression", "mother": "mask.contact",
        "child": "time.contact_cumulative_duration",
        "operator": "dt * temporal sum",
        "eliminated": "temporal contact arrangement",
        "recoverable": False, "condition": "valid per cell",
    }),
    ("comp_F_to_contact_intervals", {
        "relation_type": "compression", "mother": "mask.contact",
        "child": "event.contact_intervals",
        "operator": "per-foot foot contact state -> maximal contiguous runs",
        "eliminated": "spatial contact pattern and within-interval cell "
                      "membership",
        "recoverable": False,
        "condition": "per foot valid contact state; missing not bridged",
    }),
])

STAGE1_JOINT_REVERSIBLE_RELATIONS = OrderedDict([
    ("joint_D_Fbar_to_J", {
        "relation_type": "joint_reversible",
        "inputs": ["instance.duration_support", "time.field_mean"],
        "target": "time.field_integral",
        "formula": "J = D * \\bar F",
        "condition": "D>0 and common consistent valid time support "
                     "(per-cell full support); partial missing uses actual "
                     "effective support, not this single D",
        "non_recoverable_side": "J alone cannot recover independent D and "
                                "mean; target map cannot recover full F",
        "verified_natively": True,
    }),
    ("joint_D_rho_to_C", {
        "relation_type": "joint_reversible",
        "inputs": ["instance.duration_support",
                   "time.contact_occupancy_ratio"],
        "target": "time.contact_cumulative_duration",
        "formula": "C = D * rho",
        "condition": "D>0 and common consistent valid time support; partial "
                     "missing uses actual effective support",
        "verified_natively": True,
    }),
    ("joint_sum_diff_to_LR", {
        "relation_type": "joint_reversible",
        "inputs": ["bilateral.load_sum", "bilateral.load_diff"],
        "target": "bilateral.load_pair",
        "formula": "L_L=(L_+ + L_-)/2, L_R=(L_+ - L_-)/2",
        "condition": "both feet valid on common frame support",
        "verified_natively": True,
    }),
    ("joint_sum_alpha_to_LR", {
        "relation_type": "joint_reversible",
        "inputs": ["bilateral.load_sum", "bilateral.load_asymmetry"],
        "target": "bilateral.load_pair",
        "formula": "L_- = alpha L_+; L_L=L_+(1+alpha)/2, "
                   "L_R=L_+(1-alpha)/2",
        "condition": "both feet valid and L_+ > 0 (common support); does not "
                     "extend to alpha-undefined L_+=0 frames",
        "verified_natively": True,
    }),
])


def validate_stage1_registry(required_registry_fields=None):
    """Validate registry completeness and fixed names."""
    req = list(required_registry_fields or [
        "object_id", "name", "value_branch", "axis", "operator_family",
        "parent_object_id", "path", "coordinate_rule", "time_reference",
        "unit", "valid_condition", "invalid_undefined_conditions",
        "degenerate_conditions", "output_structure", "shape_desc",
        "layout_exception", "implementation", "representative", "status",
        "coverage_fields",
    ])
    errors = []
    for oid, e in STAGE1_OBJECT_REGISTRY.items():
        for k in req:
            if k not in e:
                errors.append(f"{oid}: missing field {k}")
        if e.get("object_id") != oid:
            errors.append(f"{oid}: object_id mismatch")
    required_names = [
        "spatial.load_total", "spatial.contact_area",
        "spatial.load_nonsmoothness", "spatial.peak_load", "spatial.cop",
        "spatial.contact_center", "spatial.load_expansion",
        "spatial.contact_expansion", "spatial.grad_grid_row",
        "spatial.grad_grid_col", "spatial.region_load",
        "spatial.region_contact_area", "time.field_mean", "time.field_std",
        "time.field_max", "time.field_integral", "time.field_diff",
        "time.field_first_contact", "time.field_last_contact",
        "time.contact_occupancy_ratio", "time.contact_cumulative_duration",
        "instance.duration_support", "bilateral.load_pair",
        "bilateral.load_sum", "bilateral.load_diff",
        "bilateral.load_asymmetry", "event.foot_contact_state",
        "event.contact_intervals",
    ]
    missing = [x for x in required_names if x not in STAGE1_OBJECT_REGISTRY]
    if missing:
        errors.append(f"missing required objects: {missing}")
    for oid, e in STAGE1_OBJECT_REGISTRY.items():
        if e.get("layout_exception") and not e.get("layout_exception"):
            errors.append(f"{oid}: invalid layout_exception")
    grad_entries = [STAGE1_OBJECT_REGISTRY[x] for x in
                    ("spatial.grad_grid_row", "spatial.grad_grid_col")]
    for e in grad_entries:
        if "TactileUnderPressureAction" not in (e.get("layout_exception") or {}):
            errors.append(f"{e['object_id']}: missing UnderPressure layout "
                          f"exception")
    return {"valid": len(errors) == 0, "errors": errors,
            "n_objects": len(STAGE1_OBJECT_REGISTRY),
            "n_representative_implemented": len(
                STAGE1_REPRESENTATIVE_OBJECT_IDS),
            "n_derived_equivalence": len(STAGE1_DERIVED_EQUIVALENCE_IDS),
            "n_scope_excluded": len(STAGE1_DEFERRED_OBJECT_IDS),
            "n_deferred": 0,
            "representative_ids": list(STAGE1_REPRESENTATIVE_OBJECT_IDS),
            "derived_equivalence_ids": list(
                STAGE1_DERIVED_EQUIVALENCE_IDS),
            "scope_excluded_ids": list(STAGE1_DEFERRED_OBJECT_IDS),
            "deferred_ids": [],
            "relation_counts": {
                "equivalence": len(STAGE1_EQUIVALENCE_RELATIONS),
                "conditional_joint": len(
                    STAGE1_CONDITIONAL_JOINT_RELATIONS),
                "compression": len(STAGE1_COMPRESSION_RELATIONS),
                "joint_reversible": len(
                    STAGE1_JOINT_REVERSIBLE_RELATIONS),
            }}


def compute_stage1_objects(ctx: OPS.AxisFieldContext):
    """Compute all implemented stage-1 registry objects for one instance."""
    out = OrderedDict()
    # value branch field F
    Fval = np.where(ctx.V, ctx.F, np.nan)
    out["field.load"] = OPS._finalize(
        "field.load", Fval, ctx.V, unit=ctx.load_unit,
        meta=ctx._meta_common({
            "definition": "F complete load field",
            "invalid_not_zero_filled": True,
        }), reason="no_valid_field_observations")
    # mask M
    if ctx.M_supplied:
        Mval = np.where(ctx.V, ctx.M.astype(np.float64), np.nan)
        out["mask.contact"] = OPS._finalize(
            "mask.contact", Mval, ctx.V, unit="1",
            meta=ctx._meta_common({
                "definition": "M = R1(F) binary contact mask",
                "contact_rule": ctx.contact_meta,
                "invalid_not_contact_zero": True,
            }), reason="no_valid_contact_observations")
    else:
        out["mask.contact"] = OPS.ObjectResult(
            "mask.contact", None, None, status=OPS.STATUS_MISSING,
            reason="contact_mask_not_supplied", unit="1",
            meta=ctx._meta_common())
    # implemented registry objects
    for oid, entry in STAGE1_OBJECT_REGISTRY.items():
        if oid in out:
            continue
        if entry.get("status") == "not_in_first_batch_scope":
            out[oid] = OPS.ObjectResult(
                oid, None, None,
                status=OPS.STATUS_NOT_IN_FIRST_BATCH_SCOPE,
                reason="outside_first_batch_output_scope",
                unit=entry.get("unit"), meta={
                    "valid_condition": entry.get("valid_condition"),
                    "notes": entry.get("notes"),
                })
            continue
        if entry.get("status") == "derived_equivalence":
            out[oid] = ctx.result(oid)
            continue
        if oid.startswith("event."):
            out[oid] = ctx.result(oid)
            continue
        # registry-only names not directly in result mapping:
        if oid in ("time.cop_std", "time.cop_diff"):
            out[oid] = ctx.result(oid)
            continue
        out[oid] = ctx.result(oid)
    return out


def _compare_arrays(recovered, target, valid, rtol, atol):
    valid = np.asarray(valid, dtype=bool)
    if recovered is None or target is None:
        return {"checked": False, "passed": None, "n_checked": 0,
                "max_abs_error": None, "max_rel_error": None,
                "status": "not_checked", "reason": "missing_values"}
    r = np.asarray(recovered, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if r.shape != t.shape:
        return {"checked": False, "passed": False, "n_checked": 0,
                "max_abs_error": None, "max_rel_error": None,
                "status": "shape_mismatch",
                "reason": f"shape {r.shape} != {t.shape}"}
    good = valid & np.isfinite(r) & np.isfinite(t)
    n = int(good.sum())
    if n == 0:
        return {"checked": False, "passed": None, "n_checked": 0,
                "max_abs_error": None, "max_rel_error": None,
                "status": "not_checked", "reason": "no_common_valid_elements"}
    diff = np.abs(r[good] - t[good])
    max_abs = float(diff.max())
    denom = np.maximum(np.abs(t[good]), float(atol))
    max_rel = float((diff / denom).max())
    passed = bool(np.allclose(r[good], t[good], rtol=rtol, atol=atol,
                              equal_nan=False))
    return {"checked": True, "passed": passed, "n_checked": n,
            "max_abs_error": max_abs, "max_rel_error": max_rel,
            "status": "passed" if passed else "failed", "reason": None}


def _rel_result(relation_id, spec, condition_met, cond_reason, comparison,
                rtol, atol):
    out = {
        "relation_id": relation_id,
        "relation_type": spec.get("relation_type"),
        "formula": spec.get("formula"),
        "condition": spec.get("condition"),
        "condition_met": bool(condition_met),
        "condition_reason": cond_reason,
        "tolerance": {"rtol": float(rtol), "atol": float(atol)},
    }
    out.update(comparison)
    if not condition_met:
        out.update({
            "checked": False, "passed": None,
            "status": "condition_not_met",
            "reason": cond_reason or "condition_not_met",
        })
    return out


def check_stage1_native_identities(ctx: OPS.AxisFieldContext,
                                   op_results=None, *,
                                   rtol=OPS.DEFAULT_NATIVE_RTOL,
                                   atol=OPS.DEFAULT_NATIVE_ATOL):
    """Check stage-1 equivalence/joint identities natively on valid support.

    Identities are only evaluated when their registered support/weight
    conditions hold; otherwise the relation explicitly reports
    ``condition_not_met`` and the two paths are not merged.
    """
    r = op_results or compute_stage1_objects(ctx)
    cond = OPS.check_stage1_equivalence_conditions(ctx)
    rels = OrderedDict()

    # --- commutation: sum_i Mean_t F = Mean_t sum_i F = \bar L_l
    def _check_sum_mean():
        spec = STAGE1_EQUIVALENCE_RELATIONS["eq_sum_mean_commute"]
        fm = r["time.field_mean"]
        ltm = r["time.load_total_mean"]
        foot_conds = []
        rec_parts, tgt_parts = [], []
        for f in range(2):
            info = cond["common_time_support_per_foot"][
                ("L", "R")[f]]
            active = ctx.active_mask[f]
            if not active.any():
                foot_conds.append((False, "no_active_cells"))
                continue
            if not info["condition_met"]:
                foot_conds.append((False, info.get("reason")))
                continue
            if fm.value is None or ltm.value is None:
                foot_conds.append((False, "missing_values"))
                continue
            # sum over active cells of cell mean; need all active means valid
            cell_valid = fm.valid[f][active]
            if not cell_valid.all() or not ltm.valid[f]:
                foot_conds.append((False, "missing_valid_observation"))
                continue
            sum_mean = float(np.sum(fm.value[f][active]))
            mean_sum = float(ltm.value[f])
            rec_parts.append(sum_mean)
            tgt_parts.append(mean_sum)
            foot_conds.append((True, None))
        cond_met = len(rec_parts) > 0 and all(c for c, _ in foot_conds)
        reasons = [x for c, x in foot_conds if not c]
        if not cond_met:
            return _rel_result(
                "eq_sum_mean_commute", spec, False,
                ";".join([str(x) for x in reasons if x]) or
                "no_active_foot_condition",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        comp = _compare_arrays(np.asarray(rec_parts),
                               np.asarray(tgt_parts),
                               np.ones(len(rec_parts), dtype=bool),
                               rtol, atol)
        return _rel_result("eq_sum_mean_commute", spec, True, None,
                           comp, rtol, atol)

    rels["eq_sum_mean_commute"] = _check_sum_mean()

    # --- max commutation: max_t max_i = max_i max_t
    def _check_max_commute():
        spec = STAGE1_EQUIVALENCE_RELATIONS["eq_max_commute"]
        fmax = r["time.field_max"]
        gpeak = r["time.global_peak"]
        cond_met = all(
            cond["common_time_support_per_foot"][("L", "R")[f]][
                "condition_met"]
            for f in range(2) if ctx.active_mask[f].any())
        has_active = any(bool(ctx.active_mask[f].any()) for f in range(2))
        if not cond_met or not has_active or fmax.value is None or \
                gpeak.value is None:
            return _rel_result(
                "eq_max_commute", spec, False,
                "common_valid_time_support_condition_not_met" if not cond_met
                else "missing_values",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec = np.full(2, np.nan)
        tgt = np.full(2, np.nan)
        for f in range(2):
            act = ctx.active_mask[f]
            if not act.any():
                continue
            vals = fmax.value[f][act]
            vv = fmax.valid[f][act]
            if not vv.any() or not gpeak.valid[f]:
                continue
            rec[f] = float(np.max(vals[vv]))
            tgt[f] = float(gpeak.value[f])
        valid = np.isfinite(rec) & np.isfinite(tgt)
        if not valid.any():
            return _rel_result(
                "eq_max_commute", spec, False, "no_common_valid_elements",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        comp = _compare_arrays(rec, tgt, valid, rtol, atol)
        return _rel_result("eq_max_commute", spec, True, None, comp,
                           rtol, atol)
    rels["eq_max_commute"] = _check_max_commute()

    # --- binary mask time std / max dedup
    def _check_mask_time(op):
        rid = ("eq_mask_time_std_dedup" if op == "std"
               else "eq_mask_time_max_dedup")
        spec = STAGE1_EQUIVALENCE_RELATIONS[rid]
        derived = r[("time.contact_mask_std_derived" if op == "std"
                     else "time.contact_mask_max_derived")]
        if not ctx.M_supplied:
            return _rel_result(rid, spec, False, "contact_mask_not_supplied",
                               {"checked": False, "passed": None,
                                "n_checked": 0, "max_abs_error": None,
                                "max_rel_error": None,
                                "status": "condition_not_met"}, rtol, atol)
        if op == "std":
            direct_val, direct_valid, _ = OPS.time_std(
                ctx.M.astype(np.float64), ctx.V, dt=ctx.dt)
        else:
            direct_val, direct_valid, _ = OPS.time_max(
                ctx.M.astype(np.float64), ctx.V, dt=ctx.dt)
        valid = direct_valid & (derived.valid if derived.valid is not None
                                else False)
        comp = _compare_arrays(direct_val, derived.value, valid, rtol, atol)
        # condition binary + same valid time support + ddof=0 always holds
        condition_met = bool(valid.any()) or direct_valid.any()
        return _rel_result(rid, spec, condition_met, None, comp, rtol, atol)
    rels["eq_mask_time_std_dedup"] = _check_mask_time("std")
    rels["eq_mask_time_max_dedup"] = _check_mask_time("max")

    # --- binary mask spatial weighted std / max dedup
    def _check_mask_space(op):
        rid = ("eq_mask_space_std_dedup" if op == "std"
               else "eq_mask_space_max_dedup")
        spec = STAGE1_EQUIVALENCE_RELATIONS[rid]
        derived = r[("spatial.contact_mask_std_derived" if op == "std"
                     else "spatial.contact_mask_max_derived")]
        if not ctx.M_supplied:
            return _rel_result(rid, spec, False, "contact_mask_not_supplied",
                               {"checked": False, "passed": None,
                                "n_checked": 0, "max_abs_error": None,
                                "max_rel_error": None,
                                "status": "condition_not_met"}, rtol, atol)
        anyv = ctx.any_valid_active
        if not anyv.any():
            return _rel_result(rid, spec, False, "no_valid_active_frames",
                               {"checked": False, "passed": None,
                                "n_checked": 0, "max_abs_error": None,
                                "max_rel_error": None,
                                "status": "condition_not_met"}, rtol, atol)
        area = ctx._clean_area_field()  # [T,2,H,W]
        unweighted_diff = None
        if op == "std":
            rec_vals, tgt_vals = [], []
            uw_vals = []
            for f in range(2):
                act = ctx.active_mask[f]
                if not act.any():
                    continue
                # Same valid active-cell support for mask and total area
                # weights; invalid/missing cells excluded.
                valid_cell = ctx.V[:, f] & act[None]
                w = np.where(valid_cell, area[:, f], 0.0)
                vals = ctx.M[:, f].astype(np.float64)
                mu, std, W = OPS.weighted_mean_std_pop(
                    vals, w, axis=(1, 2))
                n_valid_act = valid_cell.sum(axis=(1, 2)).astype(np.float64)
                cnt = (vals * valid_cell).sum(axis=(1, 2))
                p_unw = np.where(n_valid_act > 0,
                                 cnt / np.maximum(n_valid_act, 1), np.nan)
                uw_std = np.sqrt(np.maximum(p_unw * (1.0 - p_unw), 0.0))
                good = anyv[:, f] & np.isfinite(std) & (W > 0) & \
                    (derived.valid is not None) & \
                    (derived.valid[:, f] if derived.valid is not None
                     else False)
                if not good.any():
                    continue
                rec_vals.append(std[good])
                tgt_vals.append(derived.value[good, f])
                uw_vals.append(uw_std[good])
            if not rec_vals:
                return _rel_result(
                    rid, spec, False, "no_valid_active_frames",
                    {"checked": False, "passed": None, "n_checked": 0,
                     "max_abs_error": None, "max_rel_error": None,
                     "status": "condition_not_met"}, rtol, atol)
            rec = np.concatenate(rec_vals)
            tgt = np.concatenate(tgt_vals)
            comp = _compare_arrays(rec, tgt, np.ones(len(rec), dtype=bool),
                                   rtol, atol)
            uw = np.concatenate(uw_vals)
            unweighted_diff = float(np.max(np.abs(uw - tgt))) if len(tgt) \
                else None
            comp["unweighted_cell_std_max_abs_diff_from_area_weighted"] = \
                unweighted_diff
            comp["unweighted_not_merged_condition"] = (
                "cell-equal std equals area-weighted formula only when "
                "valid active cell areas are equal; not forced/merged "
                "otherwise")
            return _rel_result(rid, spec, True, None, comp, rtol, atol)
        else:
            A = r["spatial.contact_area"].value
            direct_vals, tgt_vals = [], []
            for f in range(2):
                act = ctx.active_mask[f]
                if not act.any():
                    continue
                valid_cell = ctx.V[:, f] & act[None]
                have = valid_cell.any(axis=(1, 2))
                mx = np.where(
                    have,
                    (ctx.M[:, f].astype(np.float64) * valid_cell).sum(
                        axis=(1, 2)) > 0,
                    0.0).astype(np.float64)
                good = anyv[:, f] & have & \
                    (derived.valid[:, f] if derived.valid is not None
                     else False) & np.isfinite(A[:, f])
                if good.any():
                    direct_vals.append(mx[good])
                    tgt_vals.append(derived.value[good, f])
            if not direct_vals:
                return _rel_result(
                    rid, spec, False, "no_valid_active_frames",
                    {"checked": False, "passed": None, "n_checked": 0,
                     "max_abs_error": None, "max_rel_error": None,
                     "status": "condition_not_met"}, rtol, atol)
            rec = np.concatenate(direct_vals)
            tgt = np.concatenate(tgt_vals)
            comp = _compare_arrays(rec, tgt, np.ones(len(rec), dtype=bool),
                                   rtol, atol)
            return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["eq_mask_space_std_dedup"] = _check_mask_space("std")
    rels["eq_mask_space_max_dedup"] = _check_mask_space("max")

    # --- conditional joint relation: c(Fbar) = Mean_t[L c]/Mean_t L
    def _check_cop_mean_field():
        rid = "cond_cop_of_mean_field"
        spec = STAGE1_CONDITIONAL_JOINT_RELATIONS[rid]
        cf = r["time.field_mean_cop"]
        Lres = r["spatial.load_total"]
        cres = r["spatial.cop"]
        condition_met = all(
            cond["common_time_support_per_foot"][("L", "R")[f]][
                "condition_met"]
            for f in range(2) if ctx.active_mask[f].any())
        if not condition_met or cf.value is None or Lres.value is None or \
                cres.value is None:
            return _rel_result(
                rid, spec, False,
                "common_valid_time_support_condition_not_met",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec_parts, tgt_parts = [], []
        for f in range(2):
            if not ctx.active_mask[f].any():
                continue
            for cc in range(2):
                good = Lres.valid[:, f] & cres.valid[:, f, cc] & \
                    np.isfinite(Lres.value[:, f]) & \
                    np.isfinite(cres.value[:, f, cc])
                if not good.any() or not cf.valid[f, cc]:
                    continue
                Lv = Lres.value[good, f]
                cv = cres.value[good, f, cc]
                den = float(np.mean(Lv))
                if abs(den) <= ctx.cop_load_eps:
                    continue
                rec_parts.append(float(np.mean(Lv * cv) / den))
                tgt_parts.append(float(cf.value[f, cc]))
        if not rec_parts:
            return _rel_result(
                rid, spec, False, "no_valid_common_support_or_zero_mean",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec = np.asarray(rec_parts)
        tgt = np.asarray(tgt_parts)
        comp = _compare_arrays(rec, tgt, np.ones(len(rec), dtype=bool),
                               rtol, atol)
        return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["cond_cop_of_mean_field"] = _check_cop_mean_field()

    # --- joint reversibility relations
    def _full_time_support_condition():
        active = ctx.active_mask
        counts = ctx.V.sum(axis=0)  # [2,H,W]
        per_cell_full = (counts == ctx.T) | (~active)
        return bool(per_cell_full.all() and active.any())

    full_support = _full_time_support_condition()

    def _check_D_Fbar_to_J():
        rid = "joint_D_Fbar_to_J"
        spec = STAGE1_JOINT_REVERSIBLE_RELATIONS[rid]
        if not full_support:
            return _rel_result(
                rid, spec, False,
                "non_uniform_or_partial_time_support_for_single_D",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        J = r["time.field_integral"]
        fm = r["time.field_mean"]
        D = ctx.D
        if J.value is None or fm.value is None:
            return _rel_result(
                rid, spec, False, "missing_values",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        active = ctx.active_mask
        rec = D * fm.value
        valid = J.valid & fm.valid & active
        comp = _compare_arrays(rec, J.value, valid, rtol, atol)
        return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["joint_D_Fbar_to_J"] = _check_D_Fbar_to_J()

    def _check_D_rho_to_C():
        rid = "joint_D_rho_to_C"
        spec = STAGE1_JOINT_REVERSIBLE_RELATIONS[rid]
        if not full_support:
            return _rel_result(
                rid, spec, False,
                "non_uniform_or_partial_time_support_for_single_D",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        C = r["time.contact_cumulative_duration"]
        rho = r["time.contact_occupancy_ratio"]
        if C.value is None or rho.value is None:
            return _rel_result(
                rid, spec, False, "missing_values",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec = ctx.D * rho.value
        valid = C.valid & rho.valid & ctx.active_mask
        comp = _compare_arrays(rec, C.value, valid, rtol, atol)
        return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["joint_D_rho_to_C"] = _check_D_rho_to_C()

    def _check_sum_diff_to_LR():
        rid = "joint_sum_diff_to_LR"
        spec = STAGE1_JOINT_REVERSIBLE_RELATIONS[rid]
        pair = r["bilateral.load_pair"]
        s = r["bilateral.load_sum"]
        d = r["bilateral.load_diff"]
        if pair.value is None or s.value is None or d.value is None:
            return _rel_result(
                rid, spec, False, "missing_values",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec = np.stack([(s.value + d.value) / 2.0,
                        (s.value - d.value) / 2.0], axis=-1)
        valid = np.stack([s.valid & d.valid & pair.valid[:, 0],
                          s.valid & d.valid & pair.valid[:, 1]], axis=-1)
        if not valid.any():
            return _rel_result(
                rid, spec, False, "no_common_valid_frames",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        comp = _compare_arrays(rec, pair.value, valid, rtol, atol)
        return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["joint_sum_diff_to_LR"] = _check_sum_diff_to_LR()

    def _check_sum_alpha_to_LR():
        rid = "joint_sum_alpha_to_LR"
        spec = STAGE1_JOINT_REVERSIBLE_RELATIONS[rid]
        pair = r["bilateral.load_pair"]
        s = r["bilateral.load_sum"]
        a = r["bilateral.load_asymmetry"]
        if pair.value is None or s.value is None or a.value is None:
            return _rel_result(
                rid, spec, False, "missing_values",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        cond_frame = s.valid & a.valid & (s.value > 0)
        if not cond_frame.any():
            return _rel_result(
                rid, spec, False, "no_valid_positive_total_frames",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, rtol, atol)
        rec = np.stack([s.value * (1.0 + a.value) / 2.0,
                        s.value * (1.0 - a.value) / 2.0], axis=-1)
        valid = np.stack([cond_frame & pair.valid[:, 0],
                          cond_frame & pair.valid[:, 1]], axis=-1)
        comp = _compare_arrays(rec, pair.value, valid, rtol, atol)
        return _rel_result(rid, spec, True, None, comp, rtol, atol)
    rels["joint_sum_alpha_to_LR"] = _check_sum_alpha_to_LR()

    # --- contact interval partition check
    def _check_contact_intervals():
        iv_res = r.get("event.contact_intervals")
        st_res = r.get("event.foot_contact_state")
        spec = {
            "relation_type": "native_object_consistency",
            "formula": "interval frames partition exactly pooled state "
                       "frames (state==1); no interval includes missing; "
                       "duration=n*dt; truncated iff endpoint missing/"
                       "recording_boundary",
            "condition": "contact mask supplied and foot state known",
        }
        if iv_res is None or st_res is None or not ctx.M_supplied:
            return _rel_result(
                "contact_interval_partition_consistency", spec, False,
                "contact_mask_not_supplied",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, 1e-12, 1e-12)
        codes = st_res.meta.get("state_codes_array")
        if codes is None:
            return _rel_result(
                "contact_interval_partition_consistency", spec, False,
                "state_codes_missing",
                {"checked": False, "passed": None, "n_checked": 0,
                 "max_abs_error": None, "max_rel_error": None,
                 "status": "condition_not_met"}, 1e-12, 1e-12)
        ivals = (iv_res.meta or {}).get("intervals", [])
        errors = []
        covered = np.zeros_like(codes, dtype=bool)
        for iv in ivals:
            f = int(iv["foot_index"])
            s, e = int(iv["start_frame"]), int(iv["end_frame"])
            if s > e or s < 0 or e >= ctx.T:
                errors.append(f"bad interval bounds {s}-{e}")
                continue
            sl = codes[s:e + 1, f]
            if np.any(sl != 1):
                errors.append(f"interval includes non-contact/missing frame "
                              f"foot={f} {s}-{e}")
            if covered[s:e + 1, f].any():
                errors.append(f"overlap interval foot={f} {s}-{e}")
            covered[s:e + 1, f] = True
            if int(iv["n_contact_frames"]) != e - s + 1:
                errors.append("n_contact_frames mismatch")
            if abs(float(iv["observed_duration_seconds"]) -
                   (e - s + 1) * ctx.dt) > 1e-12:
                errors.append("observed duration != n*dt")
            trunc_expected = (
                s == 0 or codes[s - 1, f] == -1 or
                e == ctx.T - 1 or codes[e + 1, f] == -1)
            if bool(iv["truncated"]) != bool(trunc_expected):
                errors.append("truncated flag mismatch")
            if s > 0 and codes[s - 1, f] == -1 and \
                    iv["start_endpoint"] != "missing_observation":
                errors.append("start endpoint missing reason mismatch")
            if e < ctx.T - 1 and codes[e + 1, f] == -1 and \
                    iv["end_endpoint"] != "missing_observation":
                errors.append("end endpoint missing reason mismatch")
        if not np.array_equal(covered, codes == 1):
            errors.append("intervals do not cover exactly state==1 frames")
        passed = len(errors) == 0
        return _rel_result(
            "contact_interval_partition_consistency", spec, True, None,
            {"checked": True, "passed": passed, "n_checked": len(ivals),
             "max_abs_error": 0.0 if passed else None,
             "max_rel_error": 0.0 if passed else None,
             "status": "passed" if passed else "failed",
             "reason": None if passed else ";".join(errors[:5])},
            1e-12, 1e-12)
    rels["contact_interval_partition_consistency"] = \
        _check_contact_intervals()

    failed = [k for k, v in rels.items() if v.get("passed") is False]
    checked = [k for k, v in rels.items() if v.get("checked")]
    skipped = [k for k, v in rels.items()
               if not v.get("condition_met")]
    return {
        "tolerance": {"rtol": float(rtol), "atol": float(atol)},
        "conditions": cond,
        "relations": rels,
        "all_checked_passed": bool(
            all(v.get("passed") is not False for k, v in rels.items()
                if v.get("checked"))),
        "failed_relations": failed,
        "checked_relations": checked,
        "condition_not_met_relations": skipped,
    }
