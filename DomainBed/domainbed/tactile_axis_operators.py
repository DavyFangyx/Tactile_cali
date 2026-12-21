"""Axis operators for the first/second-stage tactile design.

New independent implementation of the first-stage axis operator definitions
and shared numeric helpers used by the stage-2 decoupling module.

Fixed protocol points
---------------------
* Spatial gradient is the **grid gradient** on each foot HxW tensor:
  interior central difference ``(F(h+1,w)-F(h-1,w))/2`` (grid spacing 1),
  boundary one-sided adjacent difference ``F(1)-F(0)`` / ``F(H-1)-F(H-2)``.
  Valid non-contact zeros participate.  Missing/layout-out cells are never
  zero-filled; if any required stencil cell (including the output position)
  is invalid the component is invalid.  UnderPressure 1x16 native storage is
  sparse storage, not an insole image: its gradient is registered
  ``layout_not_applicable`` and is never computed with an ad-hoc adjacency.
* Population standard deviations use ddof=0 everywhere.  Weighted statistics
  retain their original weights.  Standard-deviation normalization floor
  ``EPS_STD = 1e-6`` is an absolute numeric bound in the current mother
  quantity unit (stage 2) and original/raw std + actual divisor are saved.
* Time integral and cumulative contact duration accumulate with the native
  sampling interval ``dt = 1/hz``.  Time mean uses each element's valid
  observations.  Missing observations are excluded (not treated as valid
  zero).  Forward temporal difference connects adjacent frames only and is
  valid only when both endpoints are valid; it never bridges a missing frame.
* Contact thresholds follow the existing per-dataset rule (fixed raw-unit
  threshold or per-cell relative p95) applied to the raw input and validity.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EPS_STD = 1e-6
DEFAULT_NATIVE_RTOL = 1e-5
DEFAULT_NATIVE_ATOL = 1e-6
DEFAULT_COP_LOAD_EPS = 0.0
GRADIENT_GRID_SPACING = 1.0

STATUS_DEFINED = "defined"
STATUS_UNDEFINED = "undefined"
STATUS_MISSING = "missing"
STATUS_LAYOUT_NOT_APPLICABLE = "layout_not_applicable"
STATUS_DEFERRED = "deferred"
STATUS_NOT_IN_FIRST_BATCH_SCOPE = "not_in_first_batch_scope"
STATUS_PAIRING_UNAVAILABLE = "pairing_unavailable"


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class ObjectResult:
    """One computed stage-1 object / intermediate quantity.

    ``value`` uses NaN at invalid positions; ``valid`` is the explicit bool
    mask.  Invalid entries are never silently replaced by zero.
    """

    object_id: str
    value: Optional[np.ndarray]
    valid: Optional[np.ndarray]
    status: str = STATUS_DEFINED
    reason: Optional[str] = None
    unit: str = "unit"
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.value is not None:
            self.value = np.asarray(self.value, dtype=np.float64)
        if self.valid is not None and self.value is not None:
            self.valid = np.asarray(self.valid, dtype=bool)
            if self.valid.shape != self.value.shape:
                raise ValueError(
                    f"{self.object_id}: valid shape {self.valid.shape} != "
                    f"value shape {self.value.shape}")

    @property
    def shape(self):
        return None if self.value is None else tuple(self.value.shape)

    def n_valid(self) -> int:
        return 0 if self.valid is None else int(self.valid.sum())

    def n_total(self) -> int:
        return 0 if self.valid is None else int(self.valid.size)

    def coverage(self) -> Optional[float]:
        if self.valid is None or self.valid.size == 0:
            return None
        return float(self.valid.mean())

    def copy(self) -> "ObjectResult":
        return ObjectResult(
            self.object_id,
            None if self.value is None else self.value.copy(),
            None if self.valid is None else self.valid.copy(),
            status=self.status, reason=self.reason, unit=self.unit,
            meta=dict(self.meta))

    def summary(self) -> dict:
        meta = dict(self.meta)
        # Keep summaries JSON friendly: replace arrays by shape/stat dicts.
        meta_small = {}
        for k, v in meta.items():
            if isinstance(v, np.ndarray):
                if v.size <= 8 and v.dtype.kind in "iufb":
                    meta_small[k] = np.asarray(v).tolist()
                else:
                    meta_small[k] = {"shape": list(v.shape),
                                     "dtype": str(v.dtype)}
            elif isinstance(v, (np.floating, np.integer)):
                meta_small[k] = v.item()
            elif isinstance(v, (dict, list, str, int, float, bool)) or \
                    v is None:
                meta_small[k] = v
            else:
                meta_small[k] = str(v)
        out = {
            "object_id": self.object_id,
            "status": self.status,
            "reason": self.reason,
            "unit": self.unit,
            "shape": None if self.value is None else list(self.value.shape),
            "n_valid": self.n_valid(),
            "n_total": self.n_total(),
            "coverage": self.coverage(),
            "meta": meta_small,
        }
        return out


def _nan_array(shape):
    return np.full(shape, np.nan, dtype=np.float64)


def _finalize(object_id, value, valid, *, unit="unit", meta=None,
              status_override=None, reason_override=None, reason=None):
    meta = dict(meta or {})
    if value is None:
        status = status_override or STATUS_MISSING
        return ObjectResult(object_id, None, None, status=status,
                            reason=reason_override or reason, unit=unit,
                            meta=meta)
    value = np.asarray(value, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    if valid.shape != value.shape:
        raise ValueError(f"{object_id}: valid/value shape mismatch")
    n_valid = int(valid.sum())
    n_total = int(valid.size)
    meta.setdefault("n_valid_elements", n_valid)
    meta.setdefault("n_total_elements", n_total)
    meta.setdefault("valid_fraction", float(n_valid / n_total)
                    if n_total else None)
    if status_override is not None:
        status = status_override
    elif n_valid > 0:
        status = STATUS_DEFINED
    else:
        status = meta.pop("_empty_status", STATUS_UNDEFINED)
    if reason_override is not None:
        reason = reason_override
    if status == STATUS_DEFINED and reason_override is None:
        reason = None
    elif reason is None and status != STATUS_DEFINED:
        reason = meta.get("undefined_reason", "no_valid_elements")
    return ObjectResult(object_id, value, valid, status=status,
                        reason=reason, unit=unit, meta=meta)


def _count_reasons(array_bool_dict):
    return {str(k): int(np.asarray(v).sum())
            for k, v in array_bool_dict.items()}


# ---------------------------------------------------------------------------
# Generic statistics helpers (population ddof=0, weights preserved)
# ---------------------------------------------------------------------------
def weighted_mean_std_pop(values, weights, axis=None, keepdims=False):
    """Weighted mean and population standard deviation (ddof=0).

    Weights are used as supplied (never converted to equal weights).  Invalid
    weights (<=0, NaN) are excluded; if total weight is zero the output is NaN
    and the corresponding effective weight is returned as 0.
    """
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != x.shape:
        raise ValueError(f"weights shape {w.shape} != values shape {x.shape}")
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    xg = np.where(good, x, 0.0)
    wg = np.where(good, w, 0.0)
    W = wg.sum(axis=axis, keepdims=keepdims)
    S = (wg * xg).sum(axis=axis, keepdims=keepdims)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.where(W > 0, S / W, np.nan)
    mu_e = mu if keepdims else np.expand_dims(
        mu, axis) if axis is not None else mu
    # align broadcast
    if axis is not None:
        diff = xg - np.expand_dims(mu, axis=axis)
    else:
        diff = xg - mu_e
    ss = (wg * diff * diff).sum(axis=axis, keepdims=keepdims)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(W > 0, ss / np.where(W > 0, W, 1.0), np.nan)
    std = np.sqrt(np.maximum(var, 0.0))
    return mu, std, W


def weighted_mean_pop(values, weights, axis=None, keepdims=False):
    mu, _, _ = weighted_mean_std_pop(values, weights, axis=axis,
                                     keepdims=keepdims)
    return mu


def weighted_std_pop(values, weights, axis=None, keepdims=False):
    _, std, _ = weighted_mean_std_pop(values, weights, axis=axis,
                                      keepdims=keepdims)
    return std


def time_mean(X, V, *, dt=1.0):
    """Time mean over each element's valid observations (ddof convention n/a)."""
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    good = V & np.isfinite(X)
    cnt = good.sum(axis=0)
    s = np.where(good, X, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)
    valid = cnt > 0
    meta = {
        "time_axis": 0, "valid_observation_counts": cnt,
        "single_observation_elements": int(((cnt == 1) & valid).sum()),
        "effective_support_seconds": cnt.astype(np.float64) * float(dt),
        "dt": float(dt),
    }
    return val, valid, meta


def time_std(X, V, *, dt=1.0):
    """Population temporal std ddof=0 over valid observations."""
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    good = V & np.isfinite(X)
    cnt = good.sum(axis=0)
    mu, _, _ = time_mean(X, V, dt=dt)
    diff = np.where(good, X - mu[None], 0.0)
    ss = (diff * diff).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        var = np.where(cnt > 0, ss / np.maximum(cnt, 1), np.nan)
    std = np.sqrt(np.maximum(var, 0.0))
    valid = cnt > 0
    meta = {
        "ddof": 0,
        "definition": "sqrt(1/N sum_t (X(t)-mean)^2) over valid observations",
        "valid_observation_counts": cnt,
        "single_observation_elements": int(((cnt == 1) & valid).sum()),
        "zero_std_elements": int(((std == 0) & valid).sum()),
        "dt": float(dt),
    }
    return std, valid, meta


def time_max(X, V, *, dt=1.0):
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    good = V & np.isfinite(X)
    cnt = good.sum(axis=0)
    val = np.where(good, X, -np.inf).max(axis=0)
    val = np.where(cnt > 0, val, np.nan)
    meta = {"valid_observation_counts": cnt, "dt": float(dt)}
    return val, cnt > 0, meta


def time_integral(X, V, *, dt=1.0):
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    good = V & np.isfinite(X)
    cnt = good.sum(axis=0)
    s = np.where(good, X, 0.0).sum(axis=0)
    val = s * float(dt)
    with np.errstate(invalid="ignore"):
        val = np.where(cnt > 0, val, np.nan)
    meta = {
        "dt": float(dt),
        "definition": "dt * sum over valid observations (native sampling interval)",
        "valid_observation_counts": cnt,
        "effective_support_counts": cnt,
        "effective_support_seconds": cnt.astype(np.float64) * float(dt),
        "J_equals_Deff_times_mean": True,
    }
    return val, cnt > 0, meta


def time_diff_forward(X, V, *, dt=1.0):
    X = np.asarray(X, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    T = X.shape[0]
    extra = {
        "dt": float(dt),
        "scheme": "forward_adjacent: (X[t+1]-X[t])/dt stored at index t",
        "T_diff": max(T - 1, 0),
        "interval_convention": "forward interval [t_n, t_{n+1}]",
        "no_cross_missing_bridging": True,
        "requires_both_endpoints_valid": True,
    }
    if T < 2:
        return None, None, extra, STATUS_MISSING, "insufficient_time_points"
    good = V & np.isfinite(X)
    val = (X[1:] - X[:-1]) / float(dt)
    valid = good[1:] & good[:-1]
    val = np.where(valid, val, np.nan)
    return val, valid, extra, STATUS_DEFINED, None


# ---------------------------------------------------------------------------
# Contact threshold rule (existing dataset rules)
# ---------------------------------------------------------------------------
def compute_contact_mask(raw_input, V, *, theta, theta_mode,
                         theta_frac=None, active_mask=None):
    """Apply the existing contact threshold rule to raw inputs.

    ``theta_mode`` is ``"fixed"`` (raw threshold scalar/literal) or
    ``"relative_cell_p95"`` (per-cell p95 over valid times times
    ``theta_frac``).  Comparison is strict ``raw > threshold`` and requires
    validity.  Invalid raw inputs are never treated as zero contact values.
    """
    raw = np.asarray(raw_input, dtype=np.float64)
    V = np.asarray(V, dtype=bool)
    if raw.shape != V.shape:
        raise ValueError("raw_input and V shape mismatch")
    finite = np.isfinite(raw)
    good = V & finite
    if active_mask is not None:
        am = np.asarray(active_mask, dtype=bool)
        if am.shape[1:] == raw.shape[1:] and am.ndim == len(raw.shape) - 1:
            good = good & am[None]
        elif am.shape == raw.shape[1:]:
            good = good & am[None]
    mode = str(theta_mode)
    if mode == "fixed":
        if theta is None:
            raise ValueError("fixed contact mode requires theta")
        thr = float(theta)
        with np.errstate(invalid="ignore"):
            m = (raw > thr) & good
    elif mode == "relative_cell_p95":
        frac = 0.20 if theta_frac is None else float(theta_frac)
        x = np.where(good, raw, np.nan)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                p95 = np.nanpercentile(x, 95, axis=0)
        p95 = np.where(np.isfinite(p95) & (p95 > 0), p95, np.inf)
        thr = frac * p95
        with np.errstate(invalid="ignore"):
            m = (raw > thr[None]) & good
    else:
        raise ValueError(f"unsupported theta_mode {theta_mode!r}")
    return m.astype(bool), {
        "theta_mode": mode,
        "theta": None if theta is None else float(theta),
        "theta_frac": None if theta_frac is None else float(theta_frac),
        "comparison": "raw > threshold & valid",
        "invalid_values_not_contact": True,
    }


# ---------------------------------------------------------------------------
# Field context
# ---------------------------------------------------------------------------
class AxisFieldContext:
    """Per-instance native-time field context for stage-1 axis operators.

    Main arrays are shaped ``[T, 2, H, W]`` (T native time, 2 feet L/R,
    HxW native layout).  ``V`` marks valid observations (finite and inside
    the active layout) and ``M`` is the binary contact mask.  Invalid entries
    of ``F`` are stored as NaN (never zero) and only consulted through
    ``V``.
    """

    def __init__(self, F, V, M=None, *, dt=1.0, time_origin=0.0,
                 time_reference="native_time_instance_start_0",
                 cell_area=1.0, coords=None, coords_order=None,
                 coords_unit="unspecified", cell_area_unit="cell_area_proxy",
                 region_masks=None, region_names=None, active_mask=None,
                 load_unit="unit", raw_unit=None, theta=None, theta_mode=None,
                 theta_frac=None, theta_unit=None, raw_input=None,
                 dataset=None, config_key=None, instance_id=None,
                 grid_gradient_applicable=None,
                 grid_gradient_exception_reason=None,
                 axis_convention=None, meta=None,
                 cop_load_eps=DEFAULT_COP_LOAD_EPS):
        F = np.asarray(F, dtype=np.float64)
        V = np.asarray(V, dtype=bool)
        if F.ndim != 4 or F.shape[1] != 2:
            raise ValueError(f"Expected F[T,2,H,W], got {F.shape}")
        if V.shape != F.shape:
            raise ValueError(f"V shape {V.shape} != F shape {F.shape}")
        T, _, H, W = F.shape
        if T < 1 or H < 1 or W < 1:
            raise ValueError(f"empty field shape {F.shape}")
        self.T, self.two, self.H, self.W = T, 2, H, W
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        self.time_origin = float(time_origin)
        self.time_reference = str(time_reference)
        self.time_points = np.arange(T, dtype=np.float64) * self.dt
        # Half-open support convention D = N_native * dt (existing protocol).
        self.D = float(T) * self.dt
        self.endpoint_span = float(T - 1) * self.dt if T > 1 else 0.0
        self.dataset = dataset
        self.config_key = config_key
        self.instance_id = instance_id
        self.load_unit = str(load_unit)
        self.raw_unit = str(raw_unit if raw_unit is not None else load_unit)
        self.cell_area_unit = str(cell_area_unit)
        self.cop_load_eps = float(cop_load_eps)
        self.theta = theta
        self.theta_mode = theta_mode
        self.theta_frac = theta_frac
        self.theta_unit = theta_unit
        self.axis_convention = axis_convention
        self.extra_meta = dict(meta or {})

        # active layout mask
        if active_mask is None:
            am = np.ones((2, H, W), dtype=bool)
        else:
            am = np.asarray(active_mask, dtype=bool)
            if am.shape != (2, H, W):
                raise ValueError(
                    f"active_mask shape {am.shape} != (2,{H},{W})")
        self.active_mask = am
        self.active_b = np.broadcast_to(am[None], F.shape).copy()
        self.V = V & self.active_b & np.isfinite(F)
        # Keep raw F values only on valid support; invalid stored as NaN.
        self.F = np.where(self.V, F, np.nan)

        # cell area: scalar, [2,H,W], [1,2,H,W] or [T,2,H,W]
        ca = np.asarray(cell_area, dtype=np.float64)
        if ca.ndim == 0:
            ca = np.full((2, H, W), float(ca), dtype=np.float64)
        elif ca.ndim == 4 and ca.shape[0] == 1:
            ca = ca[0]
        elif ca.ndim == 4 and ca.shape[0] == T:
            pass
        if ca.ndim == 3:
            if ca.shape != (2, H, W):
                raise ValueError(
                    f"cell_area shape {ca.shape} != (2,{H},{W})")
            self.cell_area = ca
            self.cell_area_for_field = np.broadcast_to(
                ca[None], F.shape).astype(np.float64).copy()
        elif ca.ndim == 4:
            if ca.shape != (T, 2, H, W):
                raise ValueError(
                    f"cell_area shape {ca.shape} != (T,2,{H},{W})")
            self.cell_area = ca
            self.cell_area_for_field = ca.astype(np.float64).copy()
        else:
            raise ValueError(f"unsupported cell_area shape {ca.shape}")
        if not np.isfinite(self.cell_area_for_field).all() or \
                np.any(self.cell_area_for_field <= 0):
            raise ValueError(
                "cell_area must be finite and positive (missing per-sample "
                "area cannot be fabricated as zero)")
        self.cell_area_for_field = np.where(
            self.active_b, self.cell_area_for_field, np.nan)

        # coordinates
        if coords is None:
            hh, ww = np.meshgrid(np.arange(H, dtype=np.float64),
                                 np.arange(W, dtype=np.float64),
                                 indexing="ij")
            cc = np.stack([hh, ww], axis=-1)
            coords_arr = np.stack([cc, cc], axis=0)
            default_order = ("grid_row", "grid_col")
            default_unit = "grid_index"
        else:
            coords_arr = np.asarray(coords, dtype=np.float64)
            if coords_arr.shape != (2, H, W, 2):
                raise ValueError(
                    f"coords shape {coords_arr.shape} != (2,{H},{W},2)")
            default_order = ("AP", "ML")
            default_unit = coords_unit
        self.coords = coords_arr
        if coords_order is None:
            coords_order = default_order
        coords_order = tuple(str(x) for x in coords_order)
        if len(coords_order) != 2:
            raise ValueError("coords_order must have two components")
        self.coords_order = coords_order
        self.coords_unit = (str(coords_unit) if coords is not None
                            else default_unit)
        self.coord_components = [f"{coords_order[0]}_{coords_order[0]}",
                                 f"{coords_order[0]}_{coords_order[1]}",
                                 f"{coords_order[1]}_{coords_order[1]}"]
        self.grid_axis_coord_interpretation = \
            self._infer_grid_axis_coord_interpretation()

        # regions
        if region_masks is None:
            rm = np.ones((1, H, W), dtype=bool)
            rn = ["all"]
        else:
            rm = np.asarray(region_masks, dtype=bool)
            if rm.ndim != 3 or rm.shape[1:] != (H, W):
                raise ValueError(
                    f"region_masks shape {rm.shape} != (R,{H},{W})")
            if region_names is None:
                rn = [f"region{i}" for i in range(rm.shape[0])]
            else:
                rn = [str(x) for x in region_names]
                if len(rn) != rm.shape[0]:
                    raise ValueError("region_names length mismatch")
        self.region_masks = rm
        self.region_names = rn
        # indexed [R, foot, H, W]
        self.region_active_masks = np.transpose(
            rm[None, :, :, :] & am[:, None, :, :], (1, 0, 2, 3)).copy()

        # contact mask
        self.max_explicit_raw = None
        if raw_input is not None:
            self.raw_input = np.asarray(raw_input, dtype=np.float64)
            if self.raw_input.shape != F.shape:
                raise ValueError(
                    f"raw_input shape {self.raw_input.shape} != {F.shape}")
            self.max_explicit_raw = np.where(self.V, self.raw_input, np.nan)
            if M is None and theta_mode is not None:
                M, cmeta = compute_contact_mask(
                    self.raw_input, self.V, theta=theta,
                    theta_mode=theta_mode, theta_frac=theta_frac,
                    active_mask=None)
                self.contact_meta = cmeta
            elif M is not None:
                self.contact_meta = {"source": "explicit_mask"}
            else:
                self.contact_meta = {"source": "mask_not_supplied"}
        else:
            self.raw_input = None
            self.contact_meta = ({"source": "explicit_mask"}
                                 if M is not None else
                                 {"source": "mask_not_supplied"})
        if M is not None:
            M = np.asarray(M, dtype=bool)
            if M.shape != F.shape:
                raise ValueError(f"M shape {M.shape} != F shape {F.shape}")
            self.M = M & self.V
            self.M_supplied = True
        else:
            self.M = None
            self.M_supplied = False

        # layout exception for grid gradient
        if grid_gradient_applicable is None:
            grid_gradient_applicable = not (
                str(dataset or "") == "TactileUnderPressureAction" or
                str(config_key or "") == "TactileUnderPressureAction")
        self.grid_gradient_applicable = bool(grid_gradient_applicable)
        if not self.grid_gradient_applicable and \
                grid_gradient_exception_reason is None:
            grid_gradient_exception_reason = (
                "layout_not_applicable: native 1x16 UnderPressure storage is "
                "sparse cell storage, not a 2D insole image grid; no "
                "interpolation/ad-hoc adjacency introduced")
        self.grid_gradient_exception_reason = grid_gradient_exception_reason

        self._cache = {}

    # -- construction helpers -------------------------------------------
    @classmethod
    def from_arrays(cls, F, V, M=None, **kwargs):
        return cls(F, V, M=M, **kwargs)

    @classmethod
    def from_native_loaded(cls, loaded, dataset=None, sensor=None,
                           config=None, project_root=None, **kwargs):
        """Build context from an existing native loader + sensor metadata.

        Reuses the dataset layout/threshold registration (coords, cell area,
        region masks, theta rule) read-only.  Operators remain implemented
        independently in this module.
        """
        from domainbed import tactile_sequence_components as SC
        from domainbed import tactile_sequence_data as SD
        from domainbed import tactile_sequence_physics as TC
        rec = loaded.get("record") or {}
        ds = dataset or rec.get("dataset") or loaded.get("dataset")
        project_root = project_root or SD.DEFAULT_PROJECT_ROOT
        config = config or TC.load_component_config()
        if sensor is None:
            sensor = SC.build_sensor_for_sequence(
                ds, rec, loaded, config=config, project_root=project_root)
        nm = loaded["meta"]
        V = np.asarray(loaded["V"], dtype=bool)
        # Canonical field load already in loader units (ADC / N / psi proxy)
        F_raw = np.asarray(loaded.get("X", loaded["raw_input"]),
                           dtype=np.float64)
        raw = np.asarray(loaded.get("raw_input", loaded.get("X")),
                         dtype=np.float64)
        if F_raw.shape != V.shape or raw.shape != V.shape:
            raise ValueError(
                f"{nm.get('layout')}: field/raw/V shape mismatch "
                f"{F_raw.shape}/{raw.shape}/{V.shape}")
        T, C, H, W = F_raw.shape
        if C != 2:
            raise ValueError(f"expected 2 feet, got C={C}")
        # sensor cell_area: [2,H,W] or [N,2,H,W] for one sample
        ca = np.asarray(sensor["cell_area"], dtype=np.float64)
        if ca.ndim == 4:
            if ca.shape[0] < 1:
                raise ValueError("empty per-sample cell_area")
            ca = ca[0]
        coords = np.asarray(sensor["coords"], dtype=np.float64)
        active = np.asarray(sensor["active_mask"], dtype=bool)
        theta = sensor.get("theta")
        theta_mode = sensor.get("theta_mode")
        theta_frac = sensor.get("theta_frac")
        # Compute contact mask on raw input using dataset threshold rule
        M, cmeta = compute_contact_mask(
            raw, V, theta=theta, theta_mode=theta_mode,
            theta_frac=theta_frac, active_mask=active)
        kwargs.setdefault("raw_input", raw)
        kwargs.setdefault("cell_area", ca)
        kwargs.setdefault("coords", coords)
        kwargs.setdefault("coords_order", sensor.get("coords_order",
                                                      ["AP", "ML"]))
        kwargs.setdefault("coords_unit", sensor.get("coords_unit",
                                                    "unspecified"))
        kwargs.setdefault("cell_area_unit", sensor.get("cell_area_unit",
                                                       "cell_area_proxy"))
        kwargs.setdefault("region_masks", sensor.get("region_masks"))
        kwargs.setdefault("region_names", sensor.get("region_names"))
        kwargs.setdefault("active_mask", active)
        kwargs.setdefault("dt", 1.0 / float(nm["native_hz"]))
        kwargs.setdefault("time_origin", float(nm.get("native_start", 0.0)))
        kwargs.setdefault("time_reference",
                          "instance_start_0_native_sampling_dt")
        kwargs.setdefault("load_unit", sensor.get("load_unit",
                                                  nm.get("field_unit",
                                                         "unit")))
        kwargs.setdefault("raw_unit", sensor.get("unit",
                                                 nm.get("raw_unit",
                                                        sensor.get("load_unit",
                                                                   "unit"))))
        kwargs.setdefault("theta", theta)
        kwargs.setdefault("theta_mode", theta_mode)
        kwargs.setdefault("theta_frac", theta_frac)
        kwargs.setdefault("theta_unit", sensor.get("theta_unit"))
        kwargs.setdefault("dataset", ds)
        kwargs.setdefault("config_key", sensor.get("config_key"))
        kwargs.setdefault("instance_id", rec.get("instance_id"))
        kwargs.setdefault("axis_convention",
                          (sensor.get("raw_config") or {}).get(
                              "sensor_layout", {}).get("axis_convention"))
        meta = dict(kwargs.pop("meta", {}) or {})
        meta.update({
            "N_native": int(T),
            "native_hz": float(nm["native_hz"]),
            "native_start": float(nm.get("native_start", 0.0)),
            "duration_support_sec": float(T) / float(nm["native_hz"]),
            "field_unit": nm.get("field_unit"),
            "raw_unit": nm.get("raw_unit"),
            "area_conversion": nm.get("area_conversion"),
            "validity_rule": nm.get("validity_rule"),
            "contact_rule": cmeta,
            "native_layout": nm.get("native_layout"),
            "layout_status": sensor.get("layout_status"),
            "theta_source": sensor.get("theta_source"),
            "coords_source": sensor.get("coords_source"),
            "coords_note": sensor.get("coords_note"),
            "cell_area_mode": sensor.get("cell_area_mode"),
            "cell_area_explicit": sensor.get("cell_area_explicit"),
            "cell_area_note": sensor.get("cell_area_note"),
            "active_mask_source": sensor.get("active_mask_source"),
            "region_definition": sensor.get("region_definition"),
            "sensor_config_key": sensor.get("config_key"),
        })
        ctx = cls(F_raw, V, M=M, **kwargs, meta=meta)
        # verify canonical field vs raw*area where possible (consistency)
        if raw is not None and np.isfinite(ca).all():
            area_b = np.broadcast_to(ca[None], F_raw.shape)
            diff = np.nanmax(np.abs(np.where(V, F_raw, np.nan) -
                                    np.where(V, raw * area_b, np.nan))) \
                if V.any() else 0.0
            ctx.extra_meta["field_vs_raw_times_area_max_abs_diff"] = \
                float(diff)
        return ctx

    def _infer_grid_axis_coord_interpretation(self):
        """Describe which coord component varies along grid row/col axes."""
        out = {"row_axis": "grid_h", "col_axis": "grid_w"}
        if self.H < 2 and self.W < 2:
            return out
        c0, c1 = self.coords_order
        # variation along H (holding w=0)
        comp_info = {}
        for axis_name, arr in (("row_axis", self.coords[:, :, 0, :]),
                               ("col_axis", self.coords[:, 0, :, :])):
            if arr.size == 0:
                continue
            d0 = np.ptp(arr[..., 0])
            d1 = np.ptp(arr[..., 1])
            if d0 > 0 and d1 == 0:
                comp_info[axis_name] = c0
            elif d1 > 0 and d0 == 0:
                comp_info[axis_name] = c1
            elif d0 > 0 and d1 > 0:
                comp_info[axis_name] = "mixed_or_non_axis_aligned"
            else:
                comp_info[axis_name] = "constant"
        out.update(comp_info)
        return out

    # -- basic properties ------------------------------------------------
    @property
    def frame_complete_valid(self):
        """[T,2] True when all active cells of the foot are valid."""
        if "frame_complete" not in self._cache:
            all_active_valid = np.all(self.V | ~self.active_b, axis=(2, 3))
            self._cache["frame_complete"] = all_active_valid
        return self._cache["frame_complete"]

    @property
    def active_cell_count(self):
        return self.active_mask.sum(axis=(1, 2)).astype(np.int64)

    @property
    def valid_cell_count(self):
        """[T,2] count of valid active cells per frame-foot."""
        return (self.V & self.active_b).sum(axis=(2, 3)).astype(np.int64)

    @property
    def any_valid_active(self):
        """[T,2] True when at least one active cell is valid at that frame."""
        return self.valid_cell_count > 0

    def _meta_common(self, extra=None):
        m = {
            "dataset": self.dataset,
            "instance_id": self.instance_id,
            "load_unit": self.load_unit,
            "raw_unit": self.raw_unit,
            "cell_area_unit": self.cell_area_unit,
            "coords_order": list(self.coords_order),
            "coords_unit": self.coords_unit,
            "time_reference": self.time_reference,
            "time_origin_abs": self.time_origin,
            "dt": self.dt,
            "N_native": self.T,
            "D_instance": self.D,
            "layout_shape": [self.H, self.W],
            "active_mask_source": self.extra_meta.get("active_mask_source"),
        }
        if extra:
            m.update(extra)
        return m

    def _get(self, key, fn):
        if key not in self._cache:
            self._cache[key] = fn()
        return self._cache[key]

    # -- spatial operators ----------------------------------------------
    def load_total(self):
        def _fn():
            anyv = self.any_valid_active
            nvc = self.valid_cell_count
            Fv = np.where(self.V, self.F, 0.0)
            s = Fv.sum(axis=(2, 3))
            val = np.where(anyv, s, np.nan)
            meta = self._meta_common({
                "definition": "L_l(t) = sum_i F_li(t) over valid active "
                              "cells at frame t",
                "support_rule": "valid active cells participate; missing "
                                "cells excluded, never zero-filled",
                "missing_not_zero_filled": True,
                "valid_cell_counts": nvc,
                "active_cell_count": self.active_cell_count,
                "complete_active_cell_support_required": False,
                "n_valid_frame_feet": int(anyv.sum()),
                "n_no_valid_active_cells_frame_feet": int((~anyv).sum()),
                "n_incomplete_frame_feet": int(
                    (anyv & (nvc < self.active_cell_count[None, :])).sum()),
                "n_total_frame_feet": int(anyv.size),
            })
            return _finalize(
                "spatial.load_total", val, anyv, unit=self.load_unit,
                meta=meta, reason="no_valid_active_cell_in_frame")
        return self._get("load_total", _fn)

    def contact_area(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.contact_area", None, None,
                    unit=f"{self.cell_area_unit}", status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            anyv = self.any_valid_active
            nvc = self.valid_cell_count
            area_clean = self._clean_area_field()
            # M is M & V; invalid cells contribute nothing and are never
            # treated as valid non-contact zeros.
            s = (self.M.astype(np.float64) * area_clean).sum(axis=(2, 3))
            val = np.where(anyv, s, np.nan)
            meta = self._meta_common({
                "definition": "A_l(t) = sum_i a_i M_li(t) over valid "
                              "active cells",
                "weight": "cell_area a_i from registered layout",
                "support_rule": "valid active cells participate; missing "
                                "cells excluded",
                "valid_cell_counts": nvc,
                "active_cell_count": self.active_cell_count,
                "complete_active_cell_support_required": False,
                "n_no_valid_active_cells_frame_feet": int((~anyv).sum()),
                "n_incomplete_frame_feet": int(
                    (anyv & (nvc < self.active_cell_count[None, :])).sum()),
            })
            return _finalize(
                "spatial.contact_area", val, anyv,
                unit=self.cell_area_unit, meta=meta,
                reason="no_valid_active_cell_in_frame")
        return self._get("contact_area", _fn)

    def load_nonsmoothness(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.load_nonsmoothness", None, None,
                    unit=self.load_unit, status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            anyv = self.any_valid_active
            Fv = self.F
            Mc = self.M & self.V
            n_contact = Mc.sum(axis=(2, 3)).astype(np.int64)
            sum_c = np.where(Mc, Fv, 0.0).sum(axis=(2, 3))
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_c = np.where(n_contact > 0,
                                  sum_c / np.maximum(n_contact, 1), np.nan)
            diff = np.where(Mc, Fv - mean_c[:, :, None, None], 0.0)
            ss = (diff * diff).sum(axis=(2, 3))
            with np.errstate(invalid="ignore", divide="ignore"):
                var = np.where(n_contact > 0,
                               ss / np.maximum(n_contact, 1), np.nan)
            std = np.sqrt(np.maximum(var, 0.0))
            valid = n_contact > 0
            val = np.where(valid, std, np.nan)
            no_contact = anyv & (n_contact == 0)
            no_valid = ~anyv
            meta = self._meta_common({
                "definition": "sigma_r(F) = Std_pop over valid cells with "
                              "M=1 (cell-equal weights)",
                "ddof": 0,
                "support": "valid contact cells only (M=1); other missing "
                           "cells do not invalidate defined contact support",
                "no_contact_state": "undefined (no valid contact cell)",
                "single_cell_state": "defined 0 with n_contact_cells=1",
                "n_contact_cells": n_contact,
                "n_contact_report": n_contact.tolist()
                if n_contact.size <= 64 else None,
                "n_no_contact_frame_feet": int(no_contact.sum()),
                "n_no_valid_active_cells_frame_feet": int(no_valid.sum()),
                "complete_active_cell_support_required": False,
                "undefined_reason": "no_valid_contact_support",
                "reason_counts": {
                    "no_contact_valid_support": int(no_contact.sum()),
                    "no_valid_active_cells": int(no_valid.sum()),
                },
                "n_single_contact_cell_frame_feet": int(
                    (valid & (n_contact == 1)).sum()),
            })
            return _finalize(
                "spatial.load_nonsmoothness", val, valid,
                unit=self.load_unit, meta=meta,
                reason="no_contact_or_no_valid_support")
        return self._get("load_nonsmoothness", _fn)

    def peak_load(self):
        def _fn():
            anyv = self.any_valid_active
            nvc = self.valid_cell_count
            Fv = np.where(self.V, self.F, -np.inf)
            pk = Fv.max(axis=(2, 3))
            val = np.where(anyv, pk, np.nan)
            meta = self._meta_common({
                "definition": "P_l(t) = max_i F_li(t) over valid active "
                              "cells",
                "support_rule": "valid active cells participate; missing "
                                "cells excluded",
                "valid_cell_counts": nvc,
                "active_cell_count": self.active_cell_count,
                "complete_active_cell_support_required": False,
                "n_no_valid_active_cells_frame_feet": int((~anyv).sum()),
                "n_incomplete_frame_feet": int(
                    (anyv & (nvc < self.active_cell_count[None, :])).sum()),
            })
            return _finalize(
                "spatial.peak_load", val, anyv, unit=self.load_unit,
                meta=meta, reason="no_valid_active_cell_in_frame")
        return self._get("peak_load", _fn)

    def _weighted_coord_moments(self, weights, denom, support_valid,
                                kind, object_id, unit, expansion=False):
        """Generic weighted centroid / expansion over active cells."""
        good = support_valid & (denom > self.cop_load_eps)
        denom_safe = np.where(good, denom, 1.0)
        q = np.where(good[:, :, None, None] &
                     self.active_b & self.V & np.isfinite(weights),
                     np.nan_to_num(weights, nan=0.0), 0.0)
        q = q / denom_safe[:, :, None, None]
        c = np.einsum("tfhw,fhwc->tfc", q, self.coords,
                      optimize=True)
        if not expansion:
            val = np.where(good[:, :, None], c, np.nan)
            meta = self._meta_common({
                "definition": f"{kind}",
                "coord_components": list(self.coords_order),
                "unit_coord": self.coords_unit,
                "denominator_eps": self.cop_load_eps,
                "support_rule": "weights over valid active cells only; "
                                "missing cells excluded, never zero-filled",
                "complete_active_cell_support_required": False,
                "valid_cell_counts": self.valid_cell_count,
                "zero_denominator_state": "undefined",
                "n_zero_denominator_frame_feet": int(
                    (support_valid & (denom <= self.cop_load_eps)).sum()),
                "n_no_valid_support_frame_feet": int(
                    (~support_valid).sum()),
                "n_defined_frame_feet": int(good.sum()),
            })
            return _finalize(
                object_id, val, good[:, :, None] & np.ones_like(
                    val, dtype=bool), unit=unit, meta=meta,
                reason="zero_denominator_or_incomplete_support")
        # coords [foot,H,W,2]; c [T,foot,2] -> diff [T,foot,H,W,2]
        diff = self.coords[None, :, :, :, :] - c[:, :, None, None, :]
        K00 = np.einsum("tfhw,tfhw,tfhw->tf", q, diff[..., 0], diff[..., 0],
                        optimize=True)
        K01 = np.einsum("tfhw,tfhw,tfhw->tf", q, diff[..., 0], diff[..., 1],
                        optimize=True)
        K11 = np.einsum("tfhw,tfhw,tfhw->tf", q, diff[..., 1], diff[..., 1],
                        optimize=True)
        K = np.stack([K00, K01, K11], axis=-1)
        val = np.where(good[:, :, None], K, np.nan)
        valid = good[:, :, None] & np.ones_like(val, dtype=bool)
        meta = self._meta_common({
            "definition": f"{kind}",
            "coord_components": list(self.coords_order),
            "matrix_component_order": list(self.coord_components),
            "matrix_shape": "symmetric [2,2] stored as 3 independent "
                            "components [c0c0, c0c1, c1c1]",
            "unit_coord_squared": f"{self.coords_unit}^2",
            "denominator_eps": self.cop_load_eps,
            "support_rule": "weights over valid active cells only; "
                            "missing cells excluded, never zero-filled",
            "complete_active_cell_support_required": False,
            "valid_cell_counts": self.valid_cell_count,
            "zero_denominator_state": "undefined",
            "n_zero_denominator_frame_feet": int(
                (support_valid & (denom <= self.cop_load_eps)).sum()),
            "n_no_valid_support_frame_feet": int((~support_valid).sum()),
            "n_defined_frame_feet": int(good.sum()),
        })
        # Both K and K_M are normalized (sum q = 1 / sum weights = 1)
        # central second moments, so their unit is coord_unit^2 regardless of
        # the load/area weighting used to form q.
        return _finalize(
            object_id, val, valid, unit=f"{self.coords_unit}^2", meta=meta,
            reason="zero_denominator_or_incomplete_support")

    def cop(self):
        def _fn():
            anyv = self.any_valid_active
            Fv = np.where(self.V & self.active_b, self.F, 0.0)
            denom = Fv.sum(axis=(2, 3))
            return self._weighted_coord_moments(
                Fv, denom, anyv,
                "c_l(t) = (sum_i r_i F_i)/(sum_i F_i)",
                "spatial.cop", self.coords_unit, expansion=False)
        return self._get("cop", _fn)

    def contact_center(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.contact_center", None, None,
                    unit=self.coords_unit,
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            anyv = self.any_valid_active
            area_clean = self._clean_area_field()
            weights = area_clean * self.M.astype(np.float64)
            denom = weights.sum(axis=(2, 3))
            return self._weighted_coord_moments(
                weights, denom, anyv,
                "c_M,l(t) = (sum_i r_i a_i M_i)/(sum_i a_i M_i)",
                "spatial.contact_center", self.coords_unit, expansion=False)
        return self._get("contact_center", _fn)

    def _clean_area_field(self):
        if "area_clean_field" not in self._cache:
            ca = self.cell_area_for_field
            if ca.ndim == 3 and ca.shape != self.F.shape:
                ca = np.broadcast_to(ca[None], self.F.shape)
            area = np.where(self.active_b, ca, 0.0)
            self._cache["area_clean_field"] = area
        return self._cache["area_clean_field"]

    def load_expansion(self):
        def _fn():
            anyv = self.any_valid_active
            Fv = np.where(self.V & self.active_b, self.F, 0.0)
            denom = Fv.sum(axis=(2, 3))
            return self._weighted_coord_moments(
                Fv, denom, anyv,
                "K_l(t) = sum_i F_i (r_i-c)(r_i-c)^T / sum_i F_i",
                "spatial.load_expansion", self.coords_unit, expansion=True)
        return self._get("load_expansion", _fn)

    def contact_expansion(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.contact_expansion", None, None,
                    unit=f"{self.coords_unit}^2",
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            anyv = self.any_valid_active
            weights = self._clean_area_field() * self.M.astype(np.float64)
            denom = weights.sum(axis=(2, 3))
            return self._weighted_coord_moments(
                weights, denom, anyv,
                "K_M,l(t) = sum_i a_i M_i (r_i-c_M)(r_i-c_M)^T / "
                "sum_i a_i M_i",
                "spatial.contact_expansion", self.coords_unit,
                expansion=True)
        return self._get("contact_expansion", _fn)

    def region_load(self):
        def _fn():
            R = self.region_masks.shape[0]
            vals = _nan_array((self.T, 2, R))
            valid = np.zeros((self.T, 2, R), dtype=bool)
            meta_regions = []
            for r in range(R):
                act = self.region_active_masks[r]  # [2,H,W]
                has_active = act.any(axis=(1, 2))  # [2]
                for f in range(2):
                    if not has_active[f]:
                        meta_regions.append({
                            "region": self.region_names[r], "foot": f,
                            "status": "no_active_cells"})
                        continue
                    in_region_valid = self.V[:, f] & act[f][None]
                    ok = np.any(in_region_valid, axis=(1, 2))
                    n_valid_region = in_region_valid.sum(axis=(1, 2))
                    Fv = np.where(in_region_valid, self.F[:, f], 0.0)
                    s = Fv.sum(axis=(1, 2))
                    vals[:, f, r] = np.where(ok, s, np.nan)
                    valid[:, f, r] = ok
                    meta_regions.append({
                        "region": self.region_names[r], "foot": f,
                        "n_active_cells": int(act[f].sum()),
                        "valid_cell_counts": n_valid_region,
                        "support_rule": "valid active cells inside region "
                                        "participate; missing excluded",
                    })
            meta = self._meta_common({
                "definition": "L_lr(t) = sum_{i in Omega_r} F_li(t) over "
                              "valid active cells in region",
                "region_names": list(self.region_names),
                "region_support": "valid active cells inside region "
                                  "participate; missing cells excluded, "
                                  "never zero-filled",
                "complete_region_support_required": False,
                "region_meta": meta_regions,
                "n_undefined_elements": int((~valid).sum()),
                "region_coverage": {
                    self.region_names[r]: {
                        "valid_fraction": float(valid[:, :, r].mean())
                        if valid[:, :, r].size else None}
                    for r in range(R)},
            })
            return _finalize(
                "spatial.region_load", vals, valid, unit=self.load_unit,
                meta=meta, reason="incomplete_region_or_global_support")
        return self._get("region_load", _fn)

    def region_contact_area(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.region_contact_area", None, None,
                    unit=self.cell_area_unit,
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            R = self.region_masks.shape[0]
            vals = _nan_array((self.T, 2, R))
            valid = np.zeros((self.T, 2, R), dtype=bool)
            area = self._clean_area_field()
            for r in range(R):
                act = self.region_active_masks[r]
                has_active = act.any(axis=(1, 2))
                for f in range(2):
                    if not has_active[f]:
                        continue
                    in_region_valid = self.V[:, f] & act[f][None]
                    ok = np.any(in_region_valid, axis=(1, 2))
                    w = np.where(in_region_valid, area[:, f], 0.0) * \
                        self.M[:, f].astype(np.float64)
                    s = w.sum(axis=(1, 2))
                    vals[:, f, r] = np.where(ok, s, np.nan)
                    valid[:, f, r] = ok
            meta = self._meta_common({
                "definition": "A_lr(t) = sum_{i in Omega_r} a_i M_li(t) "
                              "over valid active cells in region",
                "region_names": list(self.region_names),
                "region_support": "valid active cells inside region "
                                  "participate; missing cells excluded, "
                                  "never zero-filled",
                "complete_region_support_required": False,
                "weight": "cell_area",
            })
            return _finalize(
                "spatial.region_contact_area", vals, valid,
                unit=self.cell_area_unit, meta=meta,
                reason="incomplete_region_or_global_support")
        return self._get("region_contact_area", _fn)

    def grid_gradient_component(self, component):
        if component not in ("h", "w"):
            raise ValueError("grid gradient component must be 'h' or 'w'")
        object_id = ("spatial.grad_grid_row" if component == "h"
                     else "spatial.grad_grid_col")
        def _fn():
            shape = (self.T, 2, self.H, self.W)
            unit = f"{self.load_unit}/grid_cell"
            base_meta = self._meta_common({
                "gradient_scheme": "grid_gradient",
                "grid_spacing": GRADIENT_GRID_SPACING,
                "unit": unit,
                "component": "row_difference_d_h" if component == "h"
                             else "col_difference_d_w",
                "definition": (
                    "interior central difference (F(h+1,w)-F(h-1,w))/2; "
                    "boundary one-sided adjacent difference F(1)-F(0) "
                    "(first row/col) or F(H-1)-F(H-2) (last row/col); "
                    "grid spacing 1"
                    if component == "h" else
                    "interior central difference (F(h,w+1)-F(h,w-1))/2; "
                    "boundary one-sided adjacent difference F(1)-F(0) "
                    "(first row/col) or F(W-1)-F(W-2) (last row/col); "
                    "grid spacing 1"),
                "gradient_output_components": ["G_h", "G_w"],
                "grid_axis_coord_interpretation":
                    dict(self.grid_axis_coord_interpretation),
                "rows_cols_follow_original_tensor_layout": True,
                "valid_noncontact_zero_included": True,
                "missing_or_layout_out_not_zero_filled": True,
                "validity": "output position and all required stencil cells "
                            "must be valid; missing -> NaN/invalid",
            })
            if not self.grid_gradient_applicable:
                meta = dict(base_meta)
                meta.update({
                    "layout_exception": "layout_not_applicable",
                    "exception_reason": self.grid_gradient_exception_reason,
                    "computed": False,
                    "interpolation_or_adjacency_added": False,
                })
                return _finalize(
                    object_id, _nan_array(shape),
                    np.zeros(shape, dtype=bool), unit=unit, meta=meta,
                    status_override=STATUS_LAYOUT_NOT_APPLICABLE,
                    reason_override=self.grid_gradient_exception_reason)
            if (component == "h" and self.H < 2) or \
                    (component == "w" and self.W < 2):
                meta = dict(base_meta)
                meta.update({"layout_exception": "layout_not_applicable",
                             "exception_reason":
                                 "grid dimension < 2 along requested axis",
                             "computed": False})
                return _finalize(
                    object_id, _nan_array(shape),
                    np.zeros(shape, dtype=bool), unit=unit, meta=meta,
                    status_override=STATUS_LAYOUT_NOT_APPLICABLE,
                    reason_override="grid_axis_dimension_lt_2")
            good = self.V & self.active_b
            val = _nan_array(shape)
            valid = np.zeros(shape, dtype=bool)
            if component == "h":
                # boundary h=0
                req0 = good[:, :, 0, :] & good[:, :, 1, :]
                valid[:, :, 0, :] = req0
                val[:, :, 0, :] = self.F[:, :, 1, :] - self.F[:, :, 0, :]
                # boundary h=H-1
                req1 = good[:, :, self.H - 1, :] & \
                    good[:, :, self.H - 2, :]
                valid[:, :, self.H - 1, :] = req1
                val[:, :, self.H - 1, :] = (self.F[:, :, self.H - 1, :] -
                                             self.F[:, :, self.H - 2, :])
                if self.H > 2:
                    for h in range(1, self.H - 1):
                        req = good[:, :, h, :] & good[:, :, h - 1, :] & \
                            good[:, :, h + 1, :]
                        valid[:, :, h, :] = req
                        val[:, :, h, :] = (self.F[:, :, h + 1, :] -
                                           self.F[:, :, h - 1, :]) / 2.0
            else:
                req0 = good[:, :, :, 0] & good[:, :, :, 1]
                valid[:, :, :, 0] = req0
                val[:, :, :, 0] = self.F[:, :, :, 1] - self.F[:, :, :, 0]
                req1 = good[:, :, :, self.W - 1] & \
                    good[:, :, :, self.W - 2]
                valid[:, :, :, self.W - 1] = req1
                val[:, :, :, self.W - 1] = (
                    self.F[:, :, :, self.W - 1] -
                    self.F[:, :, :, self.W - 2])
                if self.W > 2:
                    for w in range(1, self.W - 1):
                        req = good[:, :, :, w] & good[:, :, :, w - 1] & \
                            good[:, :, :, w + 1]
                        valid[:, :, :, w] = req
                        val[:, :, :, w] = (self.F[:, :, :, w + 1] -
                                           self.F[:, :, :, w - 1]) / 2.0
            val = np.where(valid, val, np.nan)
            meta = dict(base_meta)
            meta.update({
                "n_valid_elements": int(valid.sum()),
                "n_invalid_elements": int((~valid).sum()),
                "invalid_stencil_or_missing_fraction": float(
                    (~valid).mean()),
            })
            return _finalize(
                object_id, val, valid, unit=unit, meta=meta,
                reason="missing_or_required_stencil_cell_invalid")
        return self._get(f"grad_{component}", _fn)

    # -- temporal operators ---------------------------------------------
    def time_reduce(self, result, op, *, object_id, unit=None, dt=None,
                    reason=None):
        """Apply time operator to an ObjectResult process along axis 0."""
        if result.value is None or result.valid is None:
            return _finalize(
                object_id, None, None, unit=unit or result.unit,
                status_override=STATUS_MISSING,
                reason_override=result.reason or "input_missing",
                meta=self._meta_common({"parent": result.object_id}))
        dtv = self.dt if dt is None else float(dt)
        if op == "mean":
            val, valid, meta = time_mean(result.value, result.valid, dt=dtv)
        elif op == "std":
            val, valid, meta = time_std(result.value, result.valid, dt=dtv)
        elif op == "max":
            val, valid, meta = time_max(result.value, result.valid, dt=dtv)
        elif op == "integral":
            val, valid, meta = time_integral(result.value, result.valid,
                                             dt=dtv)
        elif op == "diff":
            val, valid, meta, st, rsn = time_diff_forward(
                result.value, result.valid, dt=dtv)
            meta2 = self._meta_common({"parent": result.object_id, **meta})
            return _finalize(
                object_id, val, valid, unit=unit or f"{result.unit}*s^-1",
                meta=meta2, status_override=(
                    None if val is not None else st),
                reason_override=(reason or rsn))
        else:
            raise ValueError(f"unknown time operator {op!r}")
        meta = self._meta_common({"parent": result.object_id, **meta})
        if val is not None and valid is not None:
            # fill invalid with NaN
            val = np.where(valid, val, np.nan)
        return _finalize(object_id, val, valid, unit=unit or result.unit,
                         meta=meta, reason=reason or
                         "no_valid_observations_or_missing_support")

    # -- field temporal operators ---------------------------------------
    def field_mean(self):
        return self._get("field_mean", lambda: self._field_time_op(
            "mean", "time.field_mean", "field_mean",
            "Mean_t F over each cell's valid observations"))

    def field_std(self):
        return self._get("field_std", lambda: self._field_time_op(
            "std", "time.field_std", "field_std",
            "Std_t F (population ddof=0) over valid observations"))

    def field_max(self):
        return self._get("field_max", lambda: self._field_time_op(
            "max", "time.field_max", "field_max",
            "max_t F over valid observations"))

    def field_integral(self):
        return self._get("field_integral", lambda: self._field_time_op(
            "integral", "time.field_integral", "field_integral",
            "J = dt * sum_t F over valid observations"))

    def field_diff(self):
        return self._get("field_diff", lambda: self._field_time_op(
            "diff", "time.field_diff", "field_diff",
            "Delta_t F forward adjacent difference / dt"))

    def _field_time_op(self, op, object_id, key, definition):
        if op == "mean":
            val, valid, meta = time_mean(self.F, self.V, dt=self.dt)
            unit = self.load_unit
        elif op == "std":
            val, valid, meta = time_std(self.F, self.V, dt=self.dt)
            unit = self.load_unit
        elif op == "max":
            val, valid, meta = time_max(self.F, self.V, dt=self.dt)
            unit = self.load_unit
        elif op == "integral":
            val, valid, meta = time_integral(self.F, self.V, dt=self.dt)
            unit = f"{self.load_unit}*s"
        elif op == "diff":
            val, valid, meta, st, rsn = time_diff_forward(
                self.F, self.V, dt=self.dt)
            meta2 = self._meta_common({
                "definition": definition,
                "parent": "field.load",
                "time_axis": 0,
                "unit_note": f"{self.load_unit}/s",
                "not_valid_noncontact_zero": False,
                "missing_not_zero_filled": True,
                **meta})
            if val is not None:
                val = np.where(valid, val, np.nan)
            return _finalize(
                object_id, val, valid, unit=f"{self.load_unit}/s",
                meta=meta2, status_override=(
                    None if val is not None else st),
                reason_override=rsn)
        else:
            raise ValueError(op)
        meta2 = self._meta_common({
            "definition": definition,
            "parent": "field.load",
            "time_axis": 0,
            "missing_not_zero_filled": True,
            "valid_noncontact_zero_participates": True,
            **meta})
        # time_mean/max/integral return values with no NaN from valid mask;
        # ensure invalid = NaN
        val = np.where(valid, val, np.nan)
        return _finalize(
            object_id, val, valid, unit=unit, meta=meta2,
            reason="no_valid_observations_or_missing_support")

    def field_first_contact(self):
        return self._get("field_first_contact", lambda: self._contact_event(
            first=True))

    def field_last_contact(self):
        return self._get("field_last_contact", lambda: self._contact_event(
            first=False))

    def _contact_event(self, first=True):
        oid = ("time.field_first_contact" if first
               else "time.field_last_contact")
        if not self.M_supplied:
            return _finalize(
                oid, None, None, unit="s",
                status_override=STATUS_MISSING,
                reason_override="contact_mask_not_supplied",
                meta=self._meta_common())
        contact = self.M & self.V
        has = contact.any(axis=0)
        any_obs = self.V.any(axis=0) & self.active_mask
        if first:
            idx = np.argmax(contact, axis=0)
        else:
            idx = (self.T - 1 - np.argmax(contact[::-1], axis=0))
        val = np.where(has, idx.astype(np.float64) * self.dt, np.nan)
        no_contact = any_obs & ~has
        no_obs = self.active_mask & ~any_obs
        meta = self._meta_common({
            "definition": "first/last observed contact time per cell over "
                          "instance valid support",
            "time_origin": "instance_start_relative_0",
            "event_scope": "fixed_instance_first_or_last_observed_contact; "
                           "not single touchdown/liftoff boundary",
            "multi_event_policy": "keep instance observation",
            "no_contact_state": "undefined",
            "single_contact_event_definition": "per-foot maximal "
                "contiguous runs of valid contact state 1 in "
                "event.contact_intervals; missing/boundary endpoints are "
                "marked truncated, no smoothing/filling/merging",
            "n_no_contact_cells": int(no_contact.sum()),
            "n_no_valid_observation_cells": int(no_obs.sum()),
            "reason_counts": {
                "no_contact_valid_support": int(no_contact.sum()),
                "no_valid_observations": int(no_obs.sum()),
            },
            "undefined_reason": "no_contact_observed",
        })
        return _finalize(
            oid, val, has, unit="s", meta=meta,
            reason="no_contact_observed_or_missing_support")

    def mask_mean(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "time.contact_occupancy_ratio", None, None, unit="1",
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            good = self.V
            cnt_valid = good.sum(axis=0)
            cnt_contact = (self.M & good).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                rho = np.where(cnt_valid > 0,
                               cnt_contact / np.maximum(cnt_valid, 1),
                               np.nan)
            valid = (cnt_valid > 0) & self.active_mask
            val = np.where(valid, rho, np.nan)
            meta = self._meta_common({
                "definition": "rho = Mean_t M per cell over valid "
                              "observations",
                "valid_observation_counts": cnt_valid,
                "effective_support_seconds": cnt_valid.astype(
                    np.float64) * self.dt,
                "full_time_support_cell_count": int(
                    ((cnt_valid == self.T) & self.active_mask).sum()),
                "active_cell_count": int(self.active_mask.sum()),
                "n_no_valid_observation_cells": int(
                    (self.active_mask & (cnt_valid == 0)).sum()),
            })
            return _finalize(
                "time.contact_occupancy_ratio", val, valid, unit="1",
                meta=meta, reason="no_valid_observations")
        return self._get("mask_mean", _fn)

    def mask_integral(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "time.contact_cumulative_duration", None, None,
                    unit="s", status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            good = self.V
            cnt_valid = good.sum(axis=0)
            cnt_contact = (self.M & good).sum(axis=0)
            C = cnt_contact.astype(np.float64) * self.dt
            valid = (cnt_valid > 0) & self.active_mask
            val = np.where(valid, C, np.nan)
            meta = self._meta_common({
                "definition": "C = dt * sum_t M over valid observations",
                "dt": self.dt,
                "valid_observation_counts": cnt_valid,
                "effective_support_counts": cnt_valid,
                "effective_support_seconds": cnt_valid.astype(
                    np.float64) * self.dt,
                "full_time_support_cell_count": int(
                    ((cnt_valid == self.T) & self.active_mask).sum()),
                "active_cell_count": int(self.active_mask.sum()),
                "C_equals_Deff_times_rho": True,
            })
            return _finalize(
                "time.contact_cumulative_duration", val, valid, unit="s",
                meta=meta, reason="no_valid_observations")
        return self._get("mask_integral", _fn)

    def mask_std_time_derived(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "time.contact_mask_std_derived", None, None, unit="1",
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            rho_res = self.mask_mean()
            rho = rho_res.value
            with np.errstate(invalid="ignore"):
                std = np.sqrt(np.maximum(rho * (1.0 - rho), 0.0))
            valid = rho_res.valid.copy()
            val = np.where(valid, std, np.nan)
            meta = self._meta_common({
                "definition": "sigma_t(M) = sqrt(rho(1-rho))",
                "equivalence": "derived from binary mask mean with equal "
                               "time weights and population std ddof=0; "
                               "not a new independent representative object",
                "condition": "binary M, same valid time support, equal time "
                             "weights per cell, population std ddof=0",
                "ddof": 0,
                "rho_object": "time.contact_occupancy_ratio",
            })
            return _finalize(
                "time.contact_mask_std_derived", val, valid, unit="1",
                meta=meta, reason="no_valid_observations")
        return self._get("mask_std_time_derived", _fn)

    def mask_max_time_derived(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "time.contact_mask_max_derived", None, None, unit="1",
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            rho_res = self.mask_mean()
            valid = rho_res.valid.copy()
            with np.errstate(invalid="ignore"):
                ind = (np.nan_to_num(rho_res.value, nan=0.0) > 0).astype(
                    np.float64)
            val = np.where(valid, ind, np.nan)
            meta = self._meta_common({
                "definition": "max_t M = 1[rho > 0]",
                "equivalence": "derived from binary mask mean; not a new "
                               "independent representative object",
                "condition": "at least one valid observation, binary M",
            })
            return _finalize(
                "time.contact_mask_max_derived", val, valid, unit="1",
                meta=meta, reason="no_valid_observations")
        return self._get("mask_max_time_derived", _fn)

    def spatial_mask_std_derived(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.contact_mask_std_derived", None, None,
                    unit="1", status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            area = self._clean_area_field()
            anyv = self.any_valid_active
            # Same valid active-cell support for A of masks and A_grid of
            # the total area weights; missing cells are excluded.
            A_grid = np.where(self.V & self.active_b, area, 0.0).sum(
                axis=(2, 3))  # [T,2]
            A = self.contact_area().value
            valid = anyv & (A_grid > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                p = np.where(valid,
                             A / np.where(valid, A_grid, 1.0), np.nan)
                std = np.sqrt(np.maximum(p * (1.0 - p), 0.0))
            val = np.where(valid, std, np.nan)
            meta = self._meta_common({
                "definition": "sigma_{r,a}(M) = sqrt(p(1-p)), "
                              "p = A/A_grid over valid active cells",
                "weight": "positive cell_area weights shared by mean/std",
                "condition": "same valid active-cell support for mask mean "
                             "and total area weights per frame, positive "
                             "area weights, population std ddof=0; "
                             "unweighted cell std equals this only when "
                             "valid active cell areas are equal",
                "ddof": 0,
                "A_grid": A_grid,
                "n_zero_area_grid_frame_feet": int(
                    (valid & ~(A_grid > 0)).sum()),
                "derived_not_independent_representative": True,
            })
            return _finalize(
                "spatial.contact_mask_std_derived", val, valid, unit="1",
                meta=meta, reason="incomplete_or_zero_area_support")
        return self._get("spatial_mask_std_derived", _fn)

    def spatial_mask_max_derived(self):
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "spatial.contact_mask_max_derived", None, None,
                    unit="1", status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            anyv = self.any_valid_active
            A = self.contact_area().value
            with np.errstate(invalid="ignore"):
                ind = (np.nan_to_num(A, nan=0.0) > 0).astype(np.float64)
            val = np.where(anyv, ind, np.nan)
            meta = self._meta_common({
                "definition": "max_i M = 1[A > 0] over valid active cells",
                "derived_not_independent_representative": True,
                "condition": "at least one valid active cell in frame-foot",
            })
            return _finalize(
                "spatial.contact_mask_max_derived", val, anyv, unit="1",
                meta=meta, reason="no_valid_active_cell_in_frame")
        return self._get("spatial_mask_max_derived", _fn)

    # -- derived stage-1 special objects ---------------------------------
    def instance_duration(self):
        def _fn():
            val = np.asarray(self.D, dtype=np.float64)
            valid = np.asarray(True)
            meta = self._meta_common({
                "definition": "D = |I| = N_native * dt (half-open support)",
                "unit": "s",
                "support_convention": "t_i = i*dt, i=0..N-1; D=N*dt",
                "endpoint_difference_seconds": self.endpoint_span,
                "N_native": self.T,
                "dt": self.dt,
                "not_derivable_from_J_or_C_alone": True,
            })
            return _finalize("instance.duration_support", val, valid,
                             unit="s", meta=meta)
        return self._get("instance_duration", _fn)

    def field_mean_cop(self):
        """COP of the mean load map c(\\bar F), separate from mean COP."""
        def _fn():
            mean_res = self.field_mean()
            if mean_res.value is None:
                return _finalize(
                    "time.field_mean_cop", None, None,
                    unit=self.coords_unit, status_override=STATUS_MISSING,
                    reason_override="mean_field_unavailable",
                    meta=self._meta_common())
            Mv = mean_res.value  # [2,H,W]
            # Valid mean cells (cells with >=1 valid observation) form the
            # support; missing cells are excluded, not treated as zero.
            valid_mean_cell = mean_res.valid & self.active_mask
            any_mean = valid_mean_cell.any(axis=(1, 2))
            denom = np.where(valid_mean_cell,
                             np.nan_to_num(Mv, nan=0.0), 0.0).sum(axis=(1, 2))
            good = any_mean & (denom > self.cop_load_eps)
            denom_safe = np.where(good, denom, 1.0)
            q = np.where(
                (good[:, None, None] & valid_mean_cell),
                np.nan_to_num(Mv, nan=0.0), 0.0)
            q = q / denom_safe[:, None, None]
            c = np.einsum("fhw,fhwc->fc", q, self.coords, optimize=True)
            val = np.where(good[:, None] & np.ones((2, 2), dtype=bool),
                           c, np.nan)
            valid = good[:, None] & np.ones((2, 2), dtype=bool)
            meta = self._meta_common({
                "definition": "c(Fbar) = (sum_i r_i Fbar_i)/(sum_i Fbar_i); "
                              "COP of the mean field, not the time mean COP",
                "input": "time.field_mean",
                "coord_components": list(self.coords_order),
                "denominator_eps": self.cop_load_eps,
                "support_rule": "valid mean cells of active layout; "
                                "missing cells excluded",
                "n_zero_denominator_feet": int(
                    (any_mean & ~good).sum()),
                "n_no_valid_mean_feet": int((~any_mean).sum()),
                "distinct_from": "time.cop_mean (mean_t c(t))",
            })
            return _finalize(
                "time.field_mean_cop", val, valid, unit=self.coords_unit,
                meta=meta, reason="zero_denominator_or_no_valid_mean_support")
        return self._get("field_mean_cop", _fn)

    # -- bilateral operators --------------------------------------------
    def bilateral_objects(self):
        def _fn():
            Lres = self.load_total()
            L = Lres.value
            V = Lres.valid
            pair = ObjectResult(
                "bilateral.load_pair", L.copy() if L is not None else None,
                V.copy() if V is not None else None,
                status=Lres.status, reason=Lres.reason, unit=self.load_unit,
                meta=self._meta_common({
                    "definition": "(L_L(t), L_R(t)) existing per-foot total "
                                  "load pair",
                    "foot_order": ["left", "right"],
                    "shape": "[T,2]",
                }))
            if L is None:
                missing = _finalize(
                    "bilateral.load_sum", None, None,
                    unit=self.load_unit, status_override=STATUS_MISSING,
                    reason_override="load_total_unavailable",
                    meta=self._meta_common())
                return OrderedDict([
                    ("bilateral.load_pair", pair),
                    ("bilateral.load_sum", missing),
                    ("bilateral.load_diff", missing),
                    ("bilateral.load_asymmetry", missing)])
            both = V[:, 0] & V[:, 1]
            s = L[:, 0] + L[:, 1]
            d = L[:, 0] - L[:, 1]
            sum_val = np.where(both, s, np.nan)
            diff_val = np.where(both, d, np.nan)
            sum_res = _finalize(
                "bilateral.load_sum", sum_val, both, unit=self.load_unit,
                meta=self._meta_common({
                    "definition": "L_+ = L_L + L_R",
                    "requires_both_feet_valid": True,
                    "missing_foot_not_zero_filled": True,
                    "n_invalid_pair_frames": int((~both).sum()),
                }), reason="incomplete_pair_support")
            diff_res = _finalize(
                "bilateral.load_diff", diff_val, both, unit=self.load_unit,
                meta=self._meta_common({
                    "definition": "L_- = L_L - L_R",
                    "requires_both_feet_valid": True,
                    "missing_foot_not_zero_filled": True,
                    "n_invalid_pair_frames": int((~both).sum()),
                }), reason="incomplete_pair_support")
            zero = both & (s == 0)
            nonpos = both & (s <= 0)
            good_alpha = both & (s > 0)
            with np.errstate(invalid="ignore", divide="ignore"):
                alpha = np.where(good_alpha, d / np.where(good_alpha, s, 1.0),
                                 np.nan)
            alpha_res = _finalize(
                "bilateral.load_asymmetry", alpha, good_alpha, unit="1",
                meta=self._meta_common({
                    "definition": "alpha = (L_L-L_R)/(L_L+L_R) = L_-/L_+",
                    "condition": "both feet valid and L_+ > 0 per operator "
                                 "definition; zero/nonpositive total "
                                 "undefined",
                    "requires_both_feet_valid": True,
                    "n_zero_total_frames": int(zero.sum()),
                    "n_nonpositive_total_frames": int(nonpos.sum()),
                    "n_invalid_pair_frames": int((~both).sum()),
                    "reason_counts": {
                        "zero_total_load": int(zero.sum()),
                        "nonpositive_total_load": int(
                            (nonpos & ~zero).sum()),
                        "incomplete_pair_support": int((~both).sum()),
                    },
                    "undefined_reason": "nonpositive_or_zero_total_load",
                }), reason="zero_total_load_or_incomplete_pair_support")
            return OrderedDict([
                ("bilateral.load_pair", pair),
                ("bilateral.load_sum", sum_res),
                ("bilateral.load_diff", diff_res),
                ("bilateral.load_asymmetry", alpha_res)])
        return self._get("bilateral_objects", _fn)

    # -- convenience getters --------------------------------------------
    def grid_gradient(self):
        return OrderedDict([
            ("spatial.grad_grid_row", self.grid_gradient_component("h")),
            ("spatial.grad_grid_col", self.grid_gradient_component("w")),
        ])

    def result(self, object_id):
        """Compute a named stage-1 object (implemented subset)."""
        mapping = {
            "spatial.load_total": self.load_total,
            "spatial.contact_area": self.contact_area,
            "spatial.load_nonsmoothness": self.load_nonsmoothness,
            "spatial.peak_load": self.peak_load,
            "spatial.cop": self.cop,
            "spatial.contact_center": self.contact_center,
            "spatial.load_expansion": self.load_expansion,
            "spatial.contact_expansion": self.contact_expansion,
            "spatial.grad_grid_row": lambda: self.grid_gradient_component("h"),
            "spatial.grad_grid_col": lambda: self.grid_gradient_component("w"),
            "spatial.region_load": self.region_load,
            "spatial.region_contact_area": self.region_contact_area,
            "time.field_mean": self.field_mean,
            "time.field_std": self.field_std,
            "time.field_max": self.field_max,
            "time.field_integral": self.field_integral,
            "time.field_diff": self.field_diff,
            "time.field_first_contact": self.field_first_contact,
            "time.field_last_contact": self.field_last_contact,
            "time.contact_occupancy_ratio": self.mask_mean,
            "time.contact_cumulative_duration": self.mask_integral,
            "time.contact_mask_std_derived": self.mask_std_time_derived,
            "time.contact_mask_max_derived": self.mask_max_time_derived,
            "spatial.contact_mask_std_derived": self.spatial_mask_std_derived,
            "spatial.contact_mask_max_derived": self.spatial_mask_max_derived,
            "instance.duration_support": self.instance_duration,
            "time.field_mean_cop": self.field_mean_cop,
            "event.foot_contact_state": self.foot_contact_state,
            "event.contact_intervals": self.contact_intervals,
        }
        if object_id in mapping:
            return mapping[object_id]()
        # bilateral
        b = self.bilateral_objects()
        if object_id in b:
            return b[object_id]
        # temporal reductions of load total / cop
        specs = {
            "time.load_total_mean": ("spatial.load_total", "mean",
                                     "time.load_total_mean", self.load_unit),
            "time.load_total_std": ("spatial.load_total", "std",
                                    "time.load_total_std", self.load_unit),
            "time.load_total_max": ("spatial.load_total", "max",
                                    "time.load_total_max", self.load_unit),
            "time.load_total_integral": ("spatial.load_total", "integral",
                                         "time.load_total_integral",
                                         f"{self.load_unit}*s"),
            "time.load_total_diff": ("spatial.load_total", "diff",
                                     "time.load_total_diff",
                                     f"{self.load_unit}/s"),
            "time.cop_mean": ("spatial.cop", "mean", "time.cop_mean",
                              self.coords_unit),
            "time.cop_std": ("spatial.cop", "std", "time.cop_std",
                             self.coords_unit),
            "time.cop_diff": ("spatial.cop", "diff", "time.cop_diff",
                              f"{self.coords_unit}/s"),
            "time.global_peak": ("spatial.peak_load", "max",
                                 "time.global_peak", self.load_unit),
        }
        if object_id in specs:
            parent_id, op, oid, unit = specs[object_id]
            parent = self.result(parent_id)
            return self.time_reduce(parent, op, object_id=oid, unit=unit)
        raise KeyError(f"unknown stage-1 object {object_id!r}")


    # -- contact interval base objects (left/right independent) --------
    def foot_contact_state(self):
        """Per-foot contact state sequence m_l(t) with explicit missing code.

        Each foot is handled independently: any valid active cell with M=1
        makes the foot state contact (1).  If no valid cell contacts but at
        least one active cell is invalid/missing, the foot contact state is
        unknown (missing, stored NaN / valid=False).  Only when all active
        cells are valid and none contact is the state a valid non-contact 0.
        Missing is neither 1 nor valid 0; no smoothing/filling is applied.
        """
        def _fn():
            if not self.M_supplied:
                return _finalize(
                    "event.foot_contact_state", None, None, unit="state_code",
                    status_override=STATUS_MISSING,
                    reason_override="contact_mask_not_supplied",
                    meta=self._meta_common())
            T = self.T
            state = np.full((T, 2), -1, dtype=np.int8)  # -1 missing
            any_valid_contact = np.zeros((T, 2), dtype=bool)
            all_active_valid = self.frame_complete_valid
            some_active_valid = np.any(self.V & self.active_b, axis=(2, 3))
            has_active = self.active_cell_count > 0
            contact_cells = (self.M & self.V & self.active_b).any(axis=(2, 3))
            for f in range(2):
                if not has_active[f]:
                    state[:, f] = -1
                    continue
                any_valid_contact[:, f] = contact_cells[:, f]
                # state 1: any valid cell contact (even if other cells missing)
                state[:, f] = np.where(
                    contact_cells[:, f], 1,
                    np.where(all_active_valid[:, f], 0, -1)).astype(np.int8)
            # codes: value 1/0, NaN for state -1 (unknown)
            val = np.where(state == 1, 1.0,
                           np.where(state == 0, 0.0, np.nan))
            valid = state != -1
            per_foot = {}
            for f, name in enumerate(("left", "right")):
                st = state[:, f]
                per_foot[name] = {
                    "n_frames": int(T),
                    "n_contact_frames": int((st == 1).sum()),
                    "n_valid_noncontact_frames": int((st == 0).sum()),
                    "n_missing_frames": int((st == -1).sum()),
                    "has_any_known_state": bool((st != -1).any()),
                    "has_any_contact": bool((st == 1).any()),
                }
            meta = self._meta_common({
                "definition": "m_l(t)=1[exists valid active cell i with "
                              "M_li(t)=1]; 0 only if all active cells valid "
                              "and none contact; missing if no valid "
                              "contact and some active cell invalid",
                "handling": "left/right processed independently; missing "
                            "neither 1 nor valid 0; no smoothing/filling",
                "state_codes": {"1": "valid_contact",
                                "0": "valid_noncontact_unknown_no"},
                "missing_value": "NaN with valid=False",
                "per_foot": per_foot,
                "state_codes_array": state,
            })
            any_known = bool(valid.any())
            return _finalize(
                "event.foot_contact_state", val, valid, unit="state_code",
                meta=meta,
                status_override=None if any_known else STATUS_UNDEFINED,
                reason_override=None if any_known else
                "no_valid_foot_state_observations")
        return self._get("foot_contact_state", _fn)

    def contact_intervals(self):
        """Per-foot maximal contiguous contact intervals.

        State sequence per foot uses ``foot_contact_state``.  Each maximal
        contiguous run of 1 is one interval; valid 0 separates intervals;
        missing states separate intervals and are never bridged or filled.
        An interval touching a missing frame or the recording boundary is
        marked ``truncated`` with distinct endpoint reasons
        (``missing_observation`` vs ``recording_boundary``).  Observed
        contact duration is ``n_contact_frames * dt``.
        """
        def _fn():
            st_res = self.foot_contact_state()
            if st_res.value is None:
                return _finalize(
                    "event.contact_intervals", None, None,
                    unit="interval_table",
                    status_override=STATUS_MISSING,
                    reason_override=st_res.reason or "foot_state_unavailable",
                    meta=self._meta_common())
            codes = st_res.meta.get("state_codes_array")
            if codes is None:
                codes = np.where(
                    np.isnan(st_res.value), -1,
                    np.where(st_res.value > 0.5, 1, 0)).astype(np.int8)
            T = self.T
            intervals = []
            per_foot_summary = {}
            for f, foot_name in enumerate(("left", "right")):
                st = codes[:, f]
                i = 0
                foot_intervals = []
                while i < T:
                    if st[i] != 1:
                        i += 1
                        continue
                    s = i
                    while i + 1 < T and st[i + 1] == 1:
                        i += 1
                    e = i
                    # endpoint classification
                    if s == 0:
                        start_endpoint = "recording_boundary"
                    elif st[s - 1] == -1:
                        start_endpoint = "missing_observation"
                    else:
                        start_endpoint = "valid_noncontact_0"
                    if e == T - 1:
                        end_endpoint = "recording_boundary"
                    elif st[e + 1] == -1:
                        end_endpoint = "missing_observation"
                    else:
                        end_endpoint = "valid_noncontact_0"
                    trunc_start = start_endpoint in (
                        "recording_boundary", "missing_observation")
                    trunc_end = end_endpoint in (
                        "recording_boundary", "missing_observation")
                    n_frames = int(e - s + 1)
                    iv = {
                        "foot_index": int(f),
                        "foot": foot_name,
                        "start_frame": int(s),
                        "end_frame": int(e),
                        "start_time": float(s * self.dt),
                        "end_time": float(e * self.dt),
                        "n_contact_frames": n_frames,
                        "observed_duration_seconds": float(
                            n_frames * self.dt),
                        "observed_span_seconds": float((e - s) * self.dt),
                        "truncated": bool(trunc_start or trunc_end),
                        "truncated_start": bool(trunc_start),
                        "truncated_end": bool(trunc_end),
                        "start_endpoint": start_endpoint,
                        "end_endpoint": end_endpoint,
                        "start_truncated_reason": (
                            start_endpoint if trunc_start else None),
                        "end_truncated_reason": (
                            end_endpoint if trunc_end else None),
                        "preceding_state": (
                            "recording_boundary" if s == 0 else
                            ("missing" if st[s - 1] == -1 else "0")),
                        "succeeding_state": (
                            "recording_boundary" if e == T - 1 else
                            ("missing" if st[e + 1] == -1 else "0")),
                    }
                    foot_intervals.append(iv)
                    intervals.append(iv)
                    i += 1
                per_foot_summary[foot_name] = {
                    "n_intervals": len(foot_intervals),
                    "n_contact_frames_total": int(
                        sum(x["n_contact_frames"] for x in foot_intervals)),
                    "n_truncated_intervals": int(
                        sum(1 for x in foot_intervals if x["truncated"])),
                    "has_any_known_state": bool((st != -1).any()),
                    "all_zero_valid_noncontact": bool(
                        (st == 0).any() and not (st == 1).any()),
                    "all_missing": bool((st == -1).all()),
                }
            # table columns: foot_index, start_frame, end_frame,
            # n_contact_frames, start_time, end_time, observed_duration
            if intervals:
                table = np.asarray([
                    [x["foot_index"], x["start_frame"], x["end_frame"],
                     x["n_contact_frames"], x["start_time"], x["end_time"],
                     x["observed_duration_seconds"]]
                    for x in intervals], dtype=np.float64)
            else:
                table = np.zeros((0, 7), dtype=np.float64)
            valid = np.ones(table.shape, dtype=bool)
            any_known = bool((codes != -1).any())
            n_trunc = int(sum(1 for x in intervals if x["truncated"]))
            meta = self._meta_common({
                "definition": "maximal contiguous runs of foot_contact_state "
                              "== 1 per foot; 0 separates; missing separates "
                              "and is never filled/bridged/merged/smoothed",
                "algorithm": "single pass per foot; any missing frame ends "
                             "a contact run and marks adjacent interval "
                             "truncated with reason missing_observation",
                "time_weight": "observed duration = n_contact_frames * dt "
                               "(uniform native sampling dt)",
                "no_smoothing_no_short_gap_fill_no_merging": True,
                "no_cross_missing_merging": True,
                "truncation": {
                    "recording_boundary": "interval touches first/last "
                                          "recording frame; continuation "
                                          "outside instance unknown",
                    "missing_observation": "adjacent frame has unknown "
                                           "contact state (missing); not "
                                           "filled as 0 or 1",
                    "still_keep_observed_part": True,
                },
                "table_columns": [
                    "foot_index", "start_frame", "end_frame",
                    "n_contact_frames", "start_time", "end_time",
                    "observed_duration_seconds"],
                "intervals": intervals,
                "per_foot": per_foot_summary,
                "n_intervals": len(intervals),
                "n_truncated_intervals": n_trunc,
                "single_frame_intervals_supported": True,
                "no_interval_state": "valid empty list (n_intervals=0) when "
                                     "foot valid noncontact all frames; "
                                     "missing state remains unknown",
                "foot_contact_state_object": "event.foot_contact_state",
            })
            if intervals:
                status = STATUS_DEFINED
                reason = None
            elif any_known:
                status = STATUS_DEFINED
                reason = None
            else:
                status = STATUS_UNDEFINED
                reason = "no_valid_foot_state_observations"
            return _finalize(
                "event.contact_intervals", table, valid,
                unit="interval_table", meta=meta,
                status_override=status, reason_override=reason)
        return self._get("contact_intervals", _fn)


# ---------------------------------------------------------------------------
# Standalone masks / helper functions
# ---------------------------------------------------------------------------
def compute_weighted_mask_spatial_std(M, area, active_mask=None):
    """Area-weighted population spatial std of binary mask per frame.

    ``M``/``area`` shapes [T,2,H,W].  Caller supplies area weights already
    restricted to the desired valid active-cell support; frames with
    positive A_grid are defined.  Returns (std, p, valid, meta).
    """
    M = np.asarray(M, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    if active_mask is not None:
        am = np.asarray(active_mask, dtype=bool)[None]
        area = np.where(am, area, 0.0)
        M = np.where(am, M, 0.0)
    w = area
    A_grid = w.sum(axis=(2, 3))
    A = (w * M).sum(axis=(2, 3))
    valid = A_grid > 0
    p = np.where(valid, A / np.where(valid, A_grid, 1.0), np.nan)
    std = np.sqrt(np.maximum(p * (1.0 - p), 0.0))
    meta = {"ddof": 0, "weights": "area", "A_grid": A_grid, "p": p}
    return std, p, valid, meta


def check_stage1_equivalence_conditions(ctx: AxisFieldContext):
    """Report conditions for equivalence relations without forcing merge."""
    V = ctx.V
    active = ctx.active_b
    # Equal valid time support per cell within a foot: per active cell valid
    # mask identical across cells.
    common_time_support = {}
    for f, name in enumerate(("L", "R")):
        cells = V[:, f][:, ctx.active_mask[f]]  # [T, n_active]
        if cells.shape[1] == 0:
            common_time_support[name] = {
                "condition_met": False, "reason": "no_active_cells"}
            continue
        same = bool(np.all(cells == cells[:, :1]))
        common_time_support[name] = {
            "condition_met": same,
            "n_active_cells": int(cells.shape[1]),
            "n_common_valid_frames": int(cells[:, 0].sum()),
            "n_frames_all_active_valid": int(
                np.all(cells, axis=1).sum()),
            "reason": None if same else "per_cell_valid_time_masks_differ",
        }
    # Common active time frames (all active cells valid per frame per foot)
    complete = ctx.frame_complete_valid
    return {
        "common_time_support_per_foot": common_time_support,
        "complete_active_frame_support": {
            "n_complete_frame_feet": int(complete.sum()),
            "n_total_frame_feet": int(complete.size),
            "condition_all_active_cells_all_frames": bool(complete.all()),
        },
        "mask_is_binary": True,
        "population_std_ddof": 0,
        "positive_cell_area": bool(
            np.all(ctx.cell_area_for_field[ctx.active_b] > 0)
            if ctx.active_b.any() else False),
    }
