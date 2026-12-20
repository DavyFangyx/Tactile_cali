"""Complete-sequence static quasi-static reference extraction and checked mapping.

This module implements the frozen user-decided criterion on the complete-sequence
HAR native timeline (task version ``full_sequence_har.v2``):

* candidate fragment ``J`` of 1.0 s, pre/post check margins 0.25 s, scan step
  0.25 s;
* whole dual-foot field first- and second-order temporal differences (RMS
  velocity and RMS acceleration relative to ``cellmean_J = s_J/(2*H*W)`` per
  second / per second squared) must simultaneously satisfy the middle
  thresholds;
* spatial redistribution guards: maximum left-right asymmetry rate and maximum
  COP speed must satisfy the frozen guard thresholds;
* validity: segment and check-range valid fractions >= 0.95 and total amplitude
  ``s = sum B > 0``; for TactileSelfAction the input validity mask must be the
  strict gap mask (>0.15 s interpolated spans invalid), not the legacy
  protocol-only mask;
* selection score: minimax normalized threshold ratio over all four metrics,
  ``score = max(m_i / threshold_i)``; qualified candidates have all ratios
  <= 1 and positive score; select minimum score with deterministic tie-break
  ``(score, frame_start, frame_end, dataset, recording_id, instance_id)``;
* missing candidates stay ``missing_reference`` (no loose/permissive downgrade,
  no borrowing across subject/wear, no zero fill).

Reference objects store the dual-foot field ``B``, shared scalar ``s``,
source/protocol metadata and segment/check-range support.  References are bound
strictly by ``(subject, wear_condition)`` and mapped to complete-sequence
instances with a new checked-mapping schema that records task version, task
card hash, dependency hashes, instance row identity/order, overlap status,
independence status and missing reason.

No hidden numeric defaults are invented: all numeric selection values come
from the frozen config JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict

import numpy as np

from domainbed import tactile_sequence_specs as SPECS

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PROJECT_ROOT = os.path.abspath(os.path.join(MODULE_DIR, "..", ".."))
DEFAULT_CONFIG_PATH = os.path.join(
    MODULE_DIR, "configs", "tactile_sequence_static_reference.json")

CONFIG_SCHEMA = "tactile_sequence_static_reference_config/v1"
REFERENCE_BUNDLE_SCHEMA = "tactile_sequence_reference_bundle/v1"
CHECKED_MAPPING_SCHEMA = "tactile_sequence_checked_reference_mapping/v1"
CHECKED_MAPPING_VERSION = 1
CHECKED_MAPPING_STATUS = "checked_sequence_reference_mapping"
DEPENDENCY_SCHEMA_VERSION = 1

REFERENCE_PROTOCOL_IN_SAMPLE = "in_sample_control"
REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC = (
    "independent_recording_diagnostic_semantics_unverified")
REFERENCE_PROTOCOL_INDEPENDENT_FORMAL = "independent_static_reference"
REFERENCE_PROTOCOL_DIAGNOSTIC_ONLY = "not_generated_diagnostic_only"

SETTING_DIRECT_LOSO = "direct_loso_no_target_reference"
SETTING_WITH_TARGET_REFERENCE = "cross_subject_with_static_reference"

REQUIRED_THRESHOLD_KEYS = (
    "v_rms_rel_cell_per_s",
    "a_rms_rel_cell_per_s2",
    "lr_asym_rate_max_per_s",
    "cop_speed_max_diag_per_s",
)

REFERENCE_ARRAY_KEYS = {
    "B", "V_B", "F_over_s", "q_B", "s_l", "s_l_valid", "c_B", "K_B",
}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _as_jsonable(o):
    if isinstance(o, dict):
        return {str(k): _as_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_as_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float):
        return None if not np.isfinite(o) else o
    if isinstance(o, np.ndarray):
        return _as_jsonable(o.tolist())
    return o


def _json_default(o):
    out = _as_jsonable(o)
    if isinstance(o, (np.integer, np.floating, np.bool_, np.ndarray)):
        return out
    raise TypeError(type(o))


def _stable_json_hash(obj) -> str:
    blob = json.dumps(_as_jsonable(obj), sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _clean_token(v):
    if v is None:
        return None
    if isinstance(v, bytes):
        v = v.decode("utf-8", errors="replace")
    if isinstance(v, np.ndarray) and v.ndim == 0:
        v = v.item()
    s = str(v).strip()
    if s == "" or s.lower() in ("none", "null", "nan"):
        return None
    return s


def normalize_wear_condition(v):
    return _clean_token(v)


def normalize_subject(v):
    return _clean_token(v)


def binding_key_of(subject, wear_condition):
    s = normalize_subject(subject)
    w = normalize_wear_condition(wear_condition)
    if s is None:
        return None
    return f"{s}|{w if w is not None else ''}"


# ---------------------------------------------------------------------------
# Frozen configuration
# ---------------------------------------------------------------------------
def load_config(path: str | None = None) -> dict:
    path = path or DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict, check_task_version: bool = True) -> bool:
    if not isinstance(cfg, dict):
        raise TypeError("config must be a dict")
    if cfg.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"config schema must be {CONFIG_SCHEMA!r}, got "
                         f"{cfg.get('schema')!r}")
    if check_task_version:
        if cfg.get("task_version") != SPECS.TASK_VERSION:
            raise ValueError(
                f"config task_version {cfg.get('task_version')!r} != "
                f"{SPECS.TASK_VERSION!r}")
    sel = cfg.get("selection")
    if not isinstance(sel, dict):
        raise ValueError("config missing selection block")
    if sel.get("scheme") != "middle":
        raise ValueError("Frozen config must use scheme='middle' (no "
                         "loose/permissive fallback)")
    for k in ("candidate_duration_sec", "pre_check_sec", "post_check_sec",
              "step_sec", "min_valid_fraction"):
        if k not in sel or sel[k] is None:
            raise ValueError(f"config selection.{k} must be explicit")
    for k in ("candidate_duration_sec", "step_sec"):
        if float(sel[k]) <= 0:
            raise ValueError(f"selection.{k} must be > 0")
    for k in ("pre_check_sec", "post_check_sec"):
        if float(sel[k]) < 0:
            raise ValueError(f"selection.{k} must be >= 0")
    if not (0.0 <= float(sel["min_valid_fraction"]) <= 1.0):
        raise ValueError("selection.min_valid_fraction must be in [0,1]")
    if sel.get("require_positive_s") is not True:
        raise ValueError("Frozen selection.require_positive_s must be true")
    if sel.get("require_all_cells_valid") is not False:
        raise ValueError("Frozen selection.require_all_cells_valid must be "
                         "false (no extra hidden protection metric)")
    thresholds = sel.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ValueError("selection.thresholds must be explicit")
    for ds, th in thresholds.items():
        if not isinstance(th, dict):
            raise ValueError(f"thresholds[{ds}] must be dict")
        for k in REQUIRED_THRESHOLD_KEYS:
            if k not in th or th[k] is None:
                raise ValueError(f"thresholds[{ds}] missing {k}")
            if not np.isfinite(float(th[k])) or float(th[k]) <= 0:
                raise ValueError(f"thresholds[{ds}][{k}] must be finite > 0")
    scoring = sel.get("scoring") or {}
    if scoring.get("name") != "minimax_normalized_threshold_ratio":
        raise ValueError("selection.scoring.name must be "
                         "'minimax_normalized_threshold_ratio'")
    if not scoring.get("formula") or not scoring.get("tie_break"):
        raise ValueError("selection.scoring must explicitly document formula "
                         "and tie_break")
    if "dataset_scopes" not in cfg or not isinstance(cfg["dataset_scopes"], dict):
        raise ValueError("config missing dataset_scopes")
    return True


def thresholds_for_dataset(cfg: dict, dataset: str) -> dict:
    sel = cfg["selection"]
    th = sel["thresholds"].get(dataset)
    if th is None:
        raise KeyError(f"No frozen thresholds for dataset {dataset!r}")
    out = {}
    for k in REQUIRED_THRESHOLD_KEYS:
        out[k] = float(th[k])
    return out


def config_sha256(cfg: dict) -> str:
    return _stable_json_hash({k: v for k, v in cfg.items()
                              if k not in ("config_sha256",)})


def verify_config_thresholds_against_source(cfg: dict,
                                            project_root: str) -> dict:
    """Cross-check frozen thresholds against criteria_options.json exact values."""
    p = os.path.join(project_root,
                     "experiments/static_reference_analysis_sequence/outputs/"
                     "criteria_options.json")
    if not os.path.exists(p):
        return {"checked": False, "reason": "criteria_options.json not found"}
    with open(p, encoding="utf-8") as f:
        src = json.load(f)
    prov = cfg.get("threshold_provenance") or {}
    opt_name = prov.get("source_option_name",
                        "rms_middle_plus_redistribution_guard")
    opt = None
    for o in src.get("options", []):
        if o.get("name") == opt_name:
            opt = o
            break
    if opt is None:
        raise ValueError(f"Option {opt_name!r} not found in {p}")
    sel = cfg["selection"]
    if opt.get("level") != sel.get("scheme"):
        raise ValueError("Config scheme disagrees with source option level")
    for ds, th in sel["thresholds"].items():
        src_th = opt.get("thresholds", {}).get(ds)
        if src_th is None:
            raise ValueError(f"Source option missing thresholds for {ds}")
        for k in REQUIRED_THRESHOLD_KEYS:
            if k not in src_th:
                raise ValueError(f"Source option missing {ds}/{k}")
            if float(src_th[k]) != float(th[k]):
                raise ValueError(
                    f"Config threshold {ds}/{k}={th[k]} differs from source "
                    f"exact value {src_th[k]}; refusing silently altered "
                    "thresholds")
    source_hashes = {}
    for item in prov.get("source_files", []):
        fp = os.path.join(project_root, item["path"])
        if os.path.exists(fp) and item.get("sha256"):
            got = sha256_file(fp)
            if got != item["sha256"]:
                raise ValueError(f"Threshold provenance file hash mismatch for "
                                 f"{item['path']}: {got} != {item['sha256']}")
            source_hashes[item["path"]] = got
    return {
        "checked": True,
        "source_option_name": opt_name,
        "source_file": p,
        "source_file_sha256": sha256_file(p),
        "exact_values_matched": True,
        "source_hashes_verified": source_hashes,
    }


# ---------------------------------------------------------------------------
# Sensor geometry / candidate metric computation
# ---------------------------------------------------------------------------
def foot_spans_from_coords(coords, fallback: float = 1.411) -> np.ndarray:
    c = np.asarray(coords, dtype=np.float64)
    if c.ndim != 4 or c.shape[0] != 2 or c.shape[-1] != 2:
        raise ValueError(f"coords must have shape [2,H,W,2], got {c.shape}")
    spans = np.zeros(2, dtype=np.float64)
    for f in range(2):
        flat = c[f].reshape(-1, 2)
        spans[f] = float(np.linalg.norm(flat.max(axis=0) - flat.min(axis=0)))
        if spans[f] <= 0:
            spans[f] = float(fallback)
    return spans


def _abs_stats(vals, need_full=True):
    if vals.size == 0:
        return {k: float("nan") for k in ("max", "p50", "p95", "p99", "rms",
                                         "mean")}
    v = np.asarray(vals, dtype=np.float64).ravel()
    return {
        "max": float(np.max(v)),
        "p50": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "rms": float(np.sqrt(np.mean(v * v))),
        "mean": float(np.mean(v)),
    }


def _check_validity_fractions(Vc, start, end, c0, c1):
    M = c1 - c0
    j0 = max(0, min(M, int(start - c0)))
    j1 = max(0, min(M, int(end - c0)))
    if j1 <= j0:
        return 0.0, 0.0, j0, j1
    seg_vf = float(Vc[j0:j1].mean()) if Vc[j0:j1].size else 0.0
    chk_vf = float(Vc.mean()) if Vc.size else 0.0
    return seg_vf, chk_vf, j0, j1


def compute_candidate_metrics(F, V, hz, coords, foot_spans,
                              start, end, check_start, check_end) -> dict:
    """Compute frozen whole-field + spatial-guard metrics for one fragment."""
    F = np.asarray(F)
    V = np.asarray(V, dtype=bool)
    if F.ndim != 4 or F.shape[1] != 2 or V.shape != F.shape:
        raise ValueError(
            f"F/V must be [T,2,H,W] matching shapes, got {F.shape}/{V.shape}")
    hz = float(hz)
    if hz <= 0 or not np.isfinite(hz):
        raise ValueError("hz must be finite > 0")
    dt = 1.0 / hz
    coords = np.asarray(coords, dtype=np.float64)
    foot_spans = np.asarray(foot_spans, dtype=np.float64)
    H, W = F.shape[2], F.shape[3]
    Nh = H * W
    N = 2 * Nh
    if coords.shape != (2, H, W, 2):
        raise ValueError(f"coords shape {coords.shape} != {(2, H, W, 2)}")
    if foot_spans.shape != (2,):
        raise ValueError(f"foot_spans shape {foot_spans.shape} != (2,)")
    c0, c1 = int(check_start), int(check_end)
    start, end = int(start), int(end)
    T = int(F.shape[0])
    if c1 <= c0 or c1 > T or c0 < 0 or end <= start or start < 0 or end > T:
        return _invalid_candidate_metrics(start, end, c0, c1, hz)
    Fc = np.asarray(F[c0:c1], dtype=np.float64)
    Vc = np.asarray(V[c0:c1], dtype=bool)
    M = c1 - c0
    seg_vf, chk_vf, j0, j1 = _check_validity_fractions(Vc, start, end, c0, c1)
    out = {
        "frame_start": start,
        "frame_end": end,
        "check_frame_start": c0,
        "check_frame_end": c1,
        "time_start_s": float(start * dt),
        "time_end_s": float(end * dt),
        "check_time_start_s": float(c0 * dt),
        "check_time_end_s": float(c1 * dt),
        "duration_s": float((end - start) * dt),
        "pre_check_actual_s": float(max(0, start - c0) * dt),
        "post_check_actual_s": float(max(0, c1 - end) * dt),
        "check_clipped_start": bool(c0 == 0 and start > 0),
        "check_clipped_end": bool(c1 == T and end < T),
        "seg_valid_fraction": float(seg_vf),
        "check_valid_fraction": float(chk_vf),
        "s": float("nan"),
        "cellmean": float("nan"),
        "s_left": float("nan"),
        "s_right": float("nan"),
        "n_valid_obs_J": int(Vc[j0:j1].sum()) if j1 > j0 else 0,
        "n_invalid_obs_J": int((~Vc[j0:j1]).sum()) if j1 > j0 else 0,
        "n_valid_obs_C": int(Vc.sum()),
        "all_cells_valid_J": bool(Vc[j0:j1].all()) if j1 > j0 else False,
        "v_rms_rel_cell_per_s": float("nan"),
        "a_rms_rel_cell_per_s2": float("nan"),
        "lr_asym_rate_max_per_s": float("nan"),
        "cop_speed_max_diag_per_s": float("nan"),
        "n_valid_d1_pairs": 0,
        "n_valid_d2_triples": 0,
        "cop_valid_foot_frame_fraction": float("nan"),
    }
    if j1 <= j0:
        return out
    Vj = Vc[j0:j1]
    Fj = np.where(Vj, Fc[j0:j1], 0.0)
    cnt_j = Vj.sum(axis=0).astype(np.float64)
    sum_j = Fj.sum(axis=0)
    B = np.where(cnt_j > 0, sum_j / np.maximum(cnt_j, 1.0), 0.0)
    s = float(B.sum())
    cellmean = float(s / N) if N > 0 else float("nan")
    out["s"] = s
    out["cellmean"] = cellmean
    out["s_left"] = float(B[0].sum()) if B.ndim == 3 else float(B[0].sum())
    out["s_right"] = float(B[1].sum()) if B.ndim == 3 else float(B[1].sum())
    if not (np.isfinite(s) and s > 0.0 and np.isfinite(cellmean)
            and cellmean > 0.0):
        return out

    # Whole-field first difference (velocity) RMS.
    if M >= 2:
        V1 = Vc[1:] & Vc[:-1]
        out["n_valid_d1_pairs"] = int(V1.sum())
        if bool(V1.any()):
            raw1 = (Fc[1:] - Fc[:-1]) * (1.0 / (cellmean * dt))
            vals = np.abs(raw1[V1])
            out["v_rms_rel_cell_per_s"] = float(
                np.sqrt(np.mean(vals.astype(np.float64) ** 2)))
    # Whole-field second difference (acceleration) RMS.
    if M >= 3:
        V2 = Vc[2:] & Vc[1:-1] & Vc[:-2]
        out["n_valid_d2_triples"] = int(V2.sum())
        if bool(V2.any()):
            raw2 = (Fc[2:] - 2.0 * Fc[1:-1] + Fc[:-2]) * (
                1.0 / (cellmean * dt * dt))
            vals = np.abs(raw2[V2])
            out["a_rms_rel_cell_per_s2"] = float(
                np.sqrt(np.mean(vals.astype(np.float64) ** 2)))

    # Left-right asymmetry rate and COP speed over the same check range.
    Fv_cells = np.where(Vc, Fc, 0.0).reshape(M, 2, Nh)
    L_foot = Fv_cells.sum(axis=2)
    L_tot = L_foot.sum(axis=1)
    Vc_foot = Vc.reshape(M, 2, Nh)
    Vc_all_cells = Vc_foot.all(axis=2)
    Vc_frame_all = Vc_all_cells.all(axis=1)
    asym = np.divide(L_foot[:, 0] - L_foot[:, 1], L_tot,
                     out=np.full(M, np.nan), where=L_tot > 0)
    asym_valid = np.isfinite(asym) & Vc_frame_all
    if M >= 2:
        aval = asym_valid[1:] & asym_valid[:-1]
        if bool(aval.any()):
            da = np.abs(np.diff(asym) / dt)[aval]
            out["lr_asym_rate_max_per_s"] = float(da.max())

    L_safe = np.maximum(L_foot[:, :, None], 1e-30)
    q = np.divide(Fv_cells, L_safe, out=np.zeros_like(Fv_cells),
                  where=(L_foot[:, :, None] > 0) & Vc_foot)
    coords2 = coords.reshape(2, Nh, 2)
    s_L = float(B[0].sum())
    s_R = float(B[1].sum())
    qB_ok = np.array([s_L > 0, s_R > 0])
    eps_load = 0.01 * s
    cop_ok = Vc_all_cells & (L_foot > eps_load) & qB_ok[None, :]
    out["cop_valid_foot_frame_fraction"] = (
        float(cop_ok.mean()) if cop_ok.size else float("nan"))
    if bool(cop_ok.any()):
        cop = np.einsum("mni,nid->mnd", q, coords2)
        if M >= 2:
            cpair = cop_ok[1:] & cop_ok[:-1]
            if bool(cpair.any()):
                sp = np.linalg.norm(cop[1:] - cop[:-1], axis=2) / (
                    foot_spans[None, :] * dt)
                out["cop_speed_max_diag_per_s"] = float(sp[cpair].max())
    return out


def _invalid_candidate_metrics(start, end, c0, c1, hz):
    dt = 1.0 / float(hz)
    return {
        "frame_start": int(start), "frame_end": int(end),
        "check_frame_start": int(c0), "check_frame_end": int(c1),
        "time_start_s": float(start * dt), "time_end_s": float(end * dt),
        "check_time_start_s": float(c0 * dt),
        "check_time_end_s": float(c1 * dt),
        "duration_s": float((end - start) * dt),
        "pre_check_actual_s": float(max(0, start - c0) * dt),
        "post_check_actual_s": float(max(0, c1 - end) * dt),
        "check_clipped_start": bool(c0 == 0 and start > 0),
        "check_clipped_end": bool(c1 == 0),
        "seg_valid_fraction": 0.0, "check_valid_fraction": 0.0,
        "s": float("nan"), "cellmean": float("nan"),
        "s_left": float("nan"), "s_right": float("nan"),
        "n_valid_obs_J": 0, "n_invalid_obs_J": 0, "n_valid_obs_C": 0,
        "all_cells_valid_J": False,
        "v_rms_rel_cell_per_s": float("nan"),
        "a_rms_rel_cell_per_s2": float("nan"),
        "lr_asym_rate_max_per_s": float("nan"),
        "cop_speed_max_diag_per_s": float("nan"),
        "n_valid_d1_pairs": 0, "n_valid_d2_triples": 0,
        "cop_valid_foot_frame_fraction": float("nan"),
    }


def score_candidate(metrics: dict, thresholds: dict, min_valid_fraction: float,
                    require_positive_s: bool = True,
                    require_all_cells_valid: bool = False) -> dict:
    """Apply frozen conditions and compute minimax normalized score."""
    th = {}
    for k in REQUIRED_THRESHOLD_KEYS:
        if k not in thresholds:
            raise KeyError(f"Missing threshold {k!r}")
        th[k] = float(thresholds[k])
    mv = float(min_valid_fraction)
    s = metrics.get("s")
    segv = metrics.get("seg_valid_fraction")
    chkv = metrics.get("check_valid_fraction")

    def _finite_num(v):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return float("nan")
        return fv if np.isfinite(fv) else float("nan")

    s_f = _finite_num(s)
    seg_f = _finite_num(segv)
    chk_f = _finite_num(chkv)
    pass_positive_s = bool(np.isfinite(s_f) and s_f > 0.0)
    pass_validity = bool(
        np.isfinite(seg_f) and np.isfinite(chk_f)
        and seg_f >= mv and chk_f >= mv
        and (pass_positive_s or not require_positive_s))
    if require_all_cells_valid:
        pass_validity = pass_validity and bool(
            metrics.get("all_cells_valid_J", False))
    ratios = {}
    finite_metrics = {}
    pass_metric = {}
    failures = []
    if not pass_positive_s:
        failures.append("nonpositive_or_missing_s")
    if not pass_validity:
        failures.append("validity_fraction_below_threshold")
    for k in REQUIRED_THRESHOLD_KEYS:
        v = _finite_num(metrics.get(k))
        finite_metrics[k] = v
        if np.isfinite(v):
            ratio = float(v / th[k])
            ratios[k] = ratio
            ok = bool(ratio <= 1.0)
        else:
            ratios[k] = float("nan")
            ok = False
        pass_metric[k] = ok
        if not ok:
            failures.append(f"{k}_exceeds_threshold_or_missing")
    ratio_values = [ratios[k] for k in REQUIRED_THRESHOLD_KEYS]
    score = (float(max(ratio_values))
             if all(np.isfinite(r) for r in ratio_values) else float("nan"))
    pass_all = bool(
        pass_validity and (pass_positive_s or not require_positive_s)
        and all(pass_metric[k] for k in REQUIRED_THRESHOLD_KEYS)
        and np.isfinite(score))
    out = dict(metrics)
    out.update({
        "ratio_v_rms": ratios["v_rms_rel_cell_per_s"],
        "ratio_a_rms": ratios["a_rms_rel_cell_per_s2"],
        "ratio_lr_asym": ratios["lr_asym_rate_max_per_s"],
        "ratio_cop_speed": ratios["cop_speed_max_diag_per_s"],
        "thresholds": th,
        "score": score,
        "pass_positive_s": pass_positive_s,
        "pass_validity": pass_validity,
        "pass_v_rms": pass_metric["v_rms_rel_cell_per_s"],
        "pass_a_rms": pass_metric["a_rms_rel_cell_per_s2"],
        "pass_lr_asym": pass_metric["lr_asym_rate_max_per_s"],
        "pass_cop_speed": pass_metric["cop_speed_max_diag_per_s"],
        "pass_all": pass_all,
        "failure_reasons": failures,
    })
    return out


def candidate_frame_starts(T: int, hz: float, duration_sec: float,
                           step_sec: float):
    L = int(round(float(duration_sec) * float(hz)))
    if L <= 0 or int(T) < L:
        return []
    step = max(1, int(round(float(step_sec) * float(hz))))
    return [(int(s), int(s + L)) for s in range(0, int(T) - L + 1, step)]


def candidate_sort_key(row: dict):
    """Deterministic tie-break key (lower score is better)."""
    return (
        float(row.get("score", float("inf"))),
        int(row.get("frame_start", 0)),
        int(row.get("frame_end", 0)),
        str(row.get("dataset", "")),
        str(row.get("recording_id", "")),
        str(row.get("instance_id", "")),
    )


def select_best_candidate(rows):
    """Return the best qualified candidate by frozen score + tie-break."""
    qualified = [r for r in rows if bool(r.get("pass_all", False))]
    if not qualified:
        return None
    return sorted(qualified, key=candidate_sort_key)[0]


def select_best_group_candidate(rows):
    """Select one qualified candidate across a (subject, wear) group."""
    return select_best_candidate(rows)


def scan_recording(F, V, hz, coords, foot_spans, thresholds, selection: dict,
                   meta: dict | None = None, return_candidates: bool = True) -> dict:
    """Scan one recording with explicit frozen selection parameters.

    ``selection`` must contain candidate_duration_sec, pre_check_sec,
    post_check_sec, step_sec, min_valid_fraction, require_positive_s,
    require_all_cells_valid (and optionally scoring).  Thresholds are explicit.
    """
    F = np.asarray(F)
    V = np.asarray(V, dtype=bool)
    T = int(F.shape[0])
    hz = float(hz)
    dt = 1.0 / hz
    meta = dict(meta or {})
    for k in ("candidate_duration_sec", "pre_check_sec", "post_check_sec",
              "step_sec", "min_valid_fraction"):
        if k not in selection or selection[k] is None:
            raise ValueError(f"selection parameter {k!r} must be explicit")
    L = int(round(float(selection["candidate_duration_sec"]) * hz))
    pre = int(round(float(selection["pre_check_sec"]) * hz))
    post = int(round(float(selection["post_check_sec"]) * hz))
    starts = candidate_frame_starts(
        T, hz, selection["candidate_duration_sec"], selection["step_sec"])
    rows = []
    for s, e in starts:
        c0 = max(0, s - pre)
        c1 = min(T, e + post)
        m = compute_candidate_metrics(
            F, V, hz, coords, foot_spans, s, e, c0, c1)
        m = score_candidate(
            m, thresholds,
            selection["min_valid_fraction"],
            require_positive_s=bool(selection.get("require_positive_s", True)),
            require_all_cells_valid=bool(
                selection.get("require_all_cells_valid", False)))
        row = dict(meta)
        row["dataset"] = meta.get("dataset")
        row["recording_id"] = meta.get("recording_id", meta.get("instance_id"))
        row["instance_id"] = meta.get("instance_id")
        row["hz"] = hz
        row["config"] = "W%.1f_m%.2f" % (
            float(selection["candidate_duration_sec"]),
            float(selection["pre_check_sec"]))
        row.update(m)
        rows.append(row)
    n_q = sum(1 for r in rows if r.get("pass_all"))
    for row in rows:
        row["n_candidates_recording"] = len(rows)
        row["n_qualifying_candidates_recording"] = int(n_q)
    best = select_best_candidate(rows)
    out = {
        "status": "selected" if best is not None else "missing_reference",
        "reason": None if best is not None else (
            "no_qualifying_candidate_under_frozen_middle_plus_guard"
            if rows else "recording_shorter_than_candidate_duration"),
        "recording_n_frames": T,
        "recording_duration_s": float(T * dt),
        "n_candidates": len(rows),
        "n_qualifying": int(n_q),
        "best_candidate": best,
        "missing_reason": None if best is not None else (
            "no_qualifying_candidate_under_frozen_middle_plus_guard"
            if rows else "recording_shorter_than_candidate_duration"),
    }
    if return_candidates:
        out["candidates"] = rows
    return out


# ---------------------------------------------------------------------------
# Reference field object
# ---------------------------------------------------------------------------
def compute_reference_field(F, V, start: int, end: int):
    """Compute B_{l i}=mean_{t in J,valid}F_{l i}(t), V_B and s=sum B."""
    F = np.asarray(F)
    V = np.asarray(V, dtype=bool)
    if F.ndim != 4 or F.shape[1] != 2 or V.shape != F.shape:
        raise ValueError("F/V must be [T,2,H,W] matching shapes")
    start, end = int(start), int(end)
    if end <= start or start < 0 or end > F.shape[0]:
        raise ValueError(f"invalid segment [{start},{end}) for T={F.shape[0]}")
    Fj = np.where(V[start:end], F[start:end].astype(np.float64), 0.0)
    cnt = V[start:end].sum(axis=0).astype(np.float64)
    B = np.where(cnt > 0, Fj.sum(axis=0) / np.maximum(cnt, 1.0), 0.0)
    V_B = (cnt > 0) & np.isfinite(B)
    B = np.where(V_B, B, 0.0)
    s = float(B.sum())
    return {
        "B": B.astype(np.float32),
        "V_B": V_B.astype(bool),
        "s": s,
        "s_left": float(B[0].sum()),
        "s_right": float(B[1].sum()),
        "n_valid_obs_J": int(V[start:end].sum()),
        "n_invalid_obs_J": int((~V[start:end]).sum()),
        "V_B_valid_fraction": float(V_B.mean()) if V_B.size else 0.0,
        "cell_count_with_valid_support": int(V_B.sum()),
    }


def _reference_geometry(B, coords=None):
    B = np.asarray(B, dtype=np.float64)
    per_foot_sum = B.sum(axis=(1, 2)) if B.ndim == 3 else np.zeros(2)
    q_B = np.zeros_like(B)
    good = per_foot_sum > 0
    for f in range(2):
        if good[f]:
            q_B[f] = B[f] / per_foot_sum[f]
    c_B = None
    K_B = None
    if coords is not None:
        coords = np.asarray(coords, dtype=np.float64)
        if coords.shape[:3] == B.shape and coords.shape[-1] == 2:
            c_B = np.zeros((2, 2), dtype=np.float64)
            K_B = np.zeros((2, 2, 2), dtype=np.float64)
            for f in range(2):
                if not good[f]:
                    c_B[f] = np.nan
                    K_B[f] = np.nan
                    continue
                diff = coords[f] - (q_B[f][:, :, None] *
                                    coords[f]).sum(axis=(0, 1))[None, None, :]
                c_B[f] = (q_B[f][:, :, None] * coords[f]).sum(axis=(0, 1))
                K_B[f] = np.einsum("hw,hwc,hwd->cd", q_B[f], diff, diff)
    return {
        "s_l": per_foot_sum.astype(np.float32),
        "s_l_valid": good,
        "q_B": q_B.astype(np.float32),
        "c_B": None if c_B is None else c_B.astype(np.float32),
        "K_B": None if K_B is None else K_B.astype(np.float32),
    }


def build_reference_object(B, V_B=None, metadata=None, coords=None) -> dict:
    """Build a canonical sequence reference object metadata + arrays."""
    rec = dict(metadata or {})
    B_arr = None if B is None else np.asarray(B, dtype=np.float64)
    if B_arr is None or B_arr.ndim != 3 or B_arr.shape[0] != 2:
        rec.update({
            "valid": False, "status": "missing_reference",
            "missing_reason": "B_missing_or_not_[2,H,W]",
            "reason": "B_missing_or_not_[2,H,W]", "s": None, "B": None,
        })
        return rec
    if V_B is None:
        V_B_arr = np.ones(B_arr.shape, dtype=bool)
    else:
        V_B_arr = np.asarray(V_B, dtype=bool)
    if V_B_arr.shape != B_arr.shape:
        rec.update({
            "valid": False, "status": "missing_reference",
            "missing_reason": f"V_B_shape_{V_B_arr.shape}_ne_B_{B_arr.shape}",
            "reason": "V_B_shape_mismatch", "s": None, "B": None,
        })
        return rec
    if not np.isfinite(B_arr).all() or np.any(B_arr[V_B_arr] < 0):
        rec.update({
            "valid": False, "status": "missing_reference",
            "missing_reason": "nonfinite_or_negative_B_on_valid_support",
            "reason": "invalid_B_values", "s": None, "B": None,
        })
        return rec
    B_arr = np.where(V_B_arr, B_arr, 0.0)
    s = float(B_arr.sum())
    if not np.isfinite(s) or s <= 0.0:
        rec.update({
            "valid": False, "status": "missing_reference",
            "missing_reason": f"nonpositive_s={s}",
            "reason": "nonpositive_s", "s": s, "B": None,
        })
        return rec
    geom = _reference_geometry(B_arr, coords=coords)
    rec.update({
        "valid": True,
        "status": rec.get("status") or "selected",
        "missing_reason": None,
        "reason": None,
        "B": B_arr.astype(np.float32),
        "V_B": V_B_arr,
        "s": s,
        "s_left": float(B_arr[0].sum()),
        "s_right": float(B_arr[1].sum()),
        "F_over_s": (B_arr / s).astype(np.float32),
        "q_B": geom["q_B"],
        "s_l": geom["s_l"],
        "s_l_valid": geom["s_l_valid"],
        "c_B": geom["c_B"],
        "K_B": geom["K_B"],
        "V_B_all_valid": bool(V_B_arr.all()),
        "V_B_valid_fraction": float(V_B_arr.mean()) if V_B_arr.size else 0.0,
        "definition": {
            "B": "B_{l i} = mean_{t in J, valid} F_{l i}(t)",
            "s": "s = sum_{l,i} B_{l i} > 0; dual-foot shared scalar",
            "F_over_s": "B / s",
            "q_B": "per-foot spatial distribution B_f / sum_i B_f",
            "conservation_support": "B computed only on valid observations; "
                                    "cells with no valid observation in J "
                                    "have V_B=False and B=0 (not fabricated)",
        },
    })
    return rec


def assign_reference_id(rec: dict) -> dict:
    out = dict(rec)
    if not out.get("reference_id"):
        ds = out.get("dataset") or "dataset"
        subj = out.get("subject") or "subject"
        wear = out.get("wear_condition")
        rid = out.get("recording_id") or out.get("instance_id") or "recording"
        out["reference_id"] = (
            f"{ds}:{subj}:{wear if wear is not None else 'nowear'}:{rid}:ref")
    return out


# ---------------------------------------------------------------------------
# Bundle serialization / loading
# ---------------------------------------------------------------------------
def serialize_reference_record(record: dict):
    arrays = {}
    meta = {}
    for k, v in record.items():
        if k in REFERENCE_ARRAY_KEYS and v is not None:
            arrays[k] = np.asarray(v)
        else:
            meta[k] = v
    return _as_jsonable(meta), arrays


def references_signature(references) -> str:
    """Deterministic signature over reference metadata + array bytes."""
    payload = []
    for i, r in enumerate(references or []):
        meta, arrays = serialize_reference_record(dict(r))
        # bundle serialization adds a list-position convenience field; it is
        # not part of the reference content signature.
        if isinstance(meta, dict):
            meta = {k: v for k, v in meta.items() if k != "index"}
        arr_sig = {}
        for k in sorted(arrays):
            a = np.ascontiguousarray(arrays[k])
            arr_sig[k] = {
                "dtype": str(a.dtype),
                "shape": list(a.shape),
                "sha256": hashlib.sha256(a.tobytes()).hexdigest(),
            }
        payload.append({"index": i, "meta": meta, "arrays": arr_sig})
    return _stable_json_hash(payload)


def save_reference_bundle(path_prefix, records, schema_extra=None):
    os.makedirs(os.path.dirname(os.path.abspath(path_prefix)) or ".",
                exist_ok=True)
    json_path = path_prefix + ".json"
    npz_path = path_prefix + ".npz"
    json_records = []
    npz_payload = {}
    for i, rec in enumerate(records):
        meta, arrays = serialize_reference_record(rec)
        meta = dict(meta)
        meta["index"] = i
        json_records.append(meta)
        for k, a in arrays.items():
            npz_payload[f"ref{i}__{k}"] = a
    np.savez_compressed(npz_path, **npz_payload)
    payload = {
        "schema": REFERENCE_BUNDLE_SCHEMA,
        "version": 1,
        "json_file": os.path.basename(json_path),
        "npz_file": os.path.basename(npz_path),
        "n_references": len(records),
        "references": json_records,
        "references_signature": references_signature(records),
        "schema_description": {
            "arrays": sorted(REFERENCE_ARRAY_KEYS),
            "binding": "strict (subject, wear_condition); no single-reference "
                       "broadcast across subjects or wear conditions",
            "fragment": "recording_id/instance_id + native segment/check "
                        "frame and time intervals + sampling rate",
        },
        "extra": _as_jsonable(schema_extra or {}),
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_as_jsonable(payload), f, ensure_ascii=False, indent=2,
                  default=_json_default)
    return json_path, npz_path


def load_reference_bundle(path_prefix):
    json_path = path_prefix if str(path_prefix).endswith(".json") else \
        str(path_prefix) + ".json"
    if not os.path.exists(json_path):
        raise FileNotFoundError(json_path)
    npz_path = json_path[:-5] + ".npz"
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("schema") != REFERENCE_BUNDLE_SCHEMA:
        raise ValueError(
            f"Reference bundle schema {payload.get('schema')!r} != "
            f"{REFERENCE_BUNDLE_SCHEMA!r}")
    refs_meta = payload.get("references", [])
    if int(payload.get("n_references", len(refs_meta))) != len(refs_meta):
        raise ValueError("Reference bundle n_references mismatch")
    npz = np.load(npz_path, allow_pickle=False) if os.path.exists(npz_path) else None
    records = []
    for i, meta in enumerate(refs_meta):
        rec = dict(meta)
        if npz is not None:
            prefix = f"ref{i}__"
            for k in list(npz.files):
                if k.startswith(prefix):
                    rec[k[len(prefix):]] = npz[k]
        records.append(rec)
    if npz is not None:
        npz.close()
    sig = references_signature(records)
    if payload.get("references_signature") and \
            payload["references_signature"] != sig:
        raise ValueError("Reference bundle references_signature mismatch")
    return records, payload


# ---------------------------------------------------------------------------
# Instance enumeration and record metadata helpers
# ---------------------------------------------------------------------------
def instance_manifest_path(dataset: str, project_root: str | None = None) -> str:
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    return os.path.join(root, "data", "domainbed_tactile_full_sequence",
                        "instances", f"{dataset}_instances.json")


def cache_dir_for_dataset(dataset: str, project_root: str | None = None,
                          target_T: int = 1024) -> str:
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    return os.path.join(root, "data", "domainbed_tactile_full_sequence",
                        f"T{int(target_T)}", dataset)


def _condition_for(record: dict) -> dict:
    cond = record.get("condition")
    return dict(cond) if isinstance(cond, dict) else {}


def recording_id_of_record(record: dict):
    rid = _clean_token(record.get("recording_id"))
    if rid is None:
        rid = _clean_token(record.get("instance_id"))
    return rid


def wear_condition_of_record(record: dict):
    # New complete-sequence manifests carry an explicit canonical
    # wear_condition field (e.g. self 'subject_date:S5:20260804' or
    # 'not_recorded' for subject-level datasets).  Use it verbatim; only
    # fall back to condition date/wear for legacy/synthetic records lacking
    # the explicit field.
    tok = normalize_wear_condition(record.get("wear_condition"))
    if tok is not None:
        return tok
    cond = _condition_for(record)
    for v in (cond.get("date"), cond.get("wear_condition")):
        tok = normalize_wear_condition(v)
        if tok is not None:
            return tok
    return None


def source_group_for(dataset: str, record: dict, is_task_instance: bool):
    cond = _condition_for(record)
    if dataset == "TactileSelfAction":
        action = str(cond.get("action", record.get("class_key", ""))).zfill(2)
        if not is_task_instance:
            reason = str(record.get("exclusion_reason") or "")
            return ("excluded_single_foot" if "single_foot" in reason
                    else "excluded_other")
        if action == "01":
            return "action01_standing_like"
        if action in ("02", "06", "10"):
            return "quasi_static_other_action"
        return "dynamic_action"
    if dataset == "TactileUnderPressureAction":
        seq = str(cond.get("sequence", record.get("sequence", "")))
        if not is_task_instance:
            return ("idle_mixed_independent"
                    if seq == "IdleCrouchingSittingKneeing"
                    else "excluded_other")
        return "task_activity"
    if dataset == "TactileMovePortAction":
        cn = str(cond.get("condition", record.get("condition_name", "")))
        if not is_task_instance:
            if record.get("exclusion_reason") == "excluded_patient_S25":
                return "patient_S25"
            if cn.startswith("treadmill") or cn.startswith("ground_gait"):
                return "gait_treadmill"
            return "excluded_other"
        return "still" if cn == "still" else "posture_non_still"
    raise ValueError(dataset)


def reference_relation_for(dataset: str, record: dict, is_task_instance: bool,
                           source_group: str):
    if source_group == "idle_mixed_independent":
        return "excluded_independent_recording_mixed_activity"
    if source_group == "gait_treadmill":
        return "excluded_independent_recording_gait"
    if not is_task_instance:
        return "excluded_not_eligible"
    return "task_instance_in_sample"


def enumerate_sequence_records(dataset: str,
                               project_root: str | None = None) -> list:
    """Return normalized metadata rows for included task + excluded records."""
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    mp = instance_manifest_path(dataset, root)
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    out = []
    for is_task, key in ((True, "included_records"),
                         (False, "excluded_records")):
        for raw in man.get(key, []):
            rec = dict(raw)
            cond = _condition_for(rec)
            wear = wear_condition_of_record(rec)
            subj = normalize_subject(rec.get("subject"))
            sg = source_group_for(dataset, rec, is_task)
            rel = reference_relation_for(dataset, rec, is_task, sg)
            scanned = True
            if dataset == "TactileSelfAction" and not is_task:
                scanned = False  # single-foot excluded sessions
            item = {
                "dataset": dataset,
                "instance_id": str(rec.get("instance_id")),
                "recording_id": recording_id_of_record(rec),
                "subject": subj,
                "wear_condition": wear,
                "group_key": binding_key_of(subj, wear),
                "condition": cond,
                "class_name": rec.get("class_name"),
                "class_key": rec.get("class_key"),
                "class_index": rec.get("class_index"),
                "is_task_instance": bool(is_task),
                "exclusion_reason": rec.get("exclusion_reason"),
                "source_path": rec.get("source_path"),
                "source_files": rec.get("source_files") or [],
                "split_group": rec.get("split_group"),
                "task_version": man.get("task_version", SPECS.TASK_VERSION),
                "task_card_sha256": man.get("task_card_sha256"),
                "N_native": rec.get("N_native"),
                "native_hz": rec.get("native_hz"),
                "native_start": rec.get("native_start"),
                "native_last_timestamp": rec.get("native_last_timestamp"),
                "duration_support_sec": rec.get("duration_support_sec"),
                "source_group": sg,
                "reference_relation": rel,
                "scanned": scanned,
                "record": rec,
            }
            if dataset == "TactileSelfAction":
                item["action_code"] = str(cond.get("action", "")).zfill(2)
            elif dataset == "TactileUnderPressureAction":
                item["sequence"] = str(cond.get("sequence", ""))
                item["record"] = dict(rec)
                item["record"]["sequence"] = item["sequence"]
            elif dataset == "TactileMovePortAction":
                item["condition_name"] = str(cond.get("condition", ""))
                item["record"] = dict(rec)
                item["record"]["condition_name"] = item["condition_name"]
                item["record"]["file"] = cond.get("file")
                item["record"]["suffix"] = cond.get("suffix")
            out.append(item)
    return out


def load_sensor_geometry(dataset: str, project_root: str | None = None,
                         components_root: str | None = None):
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    if components_root is None:
        components_root = os.path.join(
            root, "data", "domainbed_tactile_components_full")
    p = os.path.join(components_root, dataset + "_components", "sensor.npz")
    if not os.path.exists(p):
        # Active component cache may have been archived by cleanup; use the
        # frozen coordinate table shipped with this reference config.
        fallback = os.path.join(MODULE_DIR, "configs",
                                "tactile_sequence_sensor_geometry.npz")
        if not os.path.exists(fallback):
            raise FileNotFoundError(f"Missing sensor geometry: {p}")
        with np.load(fallback, allow_pickle=False) as z:
            coords = np.asarray(z[dataset + "_coords"], dtype=np.float64)
        if coords.ndim != 4 or coords.shape[0] != 2 or coords.shape[-1] != 2:
            raise ValueError(f"{fallback}: unexpected coords shape "
                             f"{coords.shape}")
        return coords, foot_spans_from_coords(coords)
    with np.load(p, allow_pickle=True) as z:
        coords = np.asarray(z["coords"], dtype=np.float64)
    if coords.ndim != 4 or coords.shape[0] != 2 or coords.shape[-1] != 2:
        raise ValueError(f"{p}: unexpected coords shape {coords.shape}")
    return coords, foot_spans_from_coords(coords)


# ---------------------------------------------------------------------------
# Checked mapping (new sequence schema)
# ---------------------------------------------------------------------------
def _instance_row_base(row: dict, dataset: str, task_version: str,
                       task_card_sha256: str) -> dict:
    cond = _condition_for(row)
    subj = normalize_subject(row.get("subject"))
    wear = normalize_wear_condition(row.get("wear_condition"))
    if wear is None:
        for k in ("date", "wear_condition"):
            tok = normalize_wear_condition(cond.get(k))
            if tok is not None:
                wear = tok
                break
    identity_payload = {
        "instance_id": str(row.get("instance_id")),
        "recording_id": _clean_token(row.get("recording_id")) or
                        str(row.get("instance_id")),
        "dataset": dataset,
        "subject": subj,
        "wear_condition": wear,
        "task_version": task_version,
        "task_card_sha256": task_card_sha256,
        "native_hz": row.get("native_hz"),
        "native_start": row.get("native_start"),
        "native_last_timestamp": row.get("native_last_timestamp"),
        "N_native": row.get("N_native"),
        "duration_support_sec": row.get("duration_support_sec"),
    }
    return {
        "dataset": dataset,
        "instance_id": str(row.get("instance_id")),
        "recording_id": _clean_token(row.get("recording_id")) or
                        str(row.get("instance_id")),
        "subject": subj,
        "wear_condition": wear,
        "group_key": binding_key_of(subj, wear),
        "class_name": row.get("class_name"),
        "class_key": row.get("class_key"),
        "class_index": row.get("class_index"),
        "split_group": row.get("split_group"),
        "condition": cond,
        "native_hz": row.get("native_hz"),
        "native_start": row.get("native_start"),
        "native_last_timestamp": row.get("native_last_timestamp"),
        "N_native": row.get("N_native"),
        "duration_support_sec": row.get("duration_support_sec"),
        "task_version": task_version,
        "task_card_sha256": task_card_sha256,
        "row_identity_sha256": _stable_json_hash(identity_payload),
    }


def collect_instance_rows(dataset: str, project_root: str | None = None,
                          verify_cache: bool = True) -> tuple:
    """Read canonical frozen instance manifest order (+ cache order check)."""
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    mp = instance_manifest_path(dataset, root)
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    if man.get("task_version") != SPECS.TASK_VERSION:
        raise ValueError(
            f"{mp}: task_version {man.get('task_version')!r} != "
            f"{SPECS.TASK_VERSION!r}")
    card_path = SPECS.task_card_path(dataset, root)
    if os.path.exists(card_path):
        card = SPECS.load_task_card(card_path)
        card_hash = SPECS.task_card_hash_of(card)
        if card_hash != man.get("task_card_sha256"):
            raise ValueError(
                f"{mp}: task_card_sha256 {man.get('task_card_sha256')!r} != "
                f"current task card hash {card_hash!r}")
    rows = []
    for raw in man.get("included_records", []):
        base = dict(raw)
        cond = _condition_for(base)
        if base.get("wear_condition") is None:
            for k in ("date", "wear_condition"):
                if cond.get(k) is not None:
                    base["wear_condition"] = cond.get(k)
                    break
        rows.append(_instance_row_base(base, dataset, SPECS.TASK_VERSION,
                                       man.get("task_card_sha256")))
    if verify_cache:
        cdir = cache_dir_for_dataset(dataset, root, target_T=1024)
        inst_json = os.path.join(cdir, "instances_T1024.json")
        if os.path.exists(inst_json):
            with open(inst_json, encoding="utf-8") as f:
                tman = json.load(f)
            t_inst = tman.get("instances", [])
            t_ids = [str(x.get("instance_id")) for x in t_inst]
            r_ids = [r["instance_id"] for r in rows]
            if t_inst and t_ids != r_ids:
                raise ValueError(
                    f"{inst_json}: instance order/ids disagree with {mp}")
            if t_inst:
                by_id = {r["instance_id"]: r for r in rows}
                for x in t_inst:
                    r = by_id[str(x.get("instance_id"))]
                    for k in ("subject", "native_start", "native_hz",
                              "N_native", "task_version"):
                        if k in x and x.get(k) != r.get(k) and not (
                                k == "native_start" and x.get(k) is not None
                                and r.get(k) is not None
                                and abs(float(x.get(k)) - float(r.get(k)))
                                < 1e-9):
                            raise ValueError(
                                f"{inst_json}: field {k} mismatch for "
                                f"{r['instance_id']}: cache={x.get(k)!r} "
                                f"manifest={r.get(k)!r}")
    return rows, man


def compute_sequence_dependencies(dataset: str,
                                  project_root: str | None = None,
                                  cache_dir: str | None = None,
                                  target_T: int = 1024) -> dict:
    root = os.path.abspath(project_root or DEFAULT_PROJECT_ROOT)
    card_path = SPECS.task_card_path(dataset, root)
    card = SPECS.load_task_card(card_path)
    task_hash = SPECS.task_card_hash_of(card)
    # Do not rewrite frozen task cards; record current-code validation status
    # as diagnostic metadata only (frozen cards may predate newly added schema
    # fields).  Hash/version consistency is enforced strictly below.
    try:
        card_val = SPECS.validate_task_card(card)
    except Exception as exc:  # pragma: no cover - defensive
        card_val = {"valid": False, "errors": [str(exc)]}
    if card.get("task_version") != SPECS.TASK_VERSION:
        raise ValueError(
            f"Task card {card_path}: task_version {card.get('task_version')!r} "
            f"!= {SPECS.TASK_VERSION!r}")
    mp = instance_manifest_path(dataset, root)
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    rows, _ = collect_instance_rows(dataset, root, verify_cache=False)
    inst_ids = [r["instance_id"] for r in rows]
    row_identity_hashes = [r["row_identity_sha256"] for r in rows]
    if cache_dir is None:
        cache_dir = cache_dir_for_dataset(dataset, root, target_T=target_T)
    cache_manifest_path = os.path.join(cache_dir, "manifest.json")
    cache_info = {
        "cache_manifest_path": cache_manifest_path,
        "cache_manifest_file_sha256": None,
        "cache_manifest_internal_sha256": None,
        "cache_manifest_task_card_sha256": None,
        "cache_manifest_task_version": None,
        "cache_instances_manifest_sha256": None,
        "cache_instances_order_sha256": None,
        "cache_manifest_n_instances": None,
    }
    if os.path.exists(cache_manifest_path):
        with open(cache_manifest_path, encoding="utf-8") as f:
            cm = json.load(f)
        cache_info.update({
            "cache_manifest_file_sha256": sha256_file(cache_manifest_path),
            "cache_manifest_internal_sha256": cm.get("manifest_sha256"),
            "cache_manifest_task_card_sha256": cm.get("task_card_sha256"),
            "cache_manifest_task_version": cm.get("task_version"),
            "cache_instances_manifest_sha256": (
                (cm.get("source") or {}).get("instances_manifest_sha256")),
            "cache_manifest_n_instances": cm.get("n_instances"),
        })
        inst_json = os.path.join(
            cache_dir, (cm.get("source") or {}).get(
                "instances_T_json", f"instances_T{target_T}.json"))
        if os.path.exists(inst_json):
            with open(inst_json, encoding="utf-8") as f:
                tman = json.load(f)
            t_ids = [str(x.get("instance_id"))
                     for x in tman.get("instances", [])]
            if t_ids != inst_ids:
                raise ValueError(
                    f"{inst_json}: cache instance order differs from frozen "
                    "instance manifest")
            cache_info["cache_instances_order_sha256"] = _stable_json_hash(
                t_ids)
    deps = OrderedDict([
        ("dependency_schema_version", DEPENDENCY_SCHEMA_VERSION),
        ("task_version", card.get("task_version")),
        ("task_id", card.get("task_id")),
        ("task_card_path", card_path),
        ("task_card_sha256", task_hash),
        ("task_card_file_sha256", sha256_file(card_path)),
        ("task_card_validation_current_code", {
            "valid": bool(card_val.get("valid")),
            "errors": list(card_val.get("errors", []))}),
        ("instances_manifest_path", mp),
        ("instances_manifest_file_sha256", sha256_file(mp)),
        ("instances_manifest_internal_sha256", man.get("manifest_sha256")),
        ("instances_manifest_task_version", man.get("task_version")),
        ("n_instance_rows", len(rows)),
        ("instance_row_ids_sha256", _stable_json_hash(inst_ids)),
        ("instance_rows_identity_sha256", _stable_json_hash(row_identity_hashes)),
    ])
    deps.update(cache_info)
    return dict(deps)


def _reference_recording_id(ref: dict):
    rid = ref.get("recording_id")
    if rid is None:
        rid = ref.get("instance_id")
    if rid is None:
        cond = ref.get("condition") or {}
        rid = cond.get("code") or cond.get("file") or cond.get("sequence")
    return _clean_token(rid)


def _reference_subject_wear(ref: dict):
    subj = normalize_subject(ref.get("subject"))
    if subj is None:
        subj = normalize_subject((ref.get("condition") or {}).get("subject"))
    wear = normalize_wear_condition(ref.get("wear_condition"))
    if wear is None:
        cond = ref.get("condition") or {}
        for k in ("wear_condition", "date"):
            if cond.get(k) is not None:
                wear = normalize_wear_condition(cond.get(k))
                break
    return subj, wear


def _reference_role(ref: dict):
    proto = ref.get("reference_protocol")
    role = ref.get("analysis_role")
    if proto == REFERENCE_PROTOCOL_IN_SAMPLE or role == "in_sample_control":
        return {
            "protocol": REFERENCE_PROTOCOL_IN_SAMPLE,
            "analysis_role": "in_sample_control",
            "in_sample_protocol": True,
            "formal_independent": False,
            "diagnostic_independent": False,
        }
    if proto == REFERENCE_PROTOCOL_INDEPENDENT_FORMAL:
        formal = bool(ref.get("formal_independent_reference_eligible", True))
        return {
            "protocol": REFERENCE_PROTOCOL_INDEPENDENT_FORMAL,
            "analysis_role": "independent_static_reference",
            "in_sample_protocol": False,
            "formal_independent": formal,
            "diagnostic_independent": False,
        }
    if proto == REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC or \
            role == "diagnostic_independent_recording_fact":
        return {
            "protocol": REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC,
            "analysis_role": "diagnostic_independent_recording_fact",
            "in_sample_protocol": False,
            "formal_independent": False,
            "diagnostic_independent": True,
        }
    if proto == REFERENCE_PROTOCOL_DIAGNOSTIC_ONLY or role == "diagnostic_only":
        return {
            "protocol": REFERENCE_PROTOCOL_DIAGNOSTIC_ONLY,
            "analysis_role": "diagnostic_only",
            "in_sample_protocol": False,
            "formal_independent": False,
            "diagnostic_independent": False,
        }
    if ref.get("is_formal_independent_static_reference") is True:
        return {
            "protocol": REFERENCE_PROTOCOL_INDEPENDENT_FORMAL,
            "analysis_role": "independent_static_reference",
            "in_sample_protocol": False,
            "formal_independent": True,
            "diagnostic_independent": False,
        }
    return {
        "protocol": str(proto or REFERENCE_PROTOCOL_INDEPENDENT_FORMAL),
        "analysis_role": str(role or "independent_static_reference"),
        "in_sample_protocol": False,
        "formal_independent": bool(
            ref.get("formal_independent_reference_eligible", True)),
        "diagnostic_independent": False,
    }


def _reference_interval_native(ref: dict):
    ns = ref.get("native_time_start_s")
    ne = ref.get("native_time_end_s")
    if ns is not None and ne is not None:
        try:
            ns, ne = float(ns), float(ne)
            if np.isfinite(ns) and np.isfinite(ne) and ne >= ns:
                return {"start": ns, "end": ne, "unit": "native_abs_s"}
        except Exception:
            pass
    fs, fe = ref.get("frame_start"), ref.get("frame_end")
    hz = ref.get("hz", ref.get("native_hz"))
    if fs is not None and fe is not None and hz:
        try:
            fs, fe, hz = float(fs), float(fe), float(hz)
            if np.isfinite(fs) and np.isfinite(fe) and hz > 0 and fe >= fs:
                return {"start": fs / hz, "end": fe / hz,
                        "unit": "recording_local_s"}
        except Exception:
            pass
    ts, te = ref.get("time_start_s"), ref.get("time_end_s")
    if ts is not None and te is not None:
        try:
            ts, te = float(ts), float(te)
            if np.isfinite(ts) and np.isfinite(te) and te >= ts:
                return {"start": ts, "end": te,
                        "unit": "recording_local_s"}
        except Exception:
            pass
    return None


def _row_interval_native(row: dict):
    ns, nl = row.get("native_start"), row.get("native_last_timestamp")
    ds = row.get("duration_support_sec")
    try:
        if ns is not None and nl is not None:
            ns, nl = float(ns), float(nl)
            if np.isfinite(ns) and np.isfinite(nl) and nl >= ns:
                return {"start": ns, "end": nl + 1e-9,
                        "unit": "native_abs_s"}
        if ds is not None:
            ds = float(ds)
            if np.isfinite(ds) and ds >= 0:
                return {"start": 0.0, "end": ds, "unit": "recording_local_s"}
    except Exception:
        pass
    return None


def _intervals_overlap(a, b):
    if a is None or b is None or a["unit"] != b["unit"]:
        return None
    return bool(a["start"] < b["end"] and b["start"] < a["end"])


def _overlap_relation_for_row(ref: dict, row: dict):
    ref_rid = _reference_recording_id(ref)
    row_rid = _clean_token(row.get("recording_id"))
    if row_rid is None:
        row_rid = _clean_token(row.get("instance_id"))
    if ref_rid is None or row_rid is None:
        return {
            "overlap_status": "non_overlap_unverifiable",
            "overlap_of_interval": None,
            "overlap_verified": False,
            "proven_different_recording": False,
            "relation": "non_overlap_unverifiable",
            "reason": "recording_identity_missing",
        }
    same = (ref_rid == row_rid)
    if not same:
        return {
            "overlap_status": "non_overlap_verified",
            "overlap_of_interval": False,
            "overlap_verified": True,
            "proven_different_recording": True,
            "relation": "non_overlapping_different_recording",
            "reason": None,
            "reference_recording_id": ref_rid,
            "instance_id": row_rid,
        }
    r_int = _reference_interval_native(ref)
    w_int = _row_interval_native(row)
    if r_int is None or w_int is None:
        return {
            "overlap_status": "non_overlap_unverifiable",
            "overlap_of_interval": None,
            "overlap_verified": False,
            "proven_different_recording": False,
            "relation": "non_overlap_unverifiable",
            "reason": ("reference_interval_missing" if r_int is None
                       else "instance_interval_missing"),
            "reference_recording_id": ref_rid,
            "instance_id": row_rid,
        }
    # Convert same-clock units: absolute vs local if both on same recording.
    if r_int["unit"] != w_int["unit"]:
        if r_int["unit"] == "native_abs_s":
            # fallback: any fragment in the same complete recording is inside
            # the complete instance interval.
            overlap = True
        elif w_int["unit"] == "native_abs_s":
            overlap = True
        else:
            overlap = None
    else:
        overlap = _intervals_overlap(r_int, w_int)
    if overlap is None:
        return {
            "overlap_status": "non_overlap_unverifiable",
            "overlap_of_interval": None,
            "overlap_verified": False,
            "proven_different_recording": False,
            "relation": "non_overlap_unverifiable",
            "reason": "interval_units_incompatible",
            "reference_recording_id": ref_rid,
            "instance_id": row_rid,
        }
    if overlap:
        return {
            "overlap_status": "overlap",
            "overlap_of_interval": True,
            "overlap_verified": False,
            "proven_different_recording": False,
            "relation": "same_recording_complete_instance_overlap",
            "reason": None,
            "reference_interval": r_int,
            "instance_interval": w_int,
            "reference_recording_id": ref_rid,
            "instance_id": row_rid,
        }
    return {
        "overlap_status": "non_overlap_verified",
        "overlap_of_interval": False,
        "overlap_verified": True,
        "proven_different_recording": False,
        "relation": "non_overlapping_same_recording",
        "reason": None,
        "reference_interval": r_int,
        "instance_interval": w_int,
        "reference_recording_id": ref_rid,
        "instance_id": row_rid,
    }


def build_checked_reference_mapping(references, instance_rows, dataset: str,
                                    dependencies: dict,
                                    references_file: str | None = None,
                                    scope_decision: dict | None = None,
                                    references_status: dict | None = None) -> dict:
    """Map references to complete-sequence instances with strict binding.

    * exact (subject, wear_condition) match; no broadcast/fallback;
    * same-recording fragment overlaps the complete instance; different
      recording identities are verified non-overlap;
    * in-sample protocol references are mapped as in_sample_control with
      independent_of_instance=False even for non-overlapping instances;
    * independent protocol references overlapping an instance are excluded
      (never mapped as independent) and flagged independent_of_instance=False;
    * missing/invalid/unverifiable cases stay missing_reference/unmapped with
      explicit reasons.
    """
    refs = list(references or [])
    rows_in = list(instance_rows or [])
    if dependencies.get("task_version") != SPECS.TASK_VERSION:
        raise ValueError("dependencies task_version mismatch")
    task_hash = dependencies.get("task_card_sha256")
    if not task_hash:
        raise ValueError("dependencies missing task_card_sha256")
    task_version = dependencies.get("task_version")
    ref_infos = []
    for i, ref in enumerate(refs):
        subj, wear = _reference_subject_wear(ref)
        role = _reference_role(ref)
        ref_infos.append({
            "index": i,
            "reference": ref,
            "reference_id": ref.get("reference_id") or
            _reference_recording_id(ref) or f"ref{i}",
            "subject": subj,
            "wear_condition": wear,
            "group_key": binding_key_of(subj, wear),
            "recording_id": _reference_recording_id(ref),
            "valid": bool(ref.get("valid", False)),
            "role": role,
            "reason": ref.get("missing_reason") or ref.get("reason"),
            "s": ref.get("s"),
            "status": ref.get("status"),
        })
    map_rows = []
    for ri, row in enumerate(rows_in):
        base = _instance_row_base(row, dataset, task_version, task_hash)
        base["row_index"] = ri
        # Preserve original row identity order digest computation.
        base_identity = {
            "instance_id": base["instance_id"],
            "recording_id": base.get("recording_id"),
            "dataset": dataset,
            "subject": base["subject"],
            "wear_condition": base["wear_condition"],
            "task_version": task_version,
            "task_card_sha256": task_hash,
            "native_hz": base["native_hz"],
            "native_start": base["native_start"],
            "native_last_timestamp": base["native_last_timestamp"],
            "N_native": base["N_native"],
            "duration_support_sec": base["duration_support_sec"],
        }
        base["row_identity_sha256"] = _stable_json_hash(base_identity)
        s_subj = base["subject"]
        s_wear = base["wear_condition"]
        empty_row = {
            **base,
            "reference_id": None,
            "reference_index": None,
            "reference_recording_id": None,
            "reference_subject": None,
            "reference_wear_condition": None,
            "reference_valid": False,
            "reference_status": None,
            "reference_protocol": None,
            "reference_protocol_effective": None,
            "dataset_scope": None,
            "analysis_role": None,
            "independent_of_instance": False,
            "independent_reference_eligible": False,
            "formal_independent_reference_eligible": False,
            "usable_for_formal_n_s_n_b": False,
            "usable_for_in_sample_control": False,
            "overlap_status": "not_applicable_no_reference",
            "overlap_of_interval": None,
            "overlap_verified": False,
            "proven_different_recording": False,
            "overlap_relation": None,
            "independence_status": "missing_reference",
            "mapped": False,
            "status": "missing_reference",
            "missing_reason": None,
            "reason": None,
            "binding_key": binding_key_of(s_subj, s_wear),
            "semantic_status": None,
            "semantic_caveat": None,
        }
        if s_subj is None:
            empty_row.update({
                "missing_reason": "instance_subject_unavailable",
                "reason": "instance_subject_unavailable"})
            map_rows.append(empty_row)
            continue
        subject_cands = [x for x in ref_infos if x["subject"] == s_subj]
        if not subject_cands:
            scope_reason = None
            if isinstance(scope_decision, dict):
                scope_reason = scope_decision.get("mapping_no_reference_reason")
                if scope_reason is None:
                    scope_reason = scope_decision.get("missing_reason")
            reason_no_ref = scope_reason or "no_reference_for_subject"
            empty_row.update({
                "missing_reason": reason_no_ref,
                "reason": reason_no_ref})
            map_rows.append(empty_row)
            continue
        cands = [x for x in subject_cands
                 if x["wear_condition"] == s_wear]
        if not cands:
            empty_row.update({
                "missing_reason": (
                    "no_reference_matching_wear_condition:"
                    f"sample_wear={s_wear!r},available_wears="
                    f"{sorted(set(str(x['wear_condition']) for x in subject_cands))}"),
                "reason": "no_reference_matching_wear_condition"})
            map_rows.append(empty_row)
            continue
        if len(cands) > 1:
            rec_matches = [x for x in cands
                           if x["recording_id"] == base["instance_id"]]
            if len(rec_matches) == 1:
                chosen = rec_matches[0]
            else:
                empty_row.update({
                    "missing_reason": "ambiguous_multiple_references_for_"
                                      "subject_wear_without_unique_recording_"
                                      "match",
                    "reason": "ambiguous_multiple_references",
                    "candidate_reference_ids": [x["reference_id"] for x in cands],
                })
                map_rows.append(empty_row)
                continue
        else:
            chosen = cands[0]
        ref = chosen["reference"]
        role = chosen["role"]
        if not chosen["valid"]:
            empty_row.update({
                "reference_id": chosen["reference_id"],
                "reference_index": chosen["index"],
                "reference_recording_id": chosen["recording_id"],
                "reference_subject": chosen["subject"],
                "reference_wear_condition": chosen["wear_condition"],
                "reference_valid": False,
                "reference_status": chosen.get("status"),
                "reference_protocol": role["protocol"],
                "dataset_scope": ref.get("dataset_scope"),
                "analysis_role": role["analysis_role"],
                "missing_reason": chosen.get("reason") or
                "reference_invalid_or_missing",
                "reason": chosen.get("reason") or "reference_invalid_or_missing",
            })
            map_rows.append(empty_row)
            continue
        rel = _overlap_relation_for_row(ref, base)
        overlap = rel["overlap_of_interval"]
        verified_nonoverlap = bool(rel["overlap_verified"])
        effective_protocol = role["protocol"]
        analysis_role = role["analysis_role"]
        semantic_status = ref.get("semantic_status") or (
            "unverified_mixed_activity_standing_posture_not_verified"
            if role["protocol"] == REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC
            else None)
        semantic_caveat = ref.get("semantic_caveat") or ref.get(
            "semantics_caveat")
        row_out = dict(empty_row)
        row_out.update({
            "reference_id": chosen["reference_id"],
            "reference_index": chosen["index"],
            "reference_recording_id": chosen["recording_id"],
            "reference_subject": chosen["subject"],
            "reference_wear_condition": chosen["wear_condition"],
            "reference_valid": True,
            "reference_status": chosen.get("status"),
            "reference_protocol": role["protocol"],
            "dataset_scope": ref.get("dataset_scope"),
            "s": chosen.get("s"),
            "overlap_status": rel["overlap_status"],
            "overlap_of_interval": overlap,
            "overlap_verified": verified_nonoverlap,
            "proven_different_recording": bool(
                rel["proven_different_recording"]),
            "overlap_relation": rel["relation"],
            "semantic_status": semantic_status,
            "semantic_caveat": semantic_caveat,
        })
        if rel["overlap_status"] == "non_overlap_unverifiable":
            row_out.update({
                "reference_protocol_effective": effective_protocol,
                "analysis_role": analysis_role,
                "independent_of_instance": False,
                "independent_reference_eligible": False,
                "formal_independent_reference_eligible": False,
                "usable_for_formal_n_s_n_b": False,
                "usable_for_in_sample_control": False,
                "independence_status": "non_overlap_unverifiable",
                "mapped": False,
                "status": "non_overlap_unverifiable",
                "missing_reason": "non_overlap_unverifiable:"
                                  f"{rel.get('reason')}",
                "reason": "non_overlap_unverifiable",
            })
            map_rows.append(row_out)
            continue
        if overlap is True:
            # Any overlap is an in-sample control, never independent.
            if role["in_sample_protocol"]:
                row_out.update({
                    "reference_protocol_effective": REFERENCE_PROTOCOL_IN_SAMPLE,
                    "analysis_role": "in_sample_control",
                    "independent_of_instance": False,
                    "independent_reference_eligible": False,
                    "formal_independent_reference_eligible": False,
                    "usable_for_formal_n_s_n_b": False,
                    "usable_for_in_sample_control": True,
                    "independence_status": "in_sample_control_not_independent",
                    "mapped": True,
                    "status": "mapped_in_sample_control_overlap",
                    "missing_reason": None,
                    "reason": None,
                })
            else:
                row_out.update({
                    "reference_protocol_effective": REFERENCE_PROTOCOL_IN_SAMPLE,
                    "analysis_role": "in_sample_control_overlap_excluded_for_"
                                     "independent_protocol",
                    "independent_of_instance": False,
                    "independent_reference_eligible": False,
                    "formal_independent_reference_eligible": False,
                    "usable_for_formal_n_s_n_b": False,
                    "usable_for_in_sample_control": False,
                    "independence_status": "overlap_excluded_not_independent",
                    "mapped": False,
                    "status": "overlap_excluded",
                    "missing_reason": "reference_overlaps_complete_har_instance",
                    "reason": "reference_overlaps_complete_har_instance",
                })
            map_rows.append(row_out)
            continue
        # Verified non-overlapping different/same recording fragment.
        if role["in_sample_protocol"]:
            row_out.update({
                "reference_protocol_effective": REFERENCE_PROTOCOL_IN_SAMPLE,
                "analysis_role": "in_sample_control",
                "independent_of_instance": False,
                "independent_reference_eligible": False,
                "formal_independent_reference_eligible": False,
                "usable_for_formal_n_s_n_b": False,
                "usable_for_in_sample_control": True,
                "independence_status": "in_sample_control_not_independent",
                "mapped": True,
                "status": "mapped_in_sample_control_nonoverlap",
                "missing_reason": None,
                "reason": None,
            })
        elif role["diagnostic_independent"]:
            row_out.update({
                "reference_protocol_effective": (
                    REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC),
                "analysis_role": "diagnostic_independent_recording_fact",
                "independent_of_instance": True,
                "independent_reference_eligible": False,
                "formal_independent_reference_eligible": False,
                "usable_for_formal_n_s_n_b": False,
                "usable_for_in_sample_control": False,
                "independence_status": (
                    "independent_of_instance_true_semantics_unverified_"
                    "diagnostic_fact_only"),
                "mapped": True,
                "status": "mapped_diagnostic_independent_recording_"
                          "semantics_unverified",
                "missing_reason": None,
                "reason": None,
            })
        elif role["formal_independent"]:
            row_out.update({
                "reference_protocol_effective": (
                    REFERENCE_PROTOCOL_INDEPENDENT_FORMAL),
                "analysis_role": "independent_static_reference",
                "independent_of_instance": True,
                "independent_reference_eligible": True,
                "formal_independent_reference_eligible": True,
                "usable_for_formal_n_s_n_b": True,
                "usable_for_in_sample_control": False,
                "independence_status": "independent_of_instance_verified",
                "mapped": True,
                "status": "mapped_independent_reference",
                "missing_reason": None,
                "reason": None,
            })
        else:
            row_out.update({
                "reference_protocol_effective": effective_protocol,
                "analysis_role": analysis_role,
                "independent_of_instance": False,
                "independent_reference_eligible": False,
                "formal_independent_reference_eligible": False,
                "usable_for_formal_n_s_n_b": False,
                "usable_for_in_sample_control": False,
                "independence_status": "reference_protocol_not_usable",
                "mapped": False,
                "status": "missing_reference",
                "missing_reason": "reference_protocol_not_usable",
                "reason": "reference_protocol_not_usable",
            })
        map_rows.append(row_out)
    status_counts = {}
    for r in map_rows:
        k = r.get("status")
        status_counts[k] = status_counts.get(k, 0) + 1
    row_ids = [r["instance_id"] for r in rows_in]
    row_hashes = [r["row_identity_sha256"] for r in map_rows]
    mapping = {
        "schema": CHECKED_MAPPING_SCHEMA,
        "schema_version": CHECKED_MAPPING_VERSION,
        "mapping_version": CHECKED_MAPPING_VERSION,
        "status": CHECKED_MAPPING_STATUS,
        "dataset": dataset,
        "task_version": task_version,
        "task_card_sha256": task_hash,
        "task_card_file_sha256": dependencies.get("task_card_file_sha256"),
        "dependencies": _as_jsonable(dependencies),
        "references_file": references_file,
        "references_signature": references_signature(refs),
        "n_references": len(refs),
        "references_summary": [{
            "reference_id": x["reference_id"],
            "subject": x["subject"],
            "wear_condition": x["wear_condition"],
            "binding_key": x["group_key"],
            "recording_id": x["recording_id"],
            "reference_protocol": x["role"]["protocol"],
            "analysis_role": x["role"]["analysis_role"],
            "valid": x["valid"],
            "s": x["s"],
        } for x in ref_infos],
        "scope_decision": _as_jsonable(scope_decision or {}),
        "references_status": _as_jsonable(references_status or {}),
        "binding_rule": "exact_(subject,wear_condition)_match; "
                        "no_single_reference_broadcast; no_cross_subject_or_"
                        "wear_fallback; missing stays missing_reference",
        "overlap_rule": "same_recording_reference_fragment_overlaps_complete_"
                        "har_instance; different_recording_identity_is_"
                        "verified_non_overlap; unverifiable_is_not_mapped",
        "instance_row_order_sha256": _stable_json_hash(row_ids),
        "instance_rows_identity_sha256": _stable_json_hash(row_hashes),
        "n_instance_rows": len(map_rows),
        "status_counts": status_counts,
        "n_mapped": int(sum(1 for r in map_rows if r.get("mapped"))),
        "n_missing_reference": int(sum(
            1 for r in map_rows if r.get("status") == "missing_reference")),
        "n_overlap": int(sum(
            1 for r in map_rows if r.get("overlap_status") == "overlap")),
        "n_overlap_excluded": int(sum(
            1 for r in map_rows if r.get("status") == "overlap_excluded")),
        "n_non_overlap_unverifiable": int(sum(
            1 for r in map_rows
            if r.get("status") == "non_overlap_unverifiable")),
        "n_formal_independent_usable": int(sum(
            1 for r in map_rows
            if r.get("usable_for_formal_n_s_n_b") is True)),
        "n_in_sample_control_usable": int(sum(
            1 for r in map_rows
            if r.get("usable_for_in_sample_control") is True)),
        "n_diagnostic_independent_mapped": int(sum(
            1 for r in map_rows if r.get("status") ==
            "mapped_diagnostic_independent_recording_semantics_unverified")),
        "n_independent_of_instance_true": int(sum(
            1 for r in map_rows if r.get("independent_of_instance") is True)),
        "rows": map_rows,
    }
    return mapping


def validate_checked_reference_mapping(mapping: dict, references=None,
                                       current_dependencies: dict | None = None,
                                       instance_rows=None) -> bool:
    """Validate new sequence checked mapping schema/dependencies/row order."""
    if not isinstance(mapping, dict):
        raise ValueError("mapping must be a JSON object/dict")
    if mapping.get("schema") != CHECKED_MAPPING_SCHEMA:
        raise ValueError(
            f"mapping schema must be {CHECKED_MAPPING_SCHEMA!r}, got "
            f"{mapping.get('schema')!r}; legacy window mapping rejected")
    if mapping.get("schema_version") != CHECKED_MAPPING_VERSION or \
            mapping.get("mapping_version") != CHECKED_MAPPING_VERSION:
        raise ValueError("mapping version mismatch")
    if mapping.get("status") != CHECKED_MAPPING_STATUS:
        raise ValueError(
            f"mapping status must be {CHECKED_MAPPING_STATUS!r}, got "
            f"{mapping.get('status')!r}")
    tv = mapping.get("task_version")
    th = mapping.get("task_card_sha256")
    if tv != SPECS.TASK_VERSION:
        raise ValueError(f"mapping task_version {tv!r} != "
                         f"{SPECS.TASK_VERSION!r}")
    if not th:
        raise ValueError("mapping missing task_card_sha256")
    deps = mapping.get("dependencies")
    if not isinstance(deps, dict):
        raise ValueError("mapping missing dependencies metadata")
    if deps.get("dependency_schema_version") != DEPENDENCY_SCHEMA_VERSION:
        raise ValueError("mapping dependency_schema_version mismatch")
    if deps.get("task_version") != tv or deps.get("task_card_sha256") != th:
        raise ValueError("mapping dependencies task version/hash mismatch")
    if current_dependencies is not None:
        mismatches = []
        for k, v in deps.items():
            cur = current_dependencies.get(k)
            if cur != v:
                mismatches.append(f"{k}: stored={v!r} current={cur!r}")
        for k, cur in current_dependencies.items():
            if k not in deps:
                mismatches.append(f"missing_dependency_key:{k}")
        if mismatches:
            raise ValueError(
                "mapping dependencies mismatch: " + "; ".join(mismatches[:8]))
    rows = mapping.get("rows")
    if not isinstance(rows, list):
        raise ValueError("mapping has no 'rows' list")
    if int(mapping.get("n_instance_rows", len(rows))) != len(rows):
        raise ValueError("mapping n_instance_rows mismatch")
    if mapping.get("instance_row_order_sha256") != _stable_json_hash(
            [r.get("instance_id") for r in rows]):
        raise ValueError("mapping instance_row_order_sha256 mismatch")
    row_hashes = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"mapping row {i} not dict")
        for k in ("instance_id", "dataset", "subject", "task_version",
                  "task_card_sha256", "overlap_status", "independent_of_instance",
                  "status", "binding_key", "mapped"):
            if k not in r:
                raise ValueError(f"mapping row {i} missing field {k!r}")
        if int(r.get("row_index", i)) != i:
            raise ValueError(f"mapping row {i} row_index {r.get('row_index')} "
                             "does not match row order")
        if r["task_version"] != tv or r["task_card_sha256"] != th:
            raise ValueError(f"mapping row {i} task version/hash mismatch")
        ident = {
            "instance_id": r.get("instance_id"),
            "recording_id": r.get("recording_id"),
            "dataset": mapping.get("dataset"),
            "subject": r.get("subject"),
            "wear_condition": r.get("wear_condition"),
            "task_version": tv,
            "task_card_sha256": th,
            "native_hz": r.get("native_hz"),
            "native_start": r.get("native_start"),
            "native_last_timestamp": r.get("native_last_timestamp"),
            "N_native": r.get("N_native"),
            "duration_support_sec": r.get("duration_support_sec"),
        }
        exp_hash = _stable_json_hash(ident)
        if r.get("row_identity_sha256") != exp_hash:
            raise ValueError(
                f"mapping row {i} row_identity_sha256 mismatch for "
                f"{r.get('instance_id')}")
        row_hashes.append(exp_hash)
        if r.get("mapped") is True:
            if not r.get("reference_id"):
                raise ValueError(f"mapping row {i} mapped without reference_id")
            if r["status"] == "mapped_independent_reference" and not (
                    r.get("independent_of_instance") is True and
                    r.get("formal_independent_reference_eligible") is True):
                raise ValueError(f"mapping row {i} mapped independent without "
                                 "independent/eligible flags")
            if "in_sample_control" in str(r["status"]) and not (
                    r.get("independent_of_instance") is False):
                raise ValueError(f"mapping row {i} in_sample_control row must "
                                 "have independent_of_instance=false")
        else:
            if r.get("usable_for_formal_n_s_n_b") is True or \
                    r.get("usable_for_in_sample_control") is True:
                raise ValueError(f"mapping row {i} unmapped row marked usable")
            if not (r.get("missing_reason") or r.get("reason")):
                raise ValueError(f"mapping row {i} unmapped without missing "
                                 "reason")
        if r.get("overlap_status") == "overlap" and \
                r.get("independent_of_instance") is True:
            raise ValueError(f"mapping row {i} overlaps instance but marked "
                             "independent")
    if mapping.get("instance_rows_identity_sha256") != _stable_json_hash(row_hashes):
        raise ValueError("mapping instance_rows_identity_sha256 mismatch")
    if instance_rows is not None:
        exp_ids = [str(r.get("instance_id")) for r in instance_rows]
        if [r.get("instance_id") for r in rows] != exp_ids:
            raise ValueError("mapping row order/instance ids do not match "
                             "current instance manifest rows")
        exp_hashes = []
        for row in instance_rows:
            base = _instance_row_base(row, mapping.get("dataset"), tv, th)
            exp_hashes.append(base["row_identity_sha256"])
        if [r.get("row_identity_sha256") for r in rows] != exp_hashes:
            raise ValueError("mapping row identity hashes do not match "
                             "current instance rows")
    if references is not None:
        sig = mapping.get("references_signature")
        exp = references_signature(list(references))
        if sig != exp:
            raise ValueError(
                "mapping references_signature does not match supplied "
                "reference bundle")
        ref_ids = {str(r.get("reference_id") or
                       _reference_recording_id(r) or f"ref{i}")
                   for i, r in enumerate(references)}
        for i, row in enumerate(rows):
            if row.get("mapped") and row.get("reference_id") not in ref_ids:
                raise ValueError(f"mapping row {i} references unknown "
                                 f"reference_id {row.get('reference_id')!r}")
            if row.get("reference_id") is not None and row["reference_id"] not in ref_ids:
                raise ValueError(f"mapping row {i} names unknown reference_id")
    return True


def resolve_checked_mapping_row(mapping: dict, references, instance_id: str,
                                usage: str = "formal_independent"):
    """Resolve one instance's reference under explicit usage semantics.

    ``usage`` in {"formal_independent", "in_sample_control",
    "diagnostic_independent"}.  Missing/mismatched rows return ``(None, info)``
    with reason; no borrowing/fallback is ever performed.
    """
    rows = [r for r in mapping.get("rows", [])
            if r.get("instance_id") == instance_id]
    if not rows:
        return None, {"status": "missing_reference",
                      "reason": "instance_id_not_in_mapping",
                      "usable": False}
    r = rows[0]
    ref_by_id = {}
    for i, ref in enumerate(references or []):
        rid = str(ref.get("reference_id") or _reference_recording_id(ref) or
                  f"ref{i}")
        ref_by_id[rid] = ref
    if usage == "formal_independent":
        if r.get("mapped") and r.get("status") == "mapped_independent_reference" \
                and r.get("usable_for_formal_n_s_n_b") is True:
            ref = ref_by_id.get(str(r.get("reference_id")))
            if ref is None:
                return None, {"status": "missing_reference",
                              "reason": "mapping_reference_id_not_found",
                              "usable": False}
            if not bool(ref.get("valid", False)):
                return None, {"status": "missing_reference",
                              "reason": "reference_invalid",
                              "usable": False}
            return ref, {"status": r["status"], "reason": None,
                         "usable": True, "reference_id": r["reference_id"]}
        return None, {"status": r.get("status"), "reason": r.get("missing_reason")
                      or r.get("reason") or "missing_reference",
                      "usable": False, "reference_id": r.get("reference_id")}
    if usage == "in_sample_control":
        if r.get("mapped") and r.get("usable_for_in_sample_control") is True:
            ref = ref_by_id.get(str(r.get("reference_id")))
            if ref is None:
                return None, {"status": "missing_reference",
                              "reason": "mapping_reference_id_not_found",
                              "usable": False}
            return ref, {"status": r["status"], "reason": None,
                         "usable": True, "reference_id": r["reference_id"]}
        return None, {"status": r.get("status"), "reason": r.get("missing_reason")
                      or r.get("reason") or "missing_reference",
                      "usable": False, "reference_id": r.get("reference_id")}
    if usage == "diagnostic_independent":
        if r.get("mapped") and r.get("status") == \
                "mapped_diagnostic_independent_recording_semantics_unverified":
            ref = ref_by_id.get(str(r.get("reference_id")))
            if ref is None:
                return None, {"status": "missing_reference",
                              "reason": "mapping_reference_id_not_found",
                              "usable": False}
            return ref, {"status": r["status"], "reason": None,
                         "usable": True, "reference_id": r["reference_id"]}
        return None, {"status": r.get("status"), "reason": r.get("missing_reason")
                      or r.get("reason") or "missing_reference",
                      "usable": False, "reference_id": r.get("reference_id")}
    raise ValueError(f"Unknown usage {usage!r}")


# ---------------------------------------------------------------------------
# Protocol / leak checks for sequence references
# ---------------------------------------------------------------------------
def reference_setting_metadata(reference, test_subject,
                               test_wear_condition=None,
                               protocol_setting: str = SETTING_DIRECT_LOSO):
    ref = reference or {}
    r_subj, r_wear = _reference_subject_wear(ref) if reference else (None, None)
    is_target = bool(reference is not None and r_subj is not None and
                     str(r_subj) == str(test_subject) and
                     (normalize_wear_condition(test_wear_condition) is None or
                      r_wear == normalize_wear_condition(
                          test_wear_condition)))
    role = _reference_role(ref) if reference else {}
    if protocol_setting == SETTING_DIRECT_LOSO:
        return {
            "setting": SETTING_DIRECT_LOSO,
            "reference_subject": r_subj,
            "reference_wear_condition": r_wear,
            "test_subject": test_subject,
            "is_target_subject_reference": is_target,
            "target_reference_allowed": False,
            "usable_as_input_parameter": False,
            "formal_independent_usable": False,
            "may_enter_training": False,
            "may_enter_encoder": False,
            "may_enter_selection": False,
            "requires_separate_reporting": True,
            "note": "Direct LOSO provides no target-subject independent static "
                    "reference; missing target references stay "
                    "missing_reference and are never borrowed from others.",
        }
    if protocol_setting != SETTING_WITH_TARGET_REFERENCE:
        raise ValueError(f"Unknown protocol_setting {protocol_setting!r}")
    usable = bool(reference is not None and ref.get("valid", False) and is_target)
    formal_usable = bool(usable and role.get("formal_independent"))
    return {
        "setting": SETTING_WITH_TARGET_REFERENCE,
        "reference_subject": r_subj,
        "reference_wear_condition": r_wear,
        "test_subject": test_subject,
        "is_target_subject_reference": is_target,
        "target_reference_allowed": True,
        "usable_as_input_parameter": usable,
        "formal_independent_usable": formal_usable,
        "reference_protocol": role.get("protocol"),
        "analysis_role": role.get("analysis_role"),
        "may_enter_training": False,
        "may_enter_encoder": False,
        "may_enter_selection": False,
        "requires_separate_reporting": True,
        "note": "Explicit cross-subject setting: target subject reference "
                "matched by subject/wear may be used only as the prescribed "
                "input parameter/control; never in training/encoder/selection.",
    }


def validate_no_target_reference_leak(reference, test_subject,
                                      test_wear_condition=None,
                                      purpose: str = "training",
                                      protocol_setting: str = SETTING_DIRECT_LOSO,
                                      train_subjects=None):
    """Reject target reference leaks and formal use of in-sample controls."""
    if reference is None:
        return True
    if purpose not in ("training", "encoder", "selection", "formal_independent",
                       "in_sample_control", "diagnostic", "input"):
        raise ValueError(f"Unknown purpose {purpose!r}")
    r_subj, r_wear = _reference_subject_wear(reference)
    is_target = bool(r_subj is not None and
                     str(r_subj) == str(test_subject) and
                     (normalize_wear_condition(test_wear_condition) is None or
                      r_wear == normalize_wear_condition(
                          test_wear_condition)))
    role = _reference_role(reference)
    if purpose in ("training", "encoder", "selection"):
        if is_target:
            raise ValueError(
                f"Target-subject reference {r_subj!r} must not be used for "
                f"{purpose}; only explicit input treatment parameter/control "
                "under a separate reporting setting")
        if train_subjects is not None and protocol_setting == \
                SETTING_WITH_TARGET_REFERENCE and r_subj not in set(
                    str(s) for s in train_subjects):
            raise ValueError(
                f"Reference subject {r_subj!r} not in source training "
                f"subjects for purpose={purpose}")
        return True
    if purpose in ("formal_independent", "input"):
        if protocol_setting == SETTING_DIRECT_LOSO:
            if is_target:
                raise ValueError(
                    "direct_loso_no_target_reference forbids providing a "
                    "target-subject independent reference")
            return True
        if is_target and not bool(reference.get("valid", False)):
            raise ValueError("invalid reference cannot be used as input")
        if purpose == "formal_independent":
            if not is_target:
                raise ValueError(
                    "target-subject reference must match test_subject; no "
                    "broadcast from other subjects")
            if normalize_wear_condition(test_wear_condition) is not None and \
                    r_wear != normalize_wear_condition(test_wear_condition):
                raise ValueError("reference wear_condition mismatch")
            if not role.get("formal_independent") or not bool(
                    reference.get("formal_independent_reference_eligible",
                                  False)):
                raise ValueError(
                    "in-sample control/diagnostic reference is not a formal "
                    "independent static reference and cannot enter formal "
                    "N_s/N_B main conclusions")
        return True
    if purpose == "in_sample_control":
        if not role.get("in_sample_protocol") and not role.get(
                "diagnostic_independent"):
            raise ValueError("reference is not marked as in_sample_control")
        if not is_target:
            raise ValueError("in-sample control cannot be borrowed from "
                             "another subject/wear")
        return True
    if purpose == "diagnostic":
        if not is_target:
            raise ValueError("diagnostic reference must match subject/wear")
        return True
    return True


# ---------------------------------------------------------------------------
# Output row flattening helpers
# ---------------------------------------------------------------------------
def flatten_reference_for_table(rec: dict) -> dict:
    sel = rec.get("selection") or {}
    src = rec.get("source") or {}
    metrics = sel.get("metrics") or {}
    flat = {
        "reference_id": rec.get("reference_id"),
        "dataset": rec.get("dataset"),
        "subject": rec.get("subject"),
        "wear_condition": rec.get("wear_condition"),
        "group_key": rec.get("group_key"),
        "recording_id": rec.get("recording_id"),
        "instance_id": rec.get("instance_id"),
        "class_name": rec.get("class_name"),
        "is_task_instance": rec.get("is_task_instance"),
        "reference_protocol": rec.get("reference_protocol"),
        "dataset_scope": rec.get("dataset_scope"),
        "analysis_role": rec.get("analysis_role"),
        "valid": rec.get("valid"),
        "status": rec.get("status"),
        "missing_reason": rec.get("missing_reason"),
        "formal_independent_reference_eligible": rec.get(
            "formal_independent_reference_eligible"),
        "independent_of_instance": rec.get("independent_of_instance"),
        "is_formal_independent_static_reference": rec.get(
            "is_formal_independent_static_reference"),
        "semantic_status": rec.get("semantic_status"),
        "semantic_caveat": rec.get("semantic_caveat"),
        "frame_start": rec.get("frame_start"),
        "frame_end": rec.get("frame_end"),
        "time_start_s": rec.get("time_start_s"),
        "time_end_s": rec.get("time_end_s"),
        "check_frame_start": rec.get("check_frame_start"),
        "check_frame_end": rec.get("check_frame_end"),
        "check_time_start_s": rec.get("check_time_start_s"),
        "check_time_end_s": rec.get("check_time_end_s"),
        "native_start": src.get("native_start"),
        "native_hz": src.get("native_hz"),
        "native_time_start_s": rec.get("native_time_start_s"),
        "native_time_end_s": rec.get("native_time_end_s"),
        "task_version": src.get("task_version"),
        "task_card_sha256": src.get("task_card_sha256"),
        "split_group": src.get("split_group"),
        "s": rec.get("s"),
        "s_left": rec.get("s_left"),
        "s_right": rec.get("s_right"),
        "score": sel.get("score"),
        "v_rms_rel_cell_per_s": metrics.get("v_rms_rel_cell_per_s"),
        "a_rms_rel_cell_per_s2": metrics.get("a_rms_rel_cell_per_s2"),
        "lr_asym_rate_max_per_s": metrics.get("lr_asym_rate_max_per_s"),
        "cop_speed_max_diag_per_s": metrics.get("cop_speed_max_diag_per_s"),
        "ratio_v_rms": sel.get("ratio_v_rms"),
        "ratio_a_rms": sel.get("ratio_a_rms"),
        "ratio_lr_asym": sel.get("ratio_lr_asym"),
        "ratio_cop_speed": sel.get("ratio_cop_speed"),
        "seg_valid_fraction": (rec.get("validity") or {}).get(
            "seg_valid_fraction"),
        "check_valid_fraction": (rec.get("validity") or {}).get(
            "check_valid_fraction"),
        "n_qualifying_candidates_recording": rec.get(
            "n_qualifying_candidates_recording"),
        "n_qualifying_candidates_group": rec.get(
            "n_qualifying_candidates_group"),
        "tie_break_key": json.dumps(sel.get("tie_break_key"),
                                    ensure_ascii=False)
        if sel.get("tie_break_key") is not None else None,
    }
    return _as_jsonable(flat)


# ---------------------------------------------------------------------------
# Selected reference record construction / missing record table
# ---------------------------------------------------------------------------
def build_selected_reference_record(selected: dict, F, V,
                                    recording_meta: dict, scope_cfg: dict,
                                    thresholds: dict, selection_cfg: dict,
                                    cfg: dict | None = None,
                                    coords=None, group_info: dict | None = None,
                                    cfg_sha256: str | None = None,
                                    reference_id: str | None = None) -> dict:
    """Build a full sequence reference record from a qualified candidate."""
    if not bool(selected.get("pass_all", False)):
        raise ValueError("selected candidate must satisfy pass_all; missing "
                         "candidates stay missing_reference")
    start, end = int(selected["frame_start"]), int(selected["frame_end"])
    field = compute_reference_field(F, V, start, end)
    if selected.get("s") is not None and np.isfinite(float(selected["s"])):
        if abs(float(selected["s"]) - field["s"]) > 1e-4 * max(
                1.0, abs(field["s"])):
            raise ValueError(
                f"reference field s={field['s']} disagrees with candidate "
                f"metric s={selected['s']}")
    protocol = scope_cfg.get("reference_protocol")
    analysis_role = scope_cfg.get("analysis_role")
    if protocol == REFERENCE_PROTOCOL_IN_SAMPLE:
        status = "selected_in_sample_control"
        is_formal = False
        formal_eligible = False
    elif protocol == REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC:
        status = "selected_diagnostic_independent_recording_fact"
        is_formal = False
        formal_eligible = bool(scope_cfg.get(
            "formal_independent_reference_eligible", False))
    elif protocol == REFERENCE_PROTOCOL_INDEPENDENT_FORMAL:
        status = "selected_independent_reference"
        is_formal = True
        formal_eligible = bool(scope_cfg.get(
            "formal_independent_reference_eligible", True))
    else:
        status = "selected_diagnostic_only"
        is_formal = False
        formal_eligible = False
    hz = float(selected.get("hz", recording_meta.get("native_hz")))
    native_start = recording_meta.get("native_start")
    native_time_start = (float(native_start) + start / hz) \
        if native_start is not None and hz > 0 else None
    native_time_end = (float(native_start) + end / hz) \
        if native_start is not None and hz > 0 else None
    semantic_status = None
    if protocol == REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC:
        semantic_status = (
            "mixed_idle_crouch_sit_knee_activity_neutral_standing_unverified")
    semantic_caveat = recording_meta.get("semantic_caveat") or \
        scope_cfg.get("semantic_caveat")
    metric_keys = REQUIRED_THRESHOLD_KEYS
    metrics = {k: selected.get(k) for k in metric_keys}
    metrics.update({
        "s": selected.get("s"),
        "cellmean": selected.get("cellmean"),
        "s_left": selected.get("s_left"),
        "s_right": selected.get("s_right"),
        "seg_valid_fraction": selected.get("seg_valid_fraction"),
        "check_valid_fraction": selected.get("check_valid_fraction"),
        "n_valid_d1_pairs": selected.get("n_valid_d1_pairs"),
        "n_valid_d2_triples": selected.get("n_valid_d2_triples"),
        "cop_valid_foot_frame_fraction": selected.get(
            "cop_valid_foot_frame_fraction"),
    })
    ratios = {
        "v_rms_rel_cell_per_s": selected.get("ratio_v_rms"),
        "a_rms_rel_cell_per_s2": selected.get("ratio_a_rms"),
        "lr_asym_rate_max_per_s": selected.get("ratio_lr_asym"),
        "cop_speed_max_diag_per_s": selected.get("ratio_cop_speed"),
    }
    tie_key = list(candidate_sort_key(selected))
    source_info = {
        "task_version": recording_meta.get("task_version") or
                        SPECS.TASK_VERSION,
        "task_id": recording_meta.get("task_id"),
        "task_card_path": recording_meta.get("task_card_path"),
        "task_card_sha256": recording_meta.get("task_card_sha256"),
        "task_card_file_sha256": recording_meta.get("task_card_file_sha256"),
        "split_group": recording_meta.get("split_group"),
        "source_group": recording_meta.get("source_group"),
        "reference_relation": recording_meta.get("reference_relation"),
        "source_path": recording_meta.get("source_path"),
        "source_files": recording_meta.get("source_files") or [],
        "source_file_sha256": recording_meta.get("source_file_sha256"),
        "native_hz": hz,
        "sampling_rate_hz": hz,
        "native_start": native_start,
        "native_start_clock": recording_meta.get("native_start_clock"),
        "native_last_timestamp": recording_meta.get(
            "native_last_timestamp"),
        "N_native": recording_meta.get("N_native"),
        "duration_support_sec": recording_meta.get(
            "duration_support_sec"),
        "layout": recording_meta.get("layout"),
        "field_unit": recording_meta.get("field_unit"),
        "raw_unit": recording_meta.get("raw_unit"),
        "area_conversion": recording_meta.get("area_conversion"),
        "source_recording_disjoint_from_har_task_instances": bool(
            recording_meta.get("recording_disjoint_from_har_task_instances",
                               False)),
        "source_instance_is_har_task_instance": bool(
            recording_meta.get("is_task_instance", False)),
    }
    validity = {
        "seg_valid_fraction": selected.get("seg_valid_fraction"),
        "check_valid_fraction": selected.get("check_valid_fraction"),
        "all_cells_valid_J": selected.get("all_cells_valid_J"),
        "n_valid_obs_J": selected.get("n_valid_obs_J"),
        "n_invalid_obs_J": selected.get("n_invalid_obs_J"),
        "n_valid_obs_C": selected.get("n_valid_obs_C"),
        "strict_gap_mask_used": bool(
            recording_meta.get("strict_gap_mask_used", False)),
        "max_interp_gap_sec": recording_meta.get("max_interp_gap_sec"),
        "V_B_all_valid": field["V_B"].all(),
        "V_B_valid_fraction": field["V_B_valid_fraction"],
        "n_valid_obs_field_support": field["n_valid_obs_J"],
    }
    selection_info = {
        "scheme": selection_cfg.get("scheme"),
        "config_version": (cfg or {}).get("config_version"),
        "config_sha256": cfg_sha256,
        "params": {
            k: selection_cfg.get(k) for k in (
                "candidate_duration_sec", "pre_check_sec", "post_check_sec",
                "step_sec", "min_valid_fraction", "require_positive_s",
                "require_all_cells_valid")
        },
        "thresholds": dict(thresholds),
        "scoring": selection_cfg.get("scoring"),
        "score": selected.get("score"),
        "ratios": ratios,
        "metrics": metrics,
        "tie_break_key": tie_key,
        "tie_break_key_names": [
            "score", "frame_start", "frame_end", "dataset",
            "recording_id", "instance_id"],
        "tie_break_rule": (selection_cfg.get("scoring") or {}).get(
            "tie_break"),
        "n_candidates_recording": selected.get("n_candidates_recording"),
        "n_qualifying_candidates_recording": selected.get(
            "n_qualifying_candidates_recording"),
        "n_qualifying_candidates_group": selected.get(
            "n_qualifying_candidates_group"),
        "group_selection": _as_jsonable(group_info or {}),
    }
    base_meta = {
        "reference_id": reference_id,
        "dataset": recording_meta.get("dataset"),
        "subject": normalize_subject(recording_meta.get("subject")),
        "wear_condition": normalize_wear_condition(
            recording_meta.get("wear_condition")),
        "group_key": binding_key_of(recording_meta.get("subject"),
                                    recording_meta.get("wear_condition")),
        "recording_id": recording_meta.get("recording_id") or
                        recording_meta.get("instance_id"),
        "instance_id": recording_meta.get("instance_id"),
        "condition": recording_meta.get("condition") or {},
        "class_name": recording_meta.get("class_name"),
        "class_key": recording_meta.get("class_key"),
        "class_index": recording_meta.get("class_index"),
        "is_task_instance": bool(recording_meta.get("is_task_instance",
                                                    False)),
        "reference_protocol": protocol,
        "dataset_scope": scope_cfg.get("dataset_scope"),
        "analysis_role": analysis_role,
        "is_formal_independent_static_reference": is_formal,
        "formal_independent_reference_eligible": formal_eligible,
        "independent_of_instance": bool(scope_cfg.get(
            "independent_of_instance", False)) and protocol !=
            REFERENCE_PROTOCOL_IN_SAMPLE,
        "independent_reference_eligible": bool(
            formal_eligible and protocol ==
            REFERENCE_PROTOCOL_INDEPENDENT_FORMAL),
        "usable_for_formal_n_s_n_b": bool(
            formal_eligible and protocol ==
            REFERENCE_PROTOCOL_INDEPENDENT_FORMAL),
        "semantic_status": semantic_status,
        "semantic_caveat": semantic_caveat,
        "status": status,
        "missing_reason": None,
        "reason": None,
        "frame_start": start,
        "frame_end": end,
        "check_frame_start": int(selected["check_frame_start"]),
        "check_frame_end": int(selected["check_frame_end"]),
        "time_start_s": float(selected["time_start_s"]),
        "time_end_s": float(selected["time_end_s"]),
        "check_time_start_s": float(selected["check_time_start_s"]),
        "check_time_end_s": float(selected["check_time_end_s"]),
        "duration_s": float(selected["duration_s"]),
        "native_time_start_s": native_time_start,
        "native_time_end_s": native_time_end,
        "n_candidates_scanned_recording": selected.get(
            "n_candidates_recording"),
        "n_qualifying_candidates_recording": selected.get(
            "n_qualifying_candidates_recording"),
        "n_qualifying_candidates_group": selected.get(
            "n_qualifying_candidates_group"),
        "source": source_info,
        "selection": selection_info,
        "validity": validity,
        "units": {
            "field": recording_meta.get("field_unit"),
            "s": recording_meta.get("field_unit"),
        },
    }
    obj = build_reference_object(field["B"], field["V_B"], metadata=base_meta,
                                 coords=coords)
    obj["s_left"] = field["s_left"]
    obj["s_right"] = field["s_right"]
    obj["n_valid_obs_J"] = field["n_valid_obs_J"]
    obj["n_invalid_obs_J"] = field["n_invalid_obs_J"]
    obj["V_B_valid_fraction"] = field["V_B_valid_fraction"]
    if obj.get("valid"):
        obj = assign_reference_id(obj)
        if reference_id:
            obj["reference_id"] = reference_id
    return obj
