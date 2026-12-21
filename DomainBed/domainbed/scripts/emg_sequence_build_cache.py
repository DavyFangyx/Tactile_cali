#!/usr/bin/env python3
"""Build the EMG complete-trial task card, instance index and component cache.

For each included complete MovePort trial (92 healthy main action trials):
  1. load raw 16 x N float64 CSV -> canonical [N,2,8] (left,right) x 8 muscles;
  2. compute all native 2000 Hz physical EMG objects and float64 physical
     identities on the complete native trial;
  3. adapt continuous time curves to fixed T (default 1024) by
     scipy.signal.resample; keep static/low-dimensional objects unexpanded;
     adapt spectral objects from the native complete-trial spectrum onto the
     fixed frequency grid (never from a time-compressed 1024 waveform);
  4. optionally build Stage-2 treated component caches (native treatment
     before adaptation), recording explicit restoration checks and
     missing_reference/not_applicable states without fabricating references;
  5. write manifest/meta/refs/sensor/instances JSON and native operator checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# Ensure DomainBed package import works when run as a script.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_DOMAINBED = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _DOMAINBED not in sys.path:
    sys.path.insert(0, _DOMAINBED)

from domainbed import emg_sequence_components as COMP
from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_operators as OPS
from domainbed import emg_sequence_specs as SPECS
from domainbed import emg_sequence_treatments as TR

DEFAULT_OUT = os.path.abspath(os.path.join(
    SD.PROJECT_ROOT, "experiments", "emg_full_sequence_har_20261220"))

# Default Stage-2 component x treatment jobs (matches old EMG run plan,
# reinterpreted on complete native trial objects before adaptation).
DEFAULT_STAGE2_JOBS = [
    {"component_id": "wave.centered", "treatment_id": "N_cur_rms"},
    {"component_id": "wave.centered", "treatment_id": "N_group_left"},
    {"component_id": "wave.centered", "treatment_id": "N_group_right"},
    {"component_id": "wave.raw", "treatment_id": "N_dc"},
    {"component_id": "wave.raw", "treatment_id": "N_group_right"},
    {"component_id": "spec.p", "treatment_id": "N_spec_total"},
    {"component_id": "spec.p", "treatment_id": "N_group_left"},
    {"component_id": "spec.S", "treatment_id": "N_spec_total"},
    {"component_id": "spec.D", "treatment_id": "N_group_left"},
    {"component_id": "spec.q", "treatment_id": "N_group_left"},
    {"component_id": "env.e", "treatment_id": "N_group_left"},
    {"component_id": "amp.a", "treatment_id": "N_ref_amp"},
    {"component_id": "env.e", "treatment_id": "N_ref_baseline"},
    {"component_id": "spec.q", "treatment_id": "N_ref_q"},
]


def _load_jobs(path):
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return list(d.get("jobs", d if isinstance(d, list) else []))
    return list(DEFAULT_STAGE2_JOBS)


def _worker(task):
    idx = int(task["index"])
    rec = task["record"]
    T = int(task["T"])
    components = list(task["components"])
    job_keys = list(task["treatment_jobs"])
    compute_roundtrip = bool(task["compute_roundtrip"])
    out = {"index": idx, "instance_id": rec["instance_id"]}
    trial = SD.load_trial(rec, project_root=task["project_root"])
    r = trial["r"]
    nm = dict(trial["meta"])
    # trial-level exact constant mask
    const_mask = np.asarray(nm["constant_zero_variance"], dtype=bool)
    ops = OPS.compute_native_emg(r, constant_mask=const_mask,
                                 fs_hz=SPECS.FS_HZ)
    native = COMP.compute_native_components(ops)
    # ---------------- N0 component adaptation ----------------
    comp_adapted = {}
    comp_meta = {}
    op_metrics = ops["operator_metrics"]
    for cid in components:
        item = native[cid]
        spec = item["spec"]
        ad = COMP.adapt_component_result(
            cid, spec, item["X"], item["V"], nm, T, ops=ops,
            compute_roundtrip=(compute_roundtrip and
                               cid == "wave.centered"))
        # For untreated q, active mask is q_defined; adapt used Vn = V from
        # native item (broadcast q_defined) which is correct.
        Xa = ad.get("X_adapted")
        Va = ad.get("V_adapted")
        if ad.get("adapted_available") and Xa is not None:
            comp_adapted[cid] = (np.asarray(Xa, dtype=np.float32),
                                 np.asarray(Va, dtype=bool))
        else:
            # allocate empty shape placeholder so cache alignment is explicit
            shp = COMP.adapted_shape_for(cid, T)
            comp_adapted[cid] = (np.zeros(shp, dtype=np.float32),
                                 np.zeros(shp, dtype=bool))
        # Store per-instance component adaptation summary (compact).
        sm = {
            "status": ad.get("status"),
            "adapted_available": bool(ad.get("adapted_available")),
            "adaptation_policy": ad.get("adaptation_policy"),
            "native_shape": list(ad.get("native_shape", [])),
            "adapted_shape": ad.get("adapted_shape"),
            "fft_used": bool(ad.get("fft_used", False)),
            "reason": ad.get("reason"),
        }
        if "resample_diagnostics" in ad:
            sm["resample_diagnostics"] = ad["resample_diagnostics"]
        if "spectral_adaptation_diagnostics" in ad:
            sm["spectral_adaptation_diagnostics"] = ad[
                "spectral_adaptation_diagnostics"]
        comp_meta[cid] = sm

    # ---------------- Stage-2 treatment caches ----------------
    treat_adapted = {}
    treat_meta = {}
    for job in job_keys:
        cid = job["component_id"]
        tid = job["treatment_id"]
        key = f"{cid}__{tid}"
        st, reason = TR.applicability(cid, tid)
        if st in ("not_applicable", "missing_reference"):
            treat_meta[key] = {
                "component_id": cid, "treatment_id": tid,
                "applicability_status": st, "reason": reason,
                "adapted_available": False, "treatment_status": st,
                "missing_reference": tid in TR.REFERENCE_REQUIRED,
                "no_reference_fabricated": tid in TR.REFERENCE_REQUIRED,
            }
            continue
        item = native[cid]
        spec = item["spec"]
        res = TR.apply_treatment(tid, cid, item["X"], item["V"], spec,
                                 ops=ops, params=job.get("params"))
        status = res.get("status")
        restored_ok = None
        restore_err = None
        restore_checked = False
        if res.get("X_tilde") is not None:
            try:
                rst = TR.restore_treatment(
                    tid, cid, res["X_tilde"], res.get("refs") or {},
                    res.get("V_tilde"), spec=spec, ops=ops)
                restore_checked = True
                if rst.get("X") is not None:
                    orig = np.asarray(item["X"])
                    recX = np.asarray(rst["X"])
                    if recX.shape == orig.shape:
                        if np.iscomplexobj(recX) or np.iscomplexobj(orig):
                            diff = np.abs(recX.astype(np.complex128) -
                                          orig.astype(np.complex128))
                        else:
                            diff = np.abs(recX.astype(np.float64) -
                                          orig.astype(np.float64))
                        vm = np.asarray(item["V"], dtype=bool)
                        d = diff[vm] if vm.any() else diff.reshape(-1)
                        d = d[np.isfinite(d)]
                        restore_err = float(d.max()) if d.size else 0.0
                        restored_ok = bool(restore_err <= 1e-6)
            except Exception as exc:
                treat_meta[key] = {
                    **treat_meta.get(key, {}),
                    "component_id": cid, "treatment_id": tid,
                    "treatment_status": status,
                    "restore_exception": str(exc),
                }
        if res.get("X_tilde") is not None:
            meta_adapt = dict(nm)
            if cid.startswith("spec."):
                meta_adapt["spectral_meta"] = {
                    "f_nat": np.asarray(ops["freq_hz"], dtype=np.float64),
                    "delta_f_nat": float(ops["delta_f_hz"]),
                    "n_fft": int(ops["n_fft"]),
                    "n_freq": int(ops["n_freq"]),
                }
            ad = COMP.adapt_component_result(
                cid, spec, res["X_tilde"], res["V_tilde"], meta_adapt, T,
                ops=(ops if cid == "spec.phase" else None),
                compute_roundtrip=False)
            if ad.get("adapted_available") and ad.get("X_adapted") is not None:
                treat_adapted[key] = (
                    np.asarray(ad["X_adapted"], dtype=np.float32),
                    np.asarray(ad["V_adapted"], dtype=bool))
            treat_meta[key] = {
                "component_id": cid, "treatment_id": tid,
                "treatment_status": status,
                "treatment_applied": bool(res.get("applied")),
                "treatment_identity": bool(res.get("identity")),
                "treatment_reason": res.get("reason"),
                "formula": res.get("formula"),
                "restore": res.get("restore"),
                "adapted_available": bool(ad.get("adapted_available")),
                "adaptation_status": ad.get("status"),
                "adaptation_policy": ad.get("adaptation_policy"),
                "native_signature_plus_treated_shape":
                    list(res.get("X_tilde").shape),
                "adapted_shape": ad.get("adapted_shape"),
                "fft_used": bool(ad.get("fft_used", False)),
                "native_restoration_checked": bool(restore_checked),
                "native_restoration_exact": restored_ok,
                "native_restoration_max_abs_error": restore_err,
                "restore_formula":
                    (res.get("restore") or {}).get("formula"),
                "removed_quantity_keys":
                    list((res.get("removed") or {}).keys()),
                "reference_source": None,
                "missing_reference": False,
                "treatment_meta_summary": {
                    "removed_quantities":
                        (res.get("meta") or {}).get("removed_quantities"),
                    "output_unit":
                        (res.get("meta") or {}).get("output_unit"),
                    "applicability_reason":
                        (res.get("meta") or {}).get("applicability_reason"),
                    "removed_group_name":
                        (res.get("meta") or {}).get("removed_group_name"),
                    "degenerate_rule":
                        (res.get("meta") or {}).get("degenerate_rule"),
                },
                "spectral_adaptation_diagnostics":
                    ad.get("spectral_adaptation_diagnostics"),
            }
        else:
            treat_meta[key] = {
                "component_id": cid, "treatment_id": tid,
                "treatment_status": status,
                "treatment_applied": False,
                "reason": res.get("reason"),
                "adapted_available": False,
                "missing_reference": tid in TR.REFERENCE_REQUIRED,
            }

    # ---------------- spectral + adaptation-order diagnostics ---
    x_adapted_wave = comp_adapted["wave.centered"][0] \
        if "wave.centered" in comp_adapted else None
    spec_ad = comp_meta.get("spec.q", {}).get(
        "spectral_adaptation_diagnostics")
    order_diag = COMP.adaptation_order_diagnostics(
        ops, nm, T, x_adapted_wave=x_adapted_wave,
        spec_adapt={"spectral_adaptation_diagnostics": spec_ad})
    # For metadata: estimate raw/centered waveform adaptation diagnostics
    wave_diag = comp_meta.get("wave.centered", {}).get("resample_diagnostics")
    # refs per instance (small)
    st = ops["status"]
    const = np.asarray(st["constant_zero_variance"], dtype=bool)
    zero_act = np.asarray(st["zero_activation"], dtype=bool)
    degen = np.asarray(st["degenerate_zero_amplitude"], dtype=bool)
    code = np.zeros((2, 8), dtype=np.int8)
    code[zero_act] = 1
    code[const] = 2
    mu = np.asarray(ops["mu"], dtype=np.float64)
    const_vals = np.full((2, 8), np.nan, dtype=np.float64)
    if np.any(const):
        const_vals[const] = mu[const]
    A = np.asarray(ops["A"], dtype=np.float64)
    a = np.asarray(ops["a"], dtype=np.float64)
    active_ch = ~degen
    a_mean_active = (float(np.mean(a[active_ch])) if np.any(active_ch)
                     else float("nan"))
    p2r = np.asarray(ops["peak_to_rms"], dtype=np.float64)
    p2r_mean = (float(np.nanmean(p2r)) if np.any(np.isfinite(p2r))
                else float("nan"))
    asym = np.asarray(ops["asym"], dtype=np.float64)
    asym_mean = (float(np.nanmean(asym)) if np.any(np.isfinite(asym))
                 else float("nan"))
    refs = {
        "constant_zero_variance": const,
        "zero_activation": zero_act,
        "degenerate_zero_amplitude": degen,
        "channel_status_code": code,
        "native_mu": mu,
        "constant_value_uV": const_vals,
        "phase_undefined_count":
            np.sum(~np.asarray(st["phase_defined"], dtype=bool),
                   axis=0).astype(np.int32),
        "phase_defined_count":
            np.sum(np.asarray(st["phase_defined"], dtype=bool),
                   axis=0).astype(np.int32),
        "A_tot_defined": bool(st["A_tot_defined"]),
        "A_tot_all16": float(ops["A_tot_all16"]),
        "high_abs_flag_any": bool(ops["diagnostics"]["high_abs_any"]),
        "high_abs_sample_count": int(
            ops["diagnostics"]["high_abs_sample_count"]),
        # Physical readout targets (complete-trial reliable derived quantities)
        "total_power_A_tot": np.asarray([ops["A_tot"]], dtype=np.float64),
        "rms_mean_active_channel": np.asarray(
            [a_mean_active], dtype=np.float64),
        "peak_to_rms_mean_active": np.asarray([p2r_mean], dtype=np.float64),
        "left_right_asym_mean_muscle": np.asarray(
            [asym_mean], dtype=np.float64),
        "physical_target_names": np.asarray(
            ["total_power_A_tot", "rms_mean_active_channel",
             "peak_to_rms_mean_active", "left_right_asym_mean_muscle"]),
    }
    meta = {
        "N_native": int(nm["N_native"]),
        "native_hz": float(nm["native_hz"]),
        "native_start": float(nm["native_start"]),
        "native_last_timestamp": float(nm["native_last_timestamp"]),
        "duration_support_sec": float(nm["duration_support_sec"]),
        "endpoint_difference_sec": float(nm["endpoint_difference_sec"]),
        "native_valid_all": True,
        "native_valid_fraction": 1.0,
        "constant_indices": [[int(i), int(j)] for i, j in
                             np.argwhere(const).tolist()],
        "zero_activation_indices": [[int(i), int(j)] for i, j in
                                    np.argwhere(zero_act).tolist()],
        "n_constant_channels": int(np.count_nonzero(const)),
        "high_abs_sample_count": int(
            ops["diagnostics"]["high_abs_sample_count"]),
        "high_abs_any": bool(ops["diagnostics"]["high_abs_any"]),
        "source_metadata": nm["source_metadata"],
        "raw_wave_resample_diagnostics": wave_diag,
        "spectral_adaptation_diagnostics":
            comp_meta.get("spec.q", {}).get(
                "spectral_adaptation_diagnostics"),
        "adaptation_order_diagnostics": order_diag,
        "component_adaptation_status": {
            cid: {"status": comp_meta[cid]["status"],
                  "adapted_available": comp_meta[cid]["adapted_available"],
                  "adapted_shape": comp_meta[cid]["adapted_shape"]}
            for cid in comp_meta},
        "native_operator_checks_all_passed": bool(
            all(float(v) <= 1e-4 for k, v in op_metrics.items()
                if k.endswith("__max_abs_err")) and
            int(op_metrics.get(
                "phase_undefined_consistency__n_fail", 0)) == 0),
        "operator_metric_keys": sorted(op_metrics.keys()),
    }
    out.update({
        "meta": meta,
        "component_adapted": comp_adapted,
        "component_meta": comp_meta,
        "treatment_adapted": treat_adapted,
        "treatment_meta": treat_meta,
        "op_metrics": op_metrics,
        "refs": refs,
    })
    return out


def _meta_array_specs(records):
    return None


def build_cache(args):
    out_dir = os.path.abspath(args.out_dir)
    cache_dir = os.path.abspath(args.cache_dir or os.path.join(
        out_dir, "cache", f"{SPECS.DATASET}_T{int(args.T)}"))
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    # 1) Task card / instance index / excluded/missing artifacts
    art = SD.write_instance_artifacts(
        out_dir, project_root=args.project_root,
        compute_sha256=not args.no_source_sha256)
    rec_info = SD.build_instance_records(args.project_root,
                                         include_excluded=True)
    records = list(rec_info["included"])
    if args.max_instances:
        records = records[:int(args.max_instances)]
    n = len(records)
    components = list(args.components) if args.components else list(
        COMP.ALL_COMPONENTS)
    for cid in components:
        if cid not in COMP.COMPONENT_SPECS:
            raise KeyError(f"unknown component {cid}")
    jobs = _load_jobs(args.stage2_jobs_json)
    job_keys = []
    for j in jobs:
        cid, tid = j["component_id"], j["treatment_id"]
        if cid not in COMP.COMPONENT_SPECS:
            raise KeyError(f"stage2 job unknown component {cid}")
        TR.normalize_treatment_id(tid)
        job_keys.append({"component_id": cid, "treatment_id": tid})
    # Write a copy of stage2 job plan used in build.
    SD.write_json(os.path.join(out_dir, "configs",
                               "emg_sequence_stage2_jobs_used.json"), {
        "schema": "emg_sequence_stage2_jobs/v1",
        "jobs": job_keys,
        "rule": "native object -> treatment on complete native trial -> "
                "structure adaptation; missing_reference/not_applicable "
                "statuses explicit, no fabricated references",
    })

    t0 = time.time()
    tasks = []
    for i, rec in enumerate(records):
        tasks.append({
            "index": i, "record": rec, "T": int(args.T),
            "components": components, "treatment_jobs": job_keys,
            "compute_roundtrip": bool(args.compute_roundtrip),
            "project_root": os.path.abspath(args.project_root),
        })
    print(f"[EMG cache] building {n} complete-trial instances, "
          f"{len(components)} components, {len(job_keys)} stage2 jobs, "
          f"workers={args.workers}", flush=True)
    results = [None] * n
    workers = max(1, int(args.workers))
    if workers == 1 or n == 1:
        for task in tasks:
            res = _worker(task)
            results[res["index"]] = res
            if res["index"] % 5 == 0 or res["index"] == n - 1:
                print(f"  [{res['index']+1}/{n}] {time.time()-t0:.1f}s",
                      flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(workers, n)) as ex:
            futs = {ex.submit(_worker, t): t["index"] for t in tasks}
            done = 0
            for fut in as_completed(futs):
                res = fut.result()
                results[res["index"]] = res
                done += 1
                if done % 5 == 0 or done == n:
                    print(f"  [{done}/{n}] {time.time()-t0:.1f}s",
                          flush=True)
    if any(r is None for r in results):
        raise RuntimeError("cache worker results missing")
    # 2) Save component arrays
    comp_root = os.path.join(cache_dir, "components")
    os.makedirs(comp_root, exist_ok=True)
    comp_entries = OrderedDict()
    for cid in components:
        safe = cid.replace("/", "_").replace(".", "_")
        cdir = os.path.join(comp_root, safe)
        os.makedirs(cdir, exist_ok=True)
        sample = results[0]["component_adapted"][cid][0]
        shape = (n,) + tuple(sample.shape)
        X = np.empty(shape, dtype=np.float32)
        V = np.empty(shape, dtype=np.uint8)
        for r_i, res in enumerate(results):
            Xa, Va = res["component_adapted"][cid]
            if Xa.shape != sample.shape:
                raise ValueError(f"{cid} instance shape mismatch "
                                 f"{Xa.shape} vs {sample.shape}")
            X[r_i] = Xa
            V[r_i] = Va.astype(np.uint8)
        np.save(os.path.join(cdir, "X.npy"), X)
        np.save(os.path.join(cdir, "V.npy"), V)
        spec = dict(COMP.COMPONENT_SPECS[cid])
        spec["shape"] = list(sample.shape)
        spec["adapted_shape"] = list(sample.shape)
        spec["dtype"] = "float32"
        if spec["adaptation_policy"] == "continuous_fft_resample_time":
            spec["adapted_dt_sec_formula"] = "duration_support_sec / target_T"
            spec["effective_hz_formula"] = "target_T / duration_support_sec"
        if spec["adaptation_policy"] == "spectral_fixed_frequency_grid":
            spec["frequency_axis"] = {
                "grid_name": SPECS.SPECTRAL_FIXED_GRID_NAME,
                "n_points": int(args.T),
                "f_min_hz": SPECS.SPECTRAL_GRID_F_MIN_HZ,
                "f_max_hz": SPECS.SPECTRAL_GRID_F_MAX_HZ,
                "spacing_hz": float(
                    (SPECS.SPECTRAL_GRID_F_MAX_HZ -
                     SPECS.SPECTRAL_GRID_F_MIN_HZ) / (int(args.T) - 1)),
                "coordinate_formula":
                    "f_j = j * 1000 / (T - 1), j=0..T-1",
                "axis_role": "frequency_hz",
            }
        spec.update({
            "component_id": cid,
            "path": os.path.join("components", safe),
            "X_file": "X.npy", "V_file": "V.npy",
            "n_instances": int(n),
            "n_valid_elements": int(V.astype(bool).sum()),
            "n_total_elements": int(V.size),
            "n_adapted_available": int(sum(
                1 for r in results
                if r["component_meta"][cid]["adapted_available"])),
            "params": {
                "fs_hz": SPECS.FS_HZ,
                "zero_rms_threshold": SPECS.ZERO_RMS_THRESHOLD,
                "epsilon_uV": SPECS.EPSILON_UV,
                "high_abs_threshold_uV": SPECS.HIGH_ABS_THRESHOLD_UV,
                "env_window_ms": SPECS.ENV_WINDOW_MS,
                "env_window_samples": SPECS.ENV_WINDOW_SAMPLES,
                "env_left_offset": SPECS.ENV_LEFT_OFFSET,
                "target_T": int(args.T),
            },
        })
        comp_entries[cid] = spec
    # 3) Save treatment arrays (only applicable/adaptable keys)
    treat_root = os.path.join(cache_dir, "treatments")
    os.makedirs(treat_root, exist_ok=True)
    treat_entries = OrderedDict()
    all_keys = [f"{j['component_id']}__{j['treatment_id']}"
                for j in job_keys]
    for key in all_keys:
        cid, tid = key.split("__", 1)
        # Aggregate per-instance metadata
        statuses = [results[i]["treatment_meta"].get(key, {}) for i in range(n)]
        first = next((s for s in statuses if s), {})
        globally_not = all(
            s.get("applicability_status") in ("not_applicable",
                                              "missing_reference")
            for s in statuses)
        adapted_present = [key in results[i]["treatment_adapted"]
                           for i in range(n)]
        entry = {
            "component_id": cid, "treatment_id": tid,
            "key": key,
            "adaptation_policy":
                COMP.COMPONENT_SPECS[cid]["adaptation_policy"],
            "applicability_status":
                first.get("applicability_status",
                          "applied") if globally_not else "applied",
            "treatment_status": first.get("treatment_status"),
            "reason": first.get("reason"),
            "missing_reference": bool(first.get("missing_reference",
                                                tid in TR.REFERENCE_REQUIRED)),
            "n_instances": int(n),
            "n_adapted_available": int(sum(adapted_present)),
            "has_adapted_cache": bool(any(adapted_present)),
            "restoration_checked_count": int(sum(
                1 for s in statuses
                if s.get("native_restoration_checked"))),
            "restoration_exact_count": int(sum(
                1 for s in statuses if s.get("native_restoration_exact"))),
            "restoration_max_abs_error_max": (
                float(max(s["native_restoration_max_abs_error"]
                          for s in statuses
                          if s.get("native_restoration_max_abs_error")
                          is not None))
                if any(s.get("native_restoration_max_abs_error") is not None
                       for s in statuses) else None),
            "restore_formula": first.get("restore_formula"),
            "formula": first.get("formula"),
            "removed_quantity_keys": first.get("removed_quantity_keys"),
            "reference_source": None,
            "per_instance_status_counts": {
                str(k): int(v) for k, v in
                __import__("collections").Counter(
                    str(s.get("treatment_status")) for s in statuses).items()},
            "per_instance_adaptation_status_counts": {
                str(k): int(v) for k, v in
                __import__("collections").Counter(
                    str(s.get("adaptation_status")) for s in statuses).items()},
        }
        if any(adapted_present):
            sample_shape = None
            for i in range(n):
                if key in results[i]["treatment_adapted"]:
                    sample_shape = results[i]["treatment_adapted"][key][0].shape
                    break
            # Some instances may be unavailable (e.g. adaptation partial
            # validity); keep fixed adapted shape placeholder zeros with V=0.
            shape = (n,) + tuple(sample_shape)
            X = np.zeros(shape, dtype=np.float32)
            V = np.zeros(shape, dtype=np.uint8)
            for i in range(n):
                if key in results[i]["treatment_adapted"]:
                    Xa, Va = results[i]["treatment_adapted"][key]
                    if Xa.shape != sample_shape:
                        raise ValueError(
                            f"treatment {key} shape mismatch {Xa.shape} vs "
                            f"{sample_shape}")
                    X[i] = Xa
                    V[i] = Va.astype(np.uint8)
            safe = key.replace("/", "_").replace(".", "_")
            tdir = os.path.join(treat_root, safe)
            os.makedirs(tdir, exist_ok=True)
            np.save(os.path.join(tdir, "X.npy"), X)
            np.save(os.path.join(tdir, "V.npy"), V)
            entry.update({
                "path": os.path.join("treatments", safe),
                "X_file": "X.npy", "V_file": "V.npy",
                "shape": list(sample_shape),
                "dtype": "float32",
                "n_valid_elements": int(V.astype(bool).sum()),
                "n_total_elements": int(V.size),
            })
        treat_entries[key] = entry
    # 4) meta.npz, refs.npz, sensor.npz
    ids = np.asarray([r["instance_id"] for r in records], dtype="<U128")
    y = np.asarray([int(r["label"]) for r in records], dtype=np.int64)
    label_name = np.asarray([r["label_name"] for r in records], dtype="<U16")
    tactile_label = np.asarray([int(r["tactile_label_id"])
                                for r in records], dtype=np.int64)
    class_name = np.asarray([r["class_name"] for r in records], dtype="<U16")
    subject = np.asarray([r["subject"] for r in records], dtype="<U16")
    subject_int = np.asarray([int(r["subject_int"])
                              for r in records], dtype=np.int64)
    condition = np.asarray([r["condition"] for r in records], dtype="<U16")
    trial = np.asarray([r["trial"] for r in records], dtype="<U16")
    session = np.asarray([r["session"] for r in records], dtype="<U16")
    recording_id = np.asarray([r["recording_id"]
                               for r in records], dtype="<U64")
    split_group = np.asarray([r["split_group"]
                              for r in records], dtype="<U128")
    wear_condition = np.asarray(["not_recorded"] * n, dtype="<U32")
    N_native = np.asarray([results[i]["meta"]["N_native"]
                           for i in range(n)], dtype=np.int64)
    duration = np.asarray([results[i]["meta"]["duration_support_sec"]
                           for i in range(n)], dtype=np.float64)
    sha_by_id = {row["instance_id"]: (row.get("source_sha256") or "")
                 for row in art["index_rows"]}
    meta_arrays = {
        "instance_id": ids, "y": y, "label": y, "label_id": y,
        "label_name": label_name, "tactile_label_id": tactile_label,
        "class_name": class_name, "class_key": class_name,
        "class_index": y, "subject": subject, "subject_int": subject_int,
        "domain": subject, "condition": condition, "session": session,
        "trial": trial, "recording_id": recording_id,
        "split_group": split_group, "wear_condition": wear_condition,
        "N_native": N_native, "native_hz":
            np.full(n, SPECS.FS_HZ, dtype=np.float64),
        "native_start": np.zeros(n, dtype=np.float64),
        "native_last_timestamp":
            np.asarray([results[i]["meta"]["native_last_timestamp"]
                        for i in range(n)], dtype=np.float64),
        "duration_support_sec": duration,
        "endpoint_difference_sec":
            np.asarray([results[i]["meta"]["endpoint_difference_sec"]
                        for i in range(n)], dtype=np.float64),
        "target_T": np.full(n, int(args.T), dtype=np.int64),
        "effective_hz": np.asarray(
            [float(int(args.T) / d) for d in duration], dtype=np.float64),
        "resample_method": np.asarray(
            [SPECS.RESAMPLE_METHOD] * n, dtype="<U64"),
        "native_valid_fraction": np.ones(n, dtype=np.float64),
        "constant_channel_count":
            np.asarray([results[i]["meta"]["n_constant_channels"]
                        for i in range(n)], dtype=np.int64),
        "high_abs_sample_count":
            np.asarray([results[i]["meta"]["high_abs_sample_count"]
                        for i in range(n)], dtype=np.int64),
        "high_abs_any": np.asarray(
            [results[i]["meta"]["high_abs_any"] for i in range(n)],
            dtype=bool),
        "source_path": np.asarray([r["source_rel_path"]
                                   for r in records], dtype="<U128"),
        "source_sha256": np.asarray(
            [sha_by_id.get(r["instance_id"], "") for r in records],
            dtype="<U80"),
    }
    np.savez(os.path.join(cache_dir, "meta.npz"), **meta_arrays)
    ref_keys = sorted(results[0]["refs"].keys())
    refs_arrays = {}
    for k in ref_keys:
        sample = results[0]["refs"][k]
        if k == "physical_target_names":
            refs_arrays[k] = np.asarray(sample, dtype="<U64")
            continue
        sample_arr = np.asarray(sample)
        shape = (n,) + sample_arr.shape
        dtype = bool if sample_arr.dtype == bool else (
            np.int32 if sample_arr.dtype == np.int32 else np.float64)
        if sample_arr.dtype == np.int8:
            dtype = np.int8
        arr = np.zeros(shape, dtype=dtype)
        for i in range(n):
            arr[i] = np.asarray(results[i]["refs"][k])
        refs_arrays[k] = arr
    np.savez(os.path.join(cache_dir, "refs.npz"), **refs_arrays)
    # sensor metadata + fixed frequency grid
    f_tgt, w_tgt, h_tgt = OPS.target_frequency_grid(int(args.T))
    sensor = {
        "dataset": SPECS.DATASET, "modality": "EMG",
        "unit": "uV (source values); uV^2 mean-square; uV^2/Hz PSD",
        "fs_hz": SPECS.FS_HZ, "dt_s": SPECS.DT_S,
        "canonical_shape": [2, 8],
        "side_order": list(SPECS.SIDE_ORDER),
        "muscle_order": list(SPECS.MUSCLE_ORDER),
        "channel_names_flat16": list(SPECS.CANONICAL_FLAT_CHANNEL_ORDER),
        "raw_channel_names_row_order": list(SPECS.RAW_CHANNEL_NAMES),
        "canonical_flat_to_raw_row":
            list(SPECS.CANONICAL_FLAT_TO_RAW_ROW),
        "muscle_group_masks_flat16": SPECS.MUSCLE_GROUP_MASKS_FLAT16,
        "time_axis_native": "sample indices n=0..N_native-1, t_n=n/2000 s",
        "time_adaptation": "scipy.signal.resample to fixed T along complete "
                           "time axis",
        "target_T": int(args.T),
        "frequency_grid": {
            "name": SPECS.SPECTRAL_FIXED_GRID_NAME,
            "n_points": int(args.T),
            "f_min_hz": SPECS.SPECTRAL_GRID_F_MIN_HZ,
            "f_max_hz": SPECS.SPECTRAL_GRID_F_MAX_HZ,
            "spacing_hz": float(h_tgt),
            "endpoints_inclusive": True,
            "cell_weight_sum_hz": float(np.sum(w_tgt)),
        },
        "reference_status": {
            "rest_noise_reference": "missing_reference",
            "steady_activation_reference": "missing_reference",
            "mvc_reference": "missing_reference",
            "fixed_reference_amplitude": "missing_reference",
            "fixed_reference_spectrum": "missing_reference",
            "fixed_reference_envelope": "missing_reference",
            "rule": "no external rest/MVC/fixed reference registered in EMG "
                    "v1; still is a posture condition, not rest; no zero "
                    "reference fabricated",
        },
        "physical_note": "raw source values in uV; RMS/mean-square are "
                         "signal amplitude descriptors, not muscle force",
    }
    np.savez(
        os.path.join(cache_dir, "sensor.npz"),
        channel_names_flat16=np.asarray(
            SPECS.CANONICAL_FLAT_CHANNEL_ORDER),
        raw_channel_names_row_order=np.asarray(SPECS.RAW_CHANNEL_NAMES),
        channel_names_canonical_2d=np.asarray(
            [f"L_{m}" for m in SPECS.MUSCLE_ORDER] +
            [f"R_{m}" for m in SPECS.MUSCLE_ORDER]),
        side_order=np.asarray(SPECS.SIDE_ORDER),
        muscle_order=np.asarray(SPECS.MUSCLE_ORDER),
        canonical_flat_to_raw_row=np.asarray(
            SPECS.CANONICAL_FLAT_TO_RAW_ROW, dtype=np.int64),
        muscle_group_names=np.asarray(
            list(SPECS.MUSCLE_GROUP_MASKS_FLAT16.keys())),
        muscle_group_masks=np.asarray(
            [SPECS.MUSCLE_GROUP_MASKS_FLAT16[k]
             for k in SPECS.MUSCLE_GROUP_MASKS_FLAT16], dtype=np.uint8),
        frequency_grid_hz=f_tgt.astype(np.float64),
        frequency_grid_cell_weights_hz=w_tgt.astype(np.float64),
        frequency_grid_spacing_hz=np.asarray([h_tgt], dtype=np.float64),
    )
    # 5) Operator checks & adaptation diagnostics compact npz
    op_metric_keys = sorted(results[0]["op_metrics"].keys())
    op_npz = {}
    for k in op_metric_keys:
        op_npz[k] = np.asarray([results[i]["op_metrics"][k]
                                for i in range(n)], dtype=np.float64)
    op_checks_dir = os.path.join(out_dir, "operator_checks")
    os.makedirs(op_checks_dir, exist_ok=True)
    np.savez(os.path.join(op_checks_dir, "native_operator_metrics.npz"),
             **op_npz)
    # aggregate checks (numeric relations should have tiny error; n_fail only
    # counts excluded/degenerate channels for some relations)
    op_summary = {}
    for k in op_metric_keys:
        arr = op_npz[k]
        if k.endswith("__max_abs_err"):
            op_summary[k] = {"max": float(np.nanmax(arr)) if arr.size else None,
                             "mean": float(np.nanmean(arr)) if arr.size else None}
        elif k.endswith("__n_fail"):
            op_summary[k] = {"total": int(np.sum(arr)),
                             "max_per_instance": int(np.max(arr)) if arr.size else 0}
        elif k.endswith("__n_valid"):
            op_summary[k] = {"total": int(np.sum(arr))}
    num_err_keys = [k for k in op_metric_keys if k.endswith("__max_abs_err")]
    numeric_identity_all_within_tol = bool(all(
        op_npz[k].size and np.nanmax(op_npz[k]) <= 1e-4
        for k in num_err_keys))
    phase_mismatch = op_summary.get(
        "phase_undefined_consistency__n_fail", {}).get("total", 0)
    op_summary_doc = {
        "schema": SPECS.OPERATOR_SCHEMA,
        "dataset": SPECS.DATASET,
        "task_version": SPECS.TASK_VERSION,
        "n_instances_checked": int(n),
        "native_operator_metrics_file":
            "operator_checks/native_operator_metrics.npz",
        "relations": [
            "r_mu_x", "raw_rms_square_mu2_plus_A", "x_a_u", "p_A_q",
            "p_phase_to_x", "D_to_x", "e_xi_to_x", "p_Atot_pi_q",
            "A_from_LR_UD", "x_group_left_split", "x_group_right_split",
            "parseval_p_A", "psd_S_p_relation", "psd_parseval_S_A",
            "eta_sum_one", "phase_undefined_consistency",
        ],
        "numeric_identity_all_within_1e-4_abs": (
            numeric_identity_all_within_tol),
        "numeric_identity_tolerance_note": (
            "complete-trial float64 identities; 1e-4 absolute tolerance on "
            "uV^2-scaled relations (signal amplitudes ~1e3 uV, mean-square "
            "~1e6 uV^2 so float64 roundoff ~1e-6 absolute); relative to "
            "signal scale this is ~1e-12; synthetic/unit checks use tighter "
            "scaled tolerances"),
        "phase_undefined_mismatch_total": int(phase_mismatch),
        "summary": op_summary,
        "note": "all identities computed in float64 on complete native trial "
                "sequence before any length adaptation; n_fail for x_a_u / "
                "p_A_q / p_Atot_pi_q counts excluded degenerate/constant "
                "channels, not numerical mismatches",
    }
    SD.write_json(os.path.join(op_checks_dir,
                               "native_operator_checks_summary.json"),
                  op_summary_doc)
    # Adaptation diagnostics compact arrays from component meta
    adapt_diag = {}
    for cid in components:
        ms = [results[i]["component_meta"][cid] for i in range(n)]
        adapt_diag[f"{cid}__adapted_available"] = np.asarray(
            [bool(m.get("adapted_available")) for m in ms], dtype=bool)
        if "resample_diagnostics" in ms[0]:
            for k in ("identity_T_eq_N", "dc_max_abs_error",
                      "dc_max_rel_error", "l2_rel_change",
                      "fft_vs_linear_ref_rel_rmse",
                      "edge_fft_vs_linear_ref_rel_rmse",
                      "periodic_edge_jump_native",
                      "periodic_edge_jump_adapted", "roundtrip_rmse_rel"):
                vals = []
                for m in ms:
                    v = (m.get("resample_diagnostics") or {}).get(k)
                    vals.append(np.nan if v is None else float(v))
                adapt_diag[f"{cid}__{k}"] = np.asarray(vals, dtype=np.float64)
        if "spectral_adaptation_diagnostics" in ms[0]:
            sd0 = ms[0]["spectral_adaptation_diagnostics"]
            for k in ("native_n_freq", "native_delta_f_hz",
                      "target_n_freq", "target_spacing_hz",
                      "target_endpoint_clamped_beyond_native_max",
                      "target_integrated_mass_ratio_min",
                      "target_integrated_mass_ratio_max",
                      "shape_l1_change_max", "shape_l1_change_mean"):
                if k not in sd0:
                    continue
                vals = []
                for m in ms:
                    v = (m.get("spectral_adaptation_diagnostics") or {}).get(k)
                    if isinstance(v, bool):
                        vals.append(float(v))
                    elif v is None:
                        vals.append(np.nan)
                    else:
                        vals.append(float(v))
                adapt_diag[f"{cid}__{k}"] = np.asarray(vals, dtype=np.float64)
    np.savez(os.path.join(op_checks_dir,
                          "component_adaptation_diagnostics.npz"),
             **adapt_diag)
    # 6) instances_T<T>.json (per-instance full registration + metadata)
    instances_meta = []
    for i, rec in enumerate(records):
        base = SD.build_instance_metadata(
            rec, {
                "N_native": results[i]["meta"]["N_native"],
                "native_hz": results[i]["meta"]["native_hz"],
                "native_start": results[i]["meta"]["native_start"],
                "native_last_timestamp":
                    results[i]["meta"]["native_last_timestamp"],
                "duration_support_sec":
                    results[i]["meta"]["duration_support_sec"],
                "endpoint_difference_sec":
                    results[i]["meta"]["endpoint_difference_sec"],
                "native_valid_all": True,
                "native_valid_fraction": 1.0,
                "validity_rule": ("finite raw float64 samples; NaN/Inf "
                                  "rejected; no clipping/windowing"),
                "constant_zero_variance":
                    np.asarray(results[i]["refs"]["constant_zero_variance"]),
                "n_constant_channels":
                    results[i]["meta"]["n_constant_channels"],
                "high_abs_sample_count":
                    results[i]["meta"]["high_abs_sample_count"],
                "high_abs_any": results[i]["meta"]["high_abs_any"],
                "layout": [2, 8],
                "native_layout": "canonical [N,2,8] (left,right)x8 muscles",
                "raw_unit": "uV", "field_unit": "uV",
                "native_start_clock": "sequence_local_sample_index_s",
                "source_metadata": results[i]["meta"]["source_metadata"],
            },
            target_T=int(args.T),
            resample_diagnostics=results[i]["meta"][
                "raw_wave_resample_diagnostics"],
            source_fingerprints={
                "aggregate_sha256":
                    sha_by_id.get(rec["instance_id"]),
                "files": {rec["source_path"]: {
                    "exists": True,
                    "sha256": sha_by_id.get(rec["instance_id"])}},
            },
            extra={
                "spectral_adaptation_diagnostics":
                    results[i]["meta"]["spectral_adaptation_diagnostics"],
                "adaptation_order_diagnostics":
                    results[i]["meta"]["adaptation_order_diagnostics"],
                "component_adaptation_status":
                    results[i]["meta"]["component_adaptation_status"],
                "native_operator_checks_all_passed":
                    results[i]["meta"]["native_operator_checks_all_passed"],
            },
        )
        instances_meta.append(base)
    inst_path = os.path.join(cache_dir, f"instances_T{int(args.T)}.json")
    SD.write_json(inst_path, {
        "schema": SPECS.INSTANCE_MANIFEST_SCHEMA,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "required_instance_registration_fields": list(
            SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        **SPECS.model_visible_information_block(),
        "target_T": int(args.T),
        "dataset": SPECS.DATASET,
        "n_instances": int(n),
        "instances": instances_meta,
    })
    # 7) manifest.json
    manifest = {
        "schema": SPECS.CACHE_SCHEMA,
        "cache_version": 1,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "task_id": SPECS.TASK_ID,
        "task_version": SPECS.TASK_VERSION,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "required_instance_registration_fields": list(
            SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        "instance_registration": SPECS.instance_registration_block(
            SPECS.DATASET),
        **SPECS.model_visible_information_block(),
        "task_card_path": art["task_card_path"],
        "task_card_sha256": art["task_card_sha256"],
        "dataset": SPECS.DATASET,
        "task_type": "complete_trial_sequence_level_classification",
        "unit_of_observation": "complete emg_*.csv trial file (native 2000 Hz)",
        "classes": list(SPECS.ACTION_CONDITIONS),
        "class_keys": list(SPECS.ACTION_CONDITIONS),
        "num_classes": 4,
        "label_map_name_to_id": dict(SPECS.LABEL_MAP),
        "tactile_label_id_map": dict(SPECS.TACTILE_LABEL_ID_BY_EMG_NAME),
        "environments": sorted({str(r["subject"]) for r in records},
                               key=lambda s: int(str(s).lstrip("S"))),
        "n_instances": int(n),
        "subset_selection": {
            "max_instances": args.max_instances,
            "smoke_subset_warning": (
                "SMOKE SUBSET ONLY; not the formal 92-trial cache"
                if args.max_instances else None),
        },
        "target_T": int(args.T),
        "resample_method": SPECS.RESAMPLE_METHOD,
        "resample_axis": 0,
        "time_mapping": SPECS.time_mapping_block(
            int(np.median(N_native)), SPECS.FS_HZ, 0.0, int(args.T)),
        "frequency_grid": {
            "name": SPECS.SPECTRAL_FIXED_GRID_NAME,
            "n_points": int(args.T),
            "f_min_hz": SPECS.SPECTRAL_GRID_F_MIN_HZ,
            "f_max_hz": SPECS.SPECTRAL_GRID_F_MAX_HZ,
            "spacing_hz": float(h_tgt),
            "endpoints_inclusive": True,
            "cell_weight_sum_hz": float(np.sum(w_tgt)),
            "note": "native spectrum computed on complete 2000 Hz trial "
                    "before this frequency-axis adaptation",
        },
        "spectral_adaptation": SPECS.spectral_adaptation_block(int(args.T)),
        "disable_objects": COMP.DISABLED_OBJECTS,
        "operator_definition": {
            "module": "DomainBed/domainbed/emg_sequence_operators.py",
            "native_axis": "complete native trial 2000 Hz",
            "float64_centering": True,
            "constant_channel_rule":
                "exact raw max(r)==min(r) -> mu=original constant, x=0 exact; "
                "status constant_zero_variance; not imputed",
            "zero_activation_rule":
                "non-constant channel with a_c<=1e-12 -> zero_activation, "
                "separate from constant_zero_variance",
            "degenerate_zero_amplitude":
                "u convention 0 flagged; q/pi/peak_to_rms undefined masked; "
                "not used as truth",
            "high_abs_rule":
                "|r|>=3200 uV flagged per sample, raw values kept unclipped",
            "envelope_operator": {
                "type": "centered sliding RMS on complete native trial",
                "window_ms": SPECS.ENV_WINDOW_MS,
                "window_samples": SPECS.ENV_WINDOW_SAMPLES,
                "alignment": "[r-50, r+49] inclusive",
                "stride_samples": 1,
                "boundary_rule":
                    "truncate to valid samples and normalize uniform positive "
                    "weights sum_n W_rn = 1",
                "is_supervision_sample": False,
            },
            "native_spectrum":
                "rectangular full-length one-sided DFT of complete native "
                "centered waveform, k=0..N//2, delta_f=fs/N, even/odd kappa "
                "weights, Parseval/phase/inverse identities verified in "
                "float64 on native trial",
        },
        "source": {
            "dataset_root": rec_info["source_root"],
            "instances_file": f"instances_T{int(args.T)}.json",
            "instance_index_csv": art["index_csv"],
            "excluded_trials_csv": art["excluded_csv"],
            "missing_posture_cells_json": art["missing_json"],
            "n_source_included_instances": len(rec_info["included"]),
            "n_source_excluded_files": len(rec_info["excluded"]),
            "instance_metadata_file": inst_path,
        },
        "components": comp_entries,
        "selected_components": components,
        "core_components": [c for c in COMP.CORE_COMPONENTS
                            if c in components],
        "treatments": treat_entries,
        "physical_groups": {
            g: [cid for cid, s in comp_entries.items()
                if s["physical_group"] == g]
            for g in sorted({s["physical_group"]
                             for s in comp_entries.values()})
        },
        "operator_checks": op_summary_doc,
        "config": {
            "target_T": int(args.T),
            "scipy_version": _scipy_version(),
            "numpy_version": np.__version__,
            "compute_roundtrip": bool(args.compute_roundtrip),
            "workers": int(args.workers),
            "max_instances": args.max_instances,
            "build_elapsed_sec": float(time.time() - t0),
            "no_0_5s_window_supervision": True,
            "native_spectrum_before_time_adaptation": True,
        },
        "old_window_cache_compatible": False,
        "legacy_window_cache_compatible": False,
    }
    manifest["manifest_sha256"] = SD.stable_json_hash(
        {k: v for k, v in manifest.items() if k != "manifest_sha256"})
    SD.write_json(os.path.join(cache_dir, "manifest.json"), manifest)
    print(f"[EMG cache] wrote {cache_dir} ({n} instances, "
          f"{len(components)} components, {time.time()-t0:.1f}s)", flush=True)
    return {
        "cache_dir": cache_dir,
        "manifest_path": os.path.join(cache_dir, "manifest.json"),
        "manifest_sha256": manifest["manifest_sha256"],
        "n_instances": n,
        "n_components": len(components),
        "n_treatments": len(treat_entries),
        "artifacts": art["summary"],
    }


def _scipy_version():
    try:
        import scipy
        return str(scipy.__version__)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=DEFAULT_OUT)
    ap.add_argument("--cache_dir", default=None)
    ap.add_argument("--project_root", default=SD.PROJECT_ROOT)
    ap.add_argument("--T", type=int, default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--stage2_jobs_json", default=None)
    ap.add_argument("--max_instances", type=int, default=None,
                    help="SMOKE ONLY: cap included instances")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no_source_sha256", action="store_true")
    ap.add_argument("--compute_roundtrip", action="store_true",
                    help="also compute roundtrip resample diagnostic on "
                         "wave.centered (costly for long trials)")
    args = ap.parse_args()
    if args.stage2_jobs_json is None:
        cand = os.path.join(args.out_dir, "configs",
                            "emg_sequence_stage2_jobs.json")
        if os.path.exists(cand):
            args.stage2_jobs_json = cand
    res = build_cache(args)
    SD.write_json(os.path.join(args.out_dir, "status",
                               "cache_build_status.json"), {
        "status": "completed",
        "cache_dir": res["cache_dir"],
        "manifest_sha256": res["manifest_sha256"],
        "n_instances": res["n_instances"],
        "n_components": res["n_components"],
        "n_treatments": res["n_treatments"],
        "artifacts": res["artifacts"],
    })
    print(json.dumps(res["artifacts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
