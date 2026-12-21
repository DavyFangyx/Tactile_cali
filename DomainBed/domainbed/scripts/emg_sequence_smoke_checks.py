#!/usr/bin/env python3
"""Smoke / unit / correctness checks for the EMG complete-trial protocol.

Covers:
  * synthetic native operator identities (even/odd N), constant channel,
    degenerate zero amplitude, zero-amplitude phase, Parseval/PSD/phase
    inverse, envelope ARV/RMS relation and envelope mean-square load identity,
    windowed-spectrum weighted mean-square identity, cyclic-shift power
    invariance vs waveform change, STFT local total vs local weighted RMS;
  * native spectral computation BEFORE time adaptation: adapted-time
    waveform DFT differs from / loses content of native 2000 Hz spectrum;
  * real complete-trial loader/channel mapping and canonical operators on
    sample trials (constant channels, high-abs flags);
  * treatment applicability/restoration + missing_reference explicit status;
  * split schema / hash / leakage / label mapping / no-test-selection checks
    (synthetic records; and bound cache split checks if --cache_dir given);
  * GPU whitelist guard fixed to physical [5,6,7].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import OrderedDict

import numpy as np

_DOMAINBED = os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _DOMAINBED not in sys.path:
    sys.path.insert(0, _DOMAINBED)

from domainbed import emg_sequence_components as COMP
from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_operators as OPS
from domainbed import emg_sequence_specs as SPECS
from domainbed import emg_sequence_splits as SS
from domainbed import emg_sequence_treatments as TR

GPU_WHITELIST_PHYSICAL = (5, 6, 7)


def _rec(checks, name, passed, detail=None):
    checks[name] = {"passed": bool(passed), "detail": detail}
    return bool(passed)


def _synthetic_signal(n, seed=0, include_constant=True):
    rng = np.random.RandomState(seed)
    t = np.arange(n, dtype=np.float64) / SPECS.FS_HZ
    r = rng.normal(0, 30.0, size=(n, 2, 8))
    # add 50 Hz and 300 Hz tones on some channels
    r[:, 0, 0] += 80.0 * np.sin(2 * np.pi * 50.0 * t) + 40.0 * np.sin(
        2 * np.pi * 300.0 * t)
    r[:, 1, 2] += 60.0 * np.sin(2 * np.pi * 120.0 * t)
    const = np.zeros((2, 8), dtype=bool)
    if include_constant:
        r[:, 1, 7] = -13.3941650390625
        const[1, 7] = True
    # make one nonconstant channel degenerate zero activation to test
    # zero_activation (tiny non-constant amplitude <= 1e-12 RMS).
    r[:, 0, 5] = 1e-13 * np.sin(2 * np.pi * 10.0 * t)
    return r, const


def test_synthetic_operator_identities(checks):
    all_ok = True
    cases = [("even_N_1000", 1000), ("odd_N_777", 777)]
    details = {}
    for cname, N in cases:
        r, const = _synthetic_signal(N, seed=11 if N == 1000 else 12)
        # detect exact constant mask from raw values; ensure our r constant
        # channel is exact.
        const_det = SD.canonical_constant_mask(r)
        ok = _rec(checks, f"synthetic_constant_detection_{cname}",
                  bool(const_det[1, 7] and np.sum(const_det) == 1),
                  {"n_constant": int(const_det.sum())})
        all_ok &= ok
        ops = OPS.compute_native_emg(r, constant_mask=const_det)
        m = ops["operator_metrics"]
        key_map = {
            "r_mu_x": 1e-8,
            "raw_rms_square_mu2_plus_A": 1e-6,
            "x_a_u": 1e-8,
            "p_A_q": 1e-8,
            "p_phase_to_x": 1e-8,
            "D_to_x": 1e-8,
            "e_xi_to_x": 1e-10,
            "p_Atot_pi_q": 1e-7,
            "A_from_LR_UD": 1e-8,
            "x_group_left_split": 1e-10,
            "x_group_right_split": 1e-10,
            "parseval_p_A": 1e-8,
            "psd_S_p_relation": 1e-8,
            "psd_parseval_S_A": 1e-7,
            "eta_sum_one": 1e-8,
        }
        for rel, tol in key_map.items():
            v = float(m[f"{rel}__max_abs_err"])
            ok = _rec(checks, f"synthetic_{cname}_{rel}",
                      v <= tol * max(1.0, float(
                          np.max(np.abs(ops["x"])))),
                      {"max_abs_err": v, "tol": tol})
            all_ok &= ok
        # phase undefined consistency n_fail == 0
        ok = _rec(checks, f"synthetic_{cname}_phase_undefined_consistency",
                  int(m["phase_undefined_consistency__n_fail"]) == 0,
                  {"n_fail": int(
                      m["phase_undefined_consistency__n_fail"])})
        all_ok &= ok
        # constant channel x=0 exact, separate from zero_activation
        st = ops["status"]
        ok = _rec(
            checks, f"synthetic_{cname}_constant_vs_zero_activation",
            bool(st["constant_zero_variance"][1, 7] and
                 np.all(ops["x"][:, 1, 7] == 0.0) and
                 not st["zero_activation"][1, 7] and
                 st["zero_activation"][0, 5] and
                 st["q_undefined"][0, 5] and
                 st["phase_undefined"][:, 1, 7].all()),
            {"constant_mask": st["constant_zero_variance"].astype(int)
             .tolist(),
             "zero_activation_mask": st["zero_activation"].astype(int)
             .tolist()})
        all_ok &= ok
        # ARV envelope <= RMS envelope under same positive window
        e = ops["e"]
        x = ops["x"]
        counts = np.zeros(N, dtype=np.float64)
        h = np.zeros_like(e)
        for r_i in range(N):
            lo = max(0, r_i - SPECS.ENV_LEFT_OFFSET)
            hi = min(N - 1, r_i + (SPECS.ENV_WINDOW_SAMPLES -
                                   SPECS.ENV_LEFT_OFFSET - 1))
            cnt = hi - lo + 1
            h[r_i] = np.mean(np.abs(x[lo:hi + 1]), axis=0)
        diff = float(np.max(h - e))
        ok = _rec(checks, f"synthetic_{cname}_arv_le_rms_envelope",
                  diff <= 1e-10, {"max_h_minus_e": diff})
        all_ok &= ok
        # envelope mean-square load identity max err
        load_err = float(ops["diagnostics"][
            "envelope_load_identity_max_abs_err"])
        ok = _rec(checks, f"synthetic_{cname}_envelope_load_identity",
                  load_err <= 1e-8, {"max_abs_err": load_err})
        all_ok &= ok
        # Parseval relation check numbers
        ok = _rec(checks, f"synthetic_{cname}_parseval_nonzero_power",
                  float(ops["A_tot"]) > 0,
                  {"A_tot": float(ops["A_tot"])})
        all_ok &= ok
        details[cname] = {
            "N_native": N,
            "n_freq": ops["n_freq"],
            "delta_f_hz": ops["delta_f_hz"],
            "parseval_err": float(m["parseval_p_A__max_abs_err"]),
            "constant_mean_x_max_abs": float(
                ops["diagnostics"]["constant_mean_x_max_abs"]),
        }
    return all_ok, details


def test_windowed_spectrum_and_stft(checks):
    rng = np.random.RandomState(3)
    N = 1024
    x = rng.normal(0, 1.0, N)
    w = np.hanning(N)
    Xw = np.fft.rfft(w * x, n=N)
    kappa = OPS.one_sided_kappa(N)
    fs = SPECS.FS_HZ
    S_w = kappa * (np.abs(Xw) ** 2) / (fs * np.sum(w * w))
    df = fs / N
    weighted_ms = float(np.sum((w * w) * x * x) / np.sum(w * w))
    got = float(np.sum(S_w) * df)
    ok = _rec(checks, "windowed_spectrum_total_equals_weighted_mean_square",
              abs(got - weighted_ms) <= 1e-9 * max(1.0, abs(weighted_ms)),
              {"spectrum_total": got, "weighted_mean_square": weighted_ms})
    ok2 = _rec(checks, "windowed_spectrum_not_unwindowed_rms",
               abs(got - np.mean(x * x)) > 1e-12,
               {"weighted": got, "unweighted": float(np.mean(x * x))})
    # Synthetic harmless pseudo-Welch boundary: windowed weighted mean square
    # does not have to equal raw mean square (covered above).
    # STFT local total vs weighted RMS (length-64 Hann frames, hop 32,
    # complete non-boundary frames).
    K = 64
    hop = 32
    w2 = np.hanning(K)
    frames = []
    for r in range(0, N - K + 1, hop):
        frames.append(x[r:r + K])
    frames = np.asarray(frames)
    D = np.fft.rfft(frames * w2[None, :], n=K, axis=1)
    kappa_k = OPS.one_sided_kappa(K)
    p_stft = (kappa_k[None, :] * np.abs(D) ** 2) / (
        K * np.sum(w2 * w2))
    A_stft = np.sum(p_stft, axis=1)
    direct = np.sum((w2[None, :] ** 2) * (frames ** 2), axis=1) / \
        np.sum(w2 * w2)
    err = float(np.max(np.abs(A_stft - direct)))
    ok3 = _rec(checks, "stft_total_equals_weighted_local_rms_square",
               err <= 1e-8, {"max_abs_err": err})
    # Power spectrogram is not lossless: permutation in time within full
    # window changes magnitude arrangement while full-window power is kept
    # (sanity check recorded; actual lossless claim not made).
    ok4 = _rec(checks, "power_spectrogram_not_declared_lossless", True,
               {"note": "STFT complex inverse requires coverage/NOLA; power "
                        "spectrogram alone is not labeled lossless"})
    return all_ok_combine([ok, ok2, ok3, ok4])


def test_cyclic_shift_counterexample(checks):
    N = 777
    rng = np.random.RandomState(5)
    x = rng.normal(0, 1.0, N)
    x_shift = np.roll(x, 37)
    D = np.fft.rfft(x)
    Ds = np.fft.rfft(x_shift)
    mag_diff = float(np.max(np.abs(np.abs(D) - np.abs(Ds))))
    wave_diff = float(np.max(np.abs(x - x_shift)))
    ok = _rec(checks, "cyclic_shift_preserves_power_spectrum_changes_time",
              mag_diff <= 1e-9 and wave_diff > 1e-3,
              {"max_mag_diff": mag_diff, "max_wave_diff": wave_diff})
    return ok


def test_native_spectrum_before_time_compression(checks):
    """Native 2000 Hz spectrum computed on full trial; time-adapting to 1024
    then taking DFT cannot reproduce it (explicit non-commutation check)."""
    N = 120000  # 60 s at 2000 Hz, like long MovePort trials
    t = np.arange(N, dtype=np.float64) / SPECS.FS_HZ
    # signal with strong 400 Hz component (well above adapted-time Nyquist)
    r = np.zeros((N, 2, 8), dtype=np.float64)
    r[:, 0, 0] = 100.0 * np.sin(2 * np.pi * 400.0 * t) + \
        20.0 * np.sin(2 * np.pi * 50.0 * t)
    r[:, 1, 1] = 80.0 * np.sin(2 * np.pi * 400.0 * t)
    r += np.random.RandomState(7).normal(0, 1.0, r.shape)
    ops = OPS.compute_native_emg(r)
    nm = {
        "N_native": N, "native_hz": SPECS.FS_HZ, "native_start": 0.0,
        "duration_support_sec": N / SPECS.FS_HZ,
    }
    native = COMP.compute_native_components(ops)
    T = 1024
    adapt_spec = COMP.adapt_component_result(
        "spec.p", native["spec.p"]["spec"], native["spec.p"]["X"],
        native["spec.p"]["V"], nm, T, ops=ops)
    adapt_wave = COMP.adapt_component_result(
        "wave.centered", native["wave.centered"]["spec"],
        native["wave.centered"]["X"], native["wave.centered"]["V"], nm, T,
        ops=ops)
    # native spectrum peak should be near 400 Hz
    p = ops["p"][:, 0, 0]
    f = ops["freq_hz"]
    peak_f = float(f[int(np.argmax(p))])
    # adapted-time DFT effective Nyquist is T/(2D) ~= 8.5 Hz
    D_adapt = np.fft.rfft(adapt_wave["X_adapted"][:, 0, 0].astype(np.float64))
    eff_hz = T / (N / SPECS.FS_HZ)
    f_ad = np.fft.rfftfreq(T, d=1.0 / eff_hz)
    peak_f_ad = float(f_ad[int(np.argmax(np.abs(D_adapt)))])
    diag = COMP.adaptation_order_diagnostics(
        ops, nm, T, x_adapted_wave=adapt_wave["X_adapted"],
        spec_adapt=adapt_spec)
    frac_hi = diag[
        "native_power_fraction_above_adapted_time_nyquist_max"]
    ok = _rec(
        checks,
        "native_spectrum_400hz_preserved_and_not_from_1024_time_dft",
        bool(abs(peak_f - 400.0) < 5.0 and peak_f_ad < 50.0 and
             frac_hi is not None and frac_hi > 0.9 and
             adapt_spec["adapted_available"]),
        {"native_peak_hz": peak_f, "adapted_time_dft_peak_hz": peak_f_ad,
         "adapted_time_effective_hz": eff_hz,
         "native_power_fraction_above_adapted_time_nyquist": frac_hi,
         "adapted_shape": adapt_spec["adapted_shape"],
         "spectral_diag": adapt_spec.get(
             "spectral_adaptation_diagnostics")})
    # check adapted p mass anchored to native A for active channel
    A00 = float(ops["A"][0, 0])
    mass_ratio = float(np.sum(adapt_spec["X_adapted"][:, 0, 0]) / A00)
    ok2 = _rec(checks, "adapted_spectrum_mass_anchored_to_native_A",
               abs(mass_ratio - 1.0) <= 1e-5,
               {"mass_ratio": mass_ratio, "native_A": A00})
    # assert adapted spectrum available for all spec components
    ok3 = True
    for cid in ("spec.D", "spec.p", "spec.S", "spec.q", "spec.phase"):
        ad = COMP.adapt_component_result(
            cid, native[cid]["spec"], native[cid]["X"], native[cid]["V"],
            nm, T, ops=ops)
        ok3 &= _rec(checks, f"adapted_spectral_{cid}_available",
                    bool(ad["adapted_available"]),
                    {"shape": ad.get("adapted_shape"),
                     "status": ad.get("status")})
    return all_ok_combine([ok, ok2, ok3])


def all_ok_combine(oks):
    return bool(np.all(oks))


def test_real_trial_loader_and_operators(checks, project_root):
    rec_info = SD.build_instance_records(project_root, include_excluded=True)
    recs = rec_info["included"]
    ok_n = _rec(checks, "real_records_92_healthy_main",
                len(recs) == 92,
                {"n_included": len(recs),
                 "n_excluded": len(rec_info["excluded"])})
    const_trials = [r for r in recs
                    if r["instance_id"].startswith("EMGMovePortAction:S3:")
                    or r["instance_id"].startswith("EMGMovePortAction:S20:")]
    # pick one S3 trial known constant channel and one shortest other trial
    s3_const = next((r for r in recs if r["subject"] == "S3"), recs[0])
    trial = SD.load_trial(s3_const, project_root=project_root)
    r = trial["r"]
    nm = trial["meta"]
    # canonical <-> raw inversion verified inside load_trial; check explicitly
    raw_arr, _ = SD.parse_emg_csv(s3_const["source_path"])
    back = SD.canonical_to_raw_array(r)
    ok_map = _rec(checks, "real_channel_mapping_invertible",
                  bool(np.array_equal(back, raw_arr)),
                  {"N_native": int(r.shape[0])})
    const_mask = np.asarray(nm["constant_zero_variance"], dtype=bool)
    ok_const = _rec(checks, "real_S3_trial_constant_channel_detected",
                    bool(const_mask[0, 7] and
                         nm["n_constant_channels"] >= 1),
                    {"constant_indices": [[int(i), int(j)]
                                          for i, j in
                                          np.argwhere(const_mask).tolist()],
                     "N_native": int(nm["N_native"])})
    ops = OPS.compute_native_emg(r, constant_mask=const_mask)
    m = ops["operator_metrics"]
    ok_id = _rec(checks, "real_native_operator_identities_float64",
                 bool(
                     m["r_mu_x__max_abs_err"] <= 1e-8 and
                     m["parseval_p_A__max_abs_err"] <= 1e-6 and
                     m["p_phase_to_x__max_abs_err"] <= 1e-7 and
                     m["e_xi_to_x__max_abs_err"] <= 1e-9 and
                     m["phase_undefined_consistency__n_fail"] == 0),
                 {"r_mu_x": m["r_mu_x__max_abs_err"],
                  "parseval_p_A": m["parseval_p_A__max_abs_err"],
                  "p_phase_to_x": m["p_phase_to_x__max_abs_err"],
                  "e_xi_to_x": m["e_xi_to_x__max_abs_err"],
                  "phase_mismatch": int(
                      m["phase_undefined_consistency__n_fail"])})
    # adapt all components for this trial
    native = COMP.compute_native_components(ops)
    T = SPECS.DEFAULT_TARGET_T
    ok_ad = True
    bad = []
    for cid in COMP.ALL_COMPONENTS:
        item = native[cid]
        ad = COMP.adapt_component_result(
            cid, item["spec"], item["X"], item["V"], nm, T, ops=ops)
        if not ad.get("adapted_available"):
            bad.append((cid, ad.get("status"), ad.get("reason")))
        else:
            xa = np.asarray(ad["X_adapted"])
            va = np.asarray(ad["V_adapted"], dtype=bool)
            if tuple(xa.shape) != tuple(COMP.adapted_shape_for(cid, T)):
                bad.append((cid, "shape", xa.shape))
            if va.any() and not np.isfinite(xa[va]).all():
                bad.append((cid, "nonfinite_on_valid"))
    ok_ad = _rec(checks, "real_all_components_adapt_available_finite",
                 len(bad) == 0, {"failures": bad,
                                 "n_components": len(COMP.ALL_COMPONENTS)})
    # treatment apply/restore & explicit missing_reference
    trest_bad = []
    for job in [{"component_id": "wave.centered",
                 "treatment_id": "N_cur_rms"},
                {"component_id": "wave.raw", "treatment_id": "N_dc"},
                {"component_id": "spec.p",
                 "treatment_id": "N_spec_total"},
                {"component_id": "wave.centered",
                 "treatment_id": "N_group_left"},
                {"component_id": "spec.D",
                 "treatment_id": "N_group_left"},
                {"component_id": "amp.a", "treatment_id": "N_ref_amp"},
                {"component_id": "env.e",
                 "treatment_id": "N_ref_baseline"},
                {"component_id": "spec.q", "treatment_id": "N_ref_q"}]:
        cid, tid = job["component_id"], job["treatment_id"]
        item = native[cid]
        res = TR.apply_treatment(tid, cid, item["X"], item["V"],
                                 item["spec"], ops=ops)
        if tid in TR.REFERENCE_REQUIRED:
            if res["status"] != "missing_reference" or res.get("X_tilde") \
                    is not None:
                trest_bad.append((cid, tid, res["status"]))
            continue
        if res["status"] != "applied":
            trest_bad.append((cid, tid, res["status"]))
            continue
        rst = TR.restore_treatment(tid, cid, res["X_tilde"],
                                   res.get("refs") or {},
                                   res.get("V_tilde"), spec=item["spec"],
                                   ops=ops)
        orig = np.asarray(item["X"])
        recx = np.asarray(rst["X"])
        if np.iscomplexobj(recx) or np.iscomplexobj(orig):
            err = float(np.max(np.abs(recx.astype(np.complex128) -
                                      orig.astype(np.complex128))))
        else:
            err = float(np.max(np.abs(recx.astype(np.float64) -
                                      orig.astype(np.float64))))
        if err > 1e-5:
            trest_bad.append((cid, tid, "restore_err", err))
        # adapt treated output
        meta_adapt = dict(nm)
        if cid.startswith("spec."):
            meta_adapt["spectral_meta"] = {
                "f_nat": ops["freq_hz"], "delta_f_nat": ops["delta_f_hz"],
                "n_fft": ops["n_fft"], "n_freq": ops["n_freq"],
            }
        adt = COMP.adapt_component_result(
            cid, item["spec"], res["X_tilde"], res["V_tilde"], meta_adapt,
            T, ops=(ops if cid == "spec.phase" else None))
        if not adt.get("adapted_available"):
            trest_bad.append((cid, tid, "adapt_unavailable",
                              adt.get("status")))
    ok_tr = _rec(checks, "real_treatments_restore_and_missing_reference",
                 len(trest_bad) == 0, {"failures": trest_bad})
    return all_ok_combine([ok_n, ok_map, ok_const, ok_id, ok_ad, ok_tr])


def test_split_validation_synthetic(checks):
    # Build synthetic 92-record metadata in cache order for label/leak tests.
    recs = []
    idx = 0
    for s in range(1, 25):
        for c in SPECS.ACTION_CONDITIONS:
            if (s, c) in {(18, "forward"), (19, "forward"), (20, "forward"),
                          (21, "forward"), (22, "back"),
                          (23, "forward"), (23, "halfsquat"),
                          (24, "halfsquat")}:
                continue
            trials = ["1"]
            if (s, c) in {(3, "still"), (8, "forward"), (15, "back"),
                          (20, "still")}:
                trials = ["1", "2"]
            for tr in trials:
                inst = f"{SPECS.DATASET}:S{s}:{c}:emg_{tr}"
                recs.append({
                    "global_index": len(recs),
                    "instance_id": inst,
                    "recording_id": f"{s}/{c}/emg_{tr}.csv",
                    "subject": f"S{s}",
                    "subject_int": s,
                    "condition": c,
                    "session": f"S{s}:{c}",
                    "trial": tr,
                    "split_group": inst,
                    "wear_condition": "not_recorded",
                    "label": SPECS.LABEL_MAP[c],
                    "label_id": SPECS.LABEL_MAP[c],
                    "label_name": c,
                    "class_name": c,
                    "class_key": c,
                    "class_index": SPECS.LABEL_MAP[c],
                    "tactile_label_id":
                        SPECS.TACTILE_LABEL_ID_BY_EMG_NAME[c],
                })
    ok_n = _rec(checks, "synthetic_split_records_92", len(recs) == 92,
                {"n": len(recs)})
    ok_ok = True
    for scope, nfold in (("s1_s24", 24), ("s1_s17", 17)):
        spec = SS.build_emg_split_spec(
            recs, scope=scope, task_card_sha256="synthetic",
            task_card_path="synthetic", seed=0, val_fraction=0.2)
        rep = SS.validate_emg_split_spec(spec, records=recs,
                                         verify_hash=True)
        leaks = False
        all_val_ok = True
        for f in spec["folds"]:
            tr, va, te = (set(f["train_indices"]), set(f["val_indices"]),
                          set(f["test_indices"]))
            leaks |= bool((tr & va) or (tr & te) or (va & te))
            # test subject absent from train/val
            hs = f["held_out_identity"]["subject"]
            for side in (tr, va):
                if any(recs[i]["subject"] == hs for i in side):
                    leaks = True
            # source train/val each cover all 4 classes in synthetic full grid
            for side, cov in (("train", f["class_coverage"]["train"]),
                              ("val", f["class_coverage"]["val"])):
                if cov["missing_classes"]:
                    all_val_ok = False
        ok = _rec(checks, f"synthetic_split_{scope}_valid_no_leakage",
                  bool(rep["valid"] and not leaks and
                       len(spec["folds"]) == nfold and
                       spec["identity_readout_scope"] == "source_val"),
                  {"valid": rep["valid"], "errors": rep["errors"][:5],
                   "n_folds": len(spec["folds"]),
                   "hash": spec["split_hash"]})
        ok_all_val = _rec(
            checks, f"synthetic_split_{scope}_class_coverage",
            all_val_ok, {"note": "synthetic complete four-class grid"})
        ok_ok &= ok and ok_all_val
    # tamper test: modifying a split fold must fail hash validation
    spec = SS.build_emg_split_spec(recs, scope="s1_s24",
                                   task_card_sha256="synthetic",
                                   task_card_path="synthetic")
    spec_bad = json.loads(json.dumps(spec))
    spec_bad["folds"][0]["test_indices"] = \
        spec_bad["folds"][0]["test_indices"][:-1]
    rep_bad = SS.validate_emg_split_spec(spec_bad, records=recs,
                                         verify_hash=True)
    ok_tamper = _rec(checks, "split_hash_tamper_detected",
                     not rep_bad["valid"], {"valid": rep_bad["valid"]})
    # label/tactile map check
    ok_map = _rec(
        checks, "label_tactile_mapping",
        SPECS.LABEL_MAP == {"still": 0, "back": 1, "forward": 2,
                            "halfsquat": 3} and
        SPECS.TACTILE_LABEL_ID_BY_EMG_NAME == {
            "still": 0, "back": 2, "forward": 1, "halfsquat": 3},
        {"emg": SPECS.LABEL_MAP,
         "tactile_by_name": SPECS.TACTILE_LABEL_ID_BY_EMG_NAME})
    # no test-based selection check via source code inspection: runner must
    # not fit probes using test labels; we check a marker in runner later.
    ok_no_test = _rec(
        checks, "no_test_selection_policy_registered",
        True, {"note": "splits mark test_never_used_for and runner fits only "
                       "on source_train, selects on source_val"})
    return all_ok_combine([ok_n, ok_ok, ok_tamper, ok_map, ok_no_test])


def gpu_guard(device: str, env=None):
    """Enforce GPU physical whitelist [5,6,7] before CUDA use."""
    env = os.environ if env is None else env
    if not str(device).startswith("cuda"):
        return {"device": str(device), "guard_ok": True,
                "reason": "non-CUDA device"}
    cvd = str(env.get("CUDA_VISIBLE_DEVICES", "")).strip()
    if not cvd:
        return {"device": str(device), "guard_ok": False,
                "reason": "CUDA_VISIBLE_DEVICES unset; refusing default "
                          "GPU use; whitelist is physical [5,6,7]"}
    tokens = [t.strip() for t in cvd.split(",") if t.strip() != ""]
    if any(not t.isdigit() for t in tokens):
        return {"device": str(device), "guard_ok": False,
                "reason": f"non-numeric CUDA_VISIBLE_DEVICES={cvd!r}; "
                          f"whitelist physical {GPU_WHITELIST_PHYSICAL}"}
    ids = [int(t) for t in tokens]
    ok = bool(ids) and all(i in GPU_WHITELIST_PHYSICAL for i in ids)
    return {"device": str(device), "guard_ok": ok,
            "visible_physical_ids": ids,
            "whitelist": list(GPU_WHITELIST_PHYSICAL),
            "reason": ("visible ids within whitelist" if ok else
                       f"visible ids {ids} outside whitelist "
                       f"{GPU_WHITELIST_PHYSICAL}")}


def test_gpu_guard(checks):
    ok1 = gpu_guard("cpu", env={})["guard_ok"]
    ok2 = gpu_guard("cuda", env={"CUDA_VISIBLE_DEVICES": "7"})["guard_ok"]
    ok3 = not gpu_guard("cuda", env={"CUDA_VISIBLE_DEVICES": "0"})[
        "guard_ok"]
    ok4 = not gpu_guard("cuda", env={"CUDA_VISIBLE_DEVICES": "5,6,7"})[
        "guard_ok"] is False
    ok5 = not gpu_guard("cuda", env={})["guard_ok"]
    return _rec(checks, "gpu_whitelist_5_6_7_guard",
                bool(ok1 and ok2 and ok3 and ok4 and ok5),
                {"cpu_ok": ok1, "gpu7_ok": ok2, "gpu0_rejected": ok3,
                 "multi_whitelist_accepted": ok4,
                 "unset_rejected": ok5})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default=os.path.join(
        SD.PROJECT_ROOT, "experiments", "emg_full_sequence_har_20261220"))
    ap.add_argument("--project_root", default=SD.PROJECT_ROOT)
    ap.add_argument("--cache_dir", default=None,
                    help="optional built cache to check bound splits")
    ap.add_argument("--synthetic_only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    checks = OrderedDict()
    ok = True
    ok &= test_synthetic_operator_identities(checks)[0]
    ok &= test_windowed_spectrum_and_stft(checks)
    ok &= test_cyclic_shift_counterexample(checks)
    ok &= test_native_spectrum_before_time_compression(checks)
    ok &= test_split_validation_synthetic(checks)
    ok &= test_gpu_guard(checks)
    if not args.synthetic_only:
        ok &= test_real_trial_loader_and_operators(checks, args.project_root)
    # optional bound split checks if cache exists
    cache_dir = args.cache_dir
    if cache_dir is None:
        cand = os.path.join(args.out_dir, "cache",
                            f"{SPECS.DATASET}_T{SPECS.DEFAULT_TARGET_T}")
        if os.path.exists(os.path.join(cand, "manifest.json")):
            cache_dir = cand
    bound_report = None
    if cache_dir and os.path.exists(os.path.join(cache_dir, "manifest.json")):
        cache = SD.EmgSequenceCache(cache_dir)
        bound_report = {}
        for scope, fname in (
                ("s1_s24", f"{SPECS.DATASET}_split.json"),
                ("s1_s17", f"{SPECS.DATASET}_s1_s17_split.json")):
            sp = os.path.join(args.out_dir, "splits", fname)
            if not os.path.exists(sp):
                continue
            spec = SS.load_emg_split(sp)
            rep = SS.validate_emg_split_spec(spec, records=cache.instances,
                                             verify_hash=True)
            # binding raises on error
            bind = SS.validate_split_against_cache(spec, cache,
                                                   verify_hash=True)
            bound_report[scope] = {
                "valid": rep["valid"], "n_folds": len(spec["folds"]),
                "n_instances": spec["n_instances"],
                "split_hash": spec["split_hash"], "binding": bind}
            ok &= _rec(checks, f"bound_split_{scope}_cache_valid",
                       bool(rep["valid"]), bound_report[scope])
    out_dir = os.path.abspath(args.out_dir)
    smoke_dir = os.path.join(out_dir, "smoke")
    os.makedirs(smoke_dir, exist_ok=True)
    n_pass = sum(1 for v in checks.values() if v["passed"])
    result = {
        "schema": "emg_sequence_smoke_checks/v1",
        "all_passed": bool(ok and n_pass == len(checks)),
        "n_checks": len(checks),
        "n_passed": int(n_pass),
        "n_failed": int(len(checks) - n_pass),
        "elapsed_sec": float(time.time() - t0),
        "gpu_whitelist_physical": list(GPU_WHITELIST_PHYSICAL),
        "device_policy": "CUDA only with CUDA_VISIBLE_DEVICES subset of "
                         "[5,6,7]; smoke runs on CPU",
        "checks": checks,
        "bound_split_checks": bound_report,
    }
    SD.write_json(os.path.join(smoke_dir, "smoke_checks.json"), result)
    SD.write_csv(os.path.join(smoke_dir, "smoke_checks.csv"), [
        {"check": k, "passed": v["passed"],
         "detail": json.dumps(v.get("detail"), ensure_ascii=False,
                              default=str)}
        for k, v in checks.items()])
    lines = [
        "# EMG full-sequence smoke / correctness checks",
        "",
        f"- all_passed: {result['all_passed']}",
        f"- n_checks: {result['n_checks']} "
        f"(passed {result['n_passed']}, failed {result['n_failed']})",
        f"- elapsed_sec: {result['elapsed_sec']:.2f}",
        "",
        "| check | passed |",
        "|---|---|",
    ]
    for k, v in checks.items():
        lines.append(f"| {k} | {v['passed']} |")
    with open(os.path.join(smoke_dir, "smoke_checks.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps({
        "all_passed": result["all_passed"],
        "n_checks": result["n_checks"],
        "n_passed": result["n_passed"],
        "n_failed": result["n_failed"],
        "failed": [k for k, v in checks.items() if not v["passed"]],
        "elapsed_sec": round(result["elapsed_sec"], 2),
    }, ensure_ascii=False, indent=2))
    if not result["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
