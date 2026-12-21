"""Native-time EMG operators and structure adaptation for complete trials.

All mathematical operators are defined on the complete native 2000 Hz trial
sequence (length N_native, canonical ``[N,2,8]``) in float64.  No 0.5 s
windowing is used for supervision: the local sliding RMS envelope is a
registered operator parameter (50 ms, centered, stride 1) evaluated on the
complete trial interval, not a new supervision sample.

Native spectral objects are computed on the complete native waveform by a
rectangular full-length one-sided DFT.  The fixed-frequency-grid spectral
adaptation is a separate frequency-axis interpolation of the native spectral
objects; it is never the DFT of a 1024-point time-compressed waveform.

Definitions follow ``z_notes/实验文档/模态扩展/EMG_派生量与恢复关系.md`` and
the reusable numeric conventions of ``experiments/emg_first_stage/emgfs/
operators.py`` / ``configs/params_v1.json`` (now applied to complete trials).
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from domainbed import emg_sequence_specs as SPECS

EPSILON_UV = SPECS.EPSILON_UV
ZERO_RMS_THRESHOLD = SPECS.ZERO_RMS_THRESHOLD
HIGH_ABS_THRESHOLD_UV = SPECS.HIGH_ABS_THRESHOLD_UV


# ---------------------------------------------------------------------------
# Waveform centering and amplitude
# ---------------------------------------------------------------------------
def center_waveform(r: np.ndarray, constant_mask: np.ndarray | None = None):
    r = np.asarray(r, dtype=np.float64)
    if r.ndim != 3 or r.shape[1:] != (2, 8) or r.shape[0] < 1:
        raise ValueError(f"expected non-empty canonical (N,2,8), got "
                         f"{r.shape}")
    if constant_mask is None:
        constant_mask = (np.max(r, axis=0) == np.min(r, axis=0))
    const = np.asarray(constant_mask, dtype=bool)
    if const.shape != (2, 8):
        raise ValueError(f"constant_mask must be (2,8), got {const.shape}")
    mu = np.mean(r, axis=0, dtype=np.float64)
    if np.any(const):
        mu[const] = r[0][const]
    x = r - mu
    if np.any(const):
        x[:, const] = 0.0
    high_abs_flag = np.abs(r) >= HIGH_ABS_THRESHOLD_UV
    mean_x = np.mean(x, axis=0, dtype=np.float64)
    const_mean_x_max = (
        float(np.max(np.abs(mean_x[const]))) if np.any(const) else 0.0)
    normal_mean_x_max = (
        float(np.max(np.abs(mean_x[~const]))) if np.any(~const) else 0.0)
    r_recon = mu + x
    return {
        "r": r, "mu": mu, "x": x,
        "constant_zero_variance": const,
        "high_abs_flag": high_abs_flag,
        "diagnostics": {
            "constant_mean_x_max_abs": const_mean_x_max,
            "normal_mean_x_max_abs": normal_mean_x_max,
            "r_minus_mu_plus_x_max_abs_err":
                float(np.max(np.abs(r - r_recon))),
        },
    }


def amplitude_features(x: np.ndarray, constant_mask: np.ndarray,
                       zero_rms_threshold: float = ZERO_RMS_THRESHOLD):
    x = np.asarray(x, dtype=np.float64)
    const = np.asarray(constant_mask, dtype=bool)
    A = np.mean(x * x, axis=0, dtype=np.float64)  # uV^2
    a = np.sqrt(A)  # uV
    degenerate = a <= zero_rms_threshold
    zero_activation = degenerate & ~const
    active = ~degenerate
    u = np.zeros_like(x)
    if np.any(active):
        u[:, active] = x[:, active] / a[active]
    mav = np.mean(np.abs(x), axis=0, dtype=np.float64)
    peak = np.max(np.abs(x), axis=0)
    peak_to_rms = np.full((2, 8), np.nan, dtype=np.float64)
    peak_to_rms[active] = peak[active] / a[active]
    x_from_au = a[None, :, :] * u
    return {
        "A": A, "a": a, "u": u, "mav": mav, "peak": peak,
        "peak_to_rms": peak_to_rms,
        "degenerate_zero_amplitude": degenerate,
        "zero_activation": zero_activation,
        "u_valid_mask": np.broadcast_to(active[None, :, :], x.shape).copy(),
        "diagnostics": {
            "u_degenerate": degenerate.copy(),
            "peak_to_rms_undefined": degenerate.copy(),
            "x_from_a_u_max_abs_err_active": (
                float(np.max(np.abs(x_from_au[:, active] - x[:, active])))
                if np.any(active) else 0.0),
            "x_from_a_u_max_abs_err_all":
                float(np.max(np.abs(x_from_au - x))),
        },
    }


# ---------------------------------------------------------------------------
# Sliding RMS envelope (complete trial, centered 50 ms, boundary normalized)
# ---------------------------------------------------------------------------
def sliding_rms_envelope(x: np.ndarray,
                         window_samples: int = SPECS.ENV_WINDOW_SAMPLES,
                         left_offset: int = SPECS.ENV_LEFT_OFFSET):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (2, 8):
        raise ValueError(f"expected canonical (N,2,8), got {x.shape}")
    n = x.shape[0]
    right_offset = window_samples - left_offset - 1
    if right_offset < 0:
        raise ValueError("invalid window_samples/left_offset")
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - left_offset)
    hi = np.minimum(n - 1, idx + right_offset)
    counts = (hi - lo + 1).astype(np.float64)
    x2 = x * x
    csum = np.concatenate(
        [np.zeros((1, 2, 8), dtype=np.float64), np.cumsum(x2, axis=0)],
        axis=0)
    sum_sq = csum[hi + 1] - csum[lo]
    e2 = sum_sq / counts[:, None, None]
    e2 = np.where(e2 < 0.0, 0.0, e2)
    return np.sqrt(e2)


def envelope_features(x: np.ndarray, e: np.ndarray,
                      zero_rms_threshold: float = ZERO_RMS_THRESHOLD,
                      epsilon_uV: float = EPSILON_UV,
                      window_samples: int = SPECS.ENV_WINDOW_SAMPLES,
                      left_offset: int = SPECS.ENV_LEFT_OFFSET):
    x = np.asarray(x, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    n = x.shape[0]
    M = e.shape[0]
    a_env = np.sqrt(np.mean(e * e, axis=0, dtype=np.float64))
    degenerate_env = a_env <= zero_rms_threshold
    v_env = np.zeros_like(e)
    if np.any(~degenerate_env):
        v_env[:, ~degenerate_env] = e[:, ~degenerate_env] / a_env[~degenerate_env]
    e_eps = np.maximum(e, epsilon_uV)
    xi = x / e_eps
    x_recon = e_eps * xi
    # Equivalent per-sample weight load for the envelope-square mean identity.
    right_offset = window_samples - left_offset - 1
    idx = np.arange(n, dtype=np.int64)
    lo = np.maximum(0, idx - left_offset)
    hi = np.minimum(n - 1, idx + right_offset)
    counts = (hi - lo + 1).astype(np.float64)
    wbar = np.zeros(n, dtype=np.float64)
    for r in range(n):
        wbar[lo[r]:hi[r] + 1] += 1.0 / (counts[r] * float(M))
    weighted_mean_square = np.tensordot(wbar, x * x, axes=(0, 0))
    mean_e2 = np.mean(e * e, axis=0, dtype=np.float64)
    return {
        "a_env": a_env, "v_env": v_env,
        "v_env_valid_mask": np.broadcast_to(
            (~degenerate_env)[None, :, :], e.shape).copy(),
        "e_eps": e_eps, "xi": xi,
        "degenerate_v_env": degenerate_env,
        "wbar_per_sample": wbar,
        "weighted_mean_square_from_load": weighted_mean_square,
        "mean_e_square": mean_e2,
        "diagnostics": {
            "x_from_e_eps_xi_max_abs_err":
                float(np.max(np.abs(x - x_recon))),
            "envelope_load_identity_max_abs_err":
                float(np.max(np.abs(mean_e2 - weighted_mean_square))),
        },
    }


# ---------------------------------------------------------------------------
# Native DFT spectrum (complete trial, rectangular window, no padding)
# ---------------------------------------------------------------------------
def one_sided_kappa(n_fft: int) -> np.ndarray:
    n_fft = int(n_fft)
    if n_fft < 1:
        raise ValueError("n_fft must be positive")
    if n_fft % 2 == 0:
        kappa = np.full(n_fft // 2 + 1, 2.0, dtype=np.float64)
        kappa[0] = 1.0
        kappa[-1] = 1.0  # Nyquist
    else:
        kappa = np.full((n_fft + 1) // 2, 2.0, dtype=np.float64)
        kappa[0] = 1.0
    return kappa


def native_spectrum(x: np.ndarray, fs_hz: float = SPECS.FS_HZ):
    """Complete-trial one-sided rectangular-window DFT and spectral objects."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (2, 8):
        raise ValueError(f"expected canonical (N,2,8), got {x.shape}")
    n = int(x.shape[0])
    D = np.fft.rfft(x, n=n, axis=0)  # complex128, k=0..K-1
    kappa = one_sided_kappa(n)
    freq_hz = np.fft.rfftfreq(n, d=1.0 / float(fs_hz))
    delta_f = float(fs_hz) / float(n)
    absD = np.abs(D)
    p = kappa[:, None, None] * (absD * absD) / float(n * n)
    S = p / delta_f
    defined = absD > 0.0
    phase = np.full(D.shape, np.nan, dtype=np.float64)
    phase[defined] = np.angle(D[defined])
    return {
        "n_fft": n, "fs_hz": float(fs_hz), "delta_f_hz": delta_f,
        "n_freq": int(D.shape[0]), "freq_hz": freq_hz, "kappa": kappa,
        "D": D, "abs_D": absD, "p": p, "S": S,
        "phase": phase, "phase_defined": defined,
        "phase_undefined": ~defined,
    }


def spectrum_objects(x: np.ndarray, A: np.ndarray, a: np.ndarray,
                     fs_hz: float = SPECS.FS_HZ,
                     zero_rms_threshold: float = ZERO_RMS_THRESHOLD):
    spec = native_spectrum(x, fs_hz=fs_hz)
    p = spec["p"]
    q_defined = a > zero_rms_threshold
    q = np.full(p.shape, np.nan, dtype=np.float64)
    if np.any(q_defined):
        q[:, q_defined] = p[:, q_defined] / A[q_defined][None, :]
    parseval_err = np.sum(p, axis=0) - A
    psd_err = spec["S"] * spec["delta_f_hz"] - p
    return {
        **spec,
        "q": q,
        "q_defined": q_defined,
        "q_undefined": ~q_defined,
        "diagnostics": {
            "parseval_sum_p_minus_A_max_abs_err":
                float(np.max(np.abs(parseval_err))),
            "psd_minus_p_over_df_max_abs_err":
                float(np.max(np.abs(psd_err))),
            "parseval_sum_S_df_minus_A_max_abs_err":
                float(np.max(np.abs(np.sum(spec["S"], axis=0) *
                                    spec["delta_f_hz"] - A))),
        },
    }


def reconstruct_D_from_p_phase(p, phase, n_fft, kappa=None):
    p = np.asarray(p, dtype=np.float64)
    phase = np.asarray(phase, dtype=np.float64)
    n_fft = int(n_fft)
    if kappa is None:
        kappa = one_sided_kappa(n_fft)
    kappa = np.asarray(kappa, dtype=np.float64)
    if p.shape[0] != kappa.shape[0]:
        raise ValueError(f"p first axis {p.shape[0]} != len(kappa) "
                         f"{kappa.shape[0]}")
    if np.any(p < 0.0):
        raise ValueError("p must be non-negative")
    amp_positive = p > 0.0
    if np.any(amp_positive & ~np.isfinite(phase)):
        raise ValueError("phase undefined/non-finite where p > 0")
    shape_b = (p.shape[0],) + (1,) * (p.ndim - 1)
    amp = n_fft * np.sqrt(p / kappa.reshape(shape_b))
    phase_safe = np.where(amp_positive, phase, 0.0)
    D = amp * np.exp(1j * phase_safe)
    D[~amp_positive] = 0.0
    return D


# ---------------------------------------------------------------------------
# Channel partition / coordination
# ---------------------------------------------------------------------------
def channel_partition(A, a, e, constant_mask,
                      zero_rms_threshold=ZERO_RMS_THRESHOLD):
    A = np.asarray(A, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    e = np.asarray(e, dtype=np.float64)
    const = np.asarray(constant_mask, dtype=bool)
    degenerate = a <= zero_rms_threshold
    valid_for_Atot = ~const
    A_tot = float(np.sum(A[valid_for_Atot]))
    A_tot_all16 = float(np.sum(A))
    A_tot_defined = A_tot > 0.0
    pi_defined = valid_for_Atot & (~degenerate) & A_tot_defined
    pi = np.full((2, 8), np.nan, dtype=np.float64)
    if np.any(pi_defined):
        pi[pi_defined] = A[pi_defined] / A_tot
    e2 = e * e
    G = np.sum(e2, axis=(1, 2), dtype=np.float64)
    G_defined = G > 0.0
    eta = np.full(e.shape, np.nan, dtype=np.float64)
    if np.any(G_defined):
        eta[G_defined] = e2[G_defined] / G[G_defined, None, None]
    eta_valid = np.broadcast_to(G_defined[:, None, None], e.shape).copy()
    # constant channels have e=0 -> eta=0 where G>0 (defined as zero share)
    LR_sum = A[0] + A[1]
    LR_diff = A[0] - A[1]
    asym_defined = LR_sum > 0.0
    asym = np.full((8,), np.nan, dtype=np.float64)
    asym[asym_defined] = LR_diff[asym_defined] / LR_sum[asym_defined]
    left_rec = 0.5 * (LR_sum + LR_diff)
    right_rec = 0.5 * (LR_sum - LR_diff)
    return {
        "A_tot": A_tot,
        "A_tot_all16": A_tot_all16,
        "valid_for_Atot_mask": valid_for_Atot,
        "A_tot_defined": bool(A_tot_defined),
        "pi": pi,
        "pi_defined": pi_defined,
        "pi_undefined": ~pi_defined,
        "G": G,
        "G_defined": G_defined,
        "eta": eta,
        "eta_undefined": ~G_defined,
        "eta_valid_mask": eta_valid,
        "LR_sum": LR_sum,
        "LR_diff": LR_diff,
        "asym": asym,
        "asym_defined": asym_defined,
        "asym_undefined": ~asym_defined,
        "diagnostics": {
            "pi_sum_defined": (float(np.sum(pi[pi_defined]))
                               if np.any(pi_defined) else 0.0),
            "eta_sum_max_abs_err_on_G_defined": (
                float(np.max(np.abs(np.sum(eta[G_defined], axis=1) - 1.0)))
                if np.any(G_defined) else 0.0),
            "LR_recovery_max_abs_err": float(max(
                np.max(np.abs(left_rec - A[0])),
                np.max(np.abs(right_rec - A[1])))),
        },
    }


# ---------------------------------------------------------------------------
# Native operator identity metrics (per complete trial, float64)
# ---------------------------------------------------------------------------
def native_operator_metrics(ops: dict) -> dict:
    out = {}

    def record(name, err, valid_mask, common_mask, fail=0):
        err = np.asarray(err, dtype=np.float64)
        vm = np.asarray(valid_mask, dtype=bool)
        cm = np.asarray(common_mask, dtype=bool)
        e = err if err.shape == vm.shape else np.broadcast_to(err, vm.shape)
        vals = np.abs(e[vm]) if vm.any() else np.zeros(0)
        out[f"{name}__max_abs_err"] = float(vals.max()) if vals.size else 0.0
        out[f"{name}__sum_abs_err"] = float(vals.sum()) if vals.size else 0.0
        out[f"{name}__n_valid"] = int(vm.sum())
        out[f"{name}__n_common"] = int(cm.sum())
        out[f"{name}__n_fail"] = int(fail)

    r, mu, x = ops["r"], ops["mu"], ops["x"]
    A, a, u = ops["A"], ops["a"], ops["u"]
    e, xi = ops["e"], ops["xi"]
    p, q, phase = ops["p"], ops["q"], ops["phase"]
    S = ops["S"]
    delta_f = ops["delta_f_hz"]
    n_fft = ops["n_fft"]
    const = ops["status"]["constant_zero_variance"]
    q_def = ops["status"]["q_defined"]
    pi_def = ops["status"]["pi_defined"]
    phase_def = ops["status"]["phase_defined"]
    phase_undef = ops["status"]["phase_undefined"]
    G = ops["G"]
    eta = ops["eta"]
    all_x = np.ones_like(x, dtype=bool)
    all_28 = np.ones((2, 8), dtype=bool)

    # r = mu + x
    record("r_mu_x", (mu[None, :, :] + x) - r, all_x, all_x)
    # raw RMS identity mean(r^2) = mu^2 + A
    raw_ms = np.mean(r * r, axis=0)
    record("raw_rms_square_mu2_plus_A",
           raw_ms - (mu * mu + A), all_28, all_28)
    # x = a*u active channels
    active = a > ZERO_RMS_THRESHOLD
    record("x_a_u", (a[None, :, :] * u) - x,
           np.broadcast_to(active[None, :, :], x.shape),
           np.broadcast_to(active[None, :, :], x.shape),
           fail=int((~active).sum()))
    # p = A*q defined channels
    q_safe = np.where(q_def[None, :, :], q, 0.0)
    record("p_A_q", (A[None, :, :] * q_safe) - p,
           np.broadcast_to(q_def[None, :, :], p.shape),
           np.broadcast_to(q_def[None, :, :], p.shape),
           fail=int((~q_def).sum()))
    # (p, phase) -> D -> x inverse DFT
    try:
        D_rec = reconstruct_D_from_p_phase(p, phase, n_fft,
                                           kappa=ops["kappa"])
        x_rec = np.fft.irfft(D_rec, n=n_fft, axis=0)
        record("p_phase_to_x", np.nan_to_num(x_rec - x, nan=0.0),
               all_x, all_x, fail=0)
    except Exception:
        record("p_phase_to_x", np.zeros_like(x), all_x, all_x, fail=1)
    # full complex D inverse identity
    D = ops["D"]
    x_from_D = np.fft.irfft(D, n=n_fft, axis=0)
    record("D_to_x", np.nan_to_num(x_from_D - x, nan=0.0), all_x, all_x)
    # e, xi -> x with epsilon floor
    e_eps = np.maximum(e, EPSILON_UV)
    record("e_xi_to_x", e_eps * xi - x, all_x, all_x)
    # p = A_tot * pi * q on common valid channels
    A_tot = float(ops["A_tot"])
    common_ch = pi_def & q_def
    if bool(ops["status"]["A_tot_defined"]) and np.any(common_ch):
        pi_s = np.where(pi_def, ops["pi"], 0.0)
        rec_p = np.zeros_like(p)
        rec_p[:, common_ch] = (
            A_tot * pi_s[None, :, :] *
            np.where(q_def[None, :, :], q, 0.0))[:, common_ch]
        record("p_Atot_pi_q", rec_p - p,
               np.broadcast_to(common_ch[None, :, :], p.shape),
               np.broadcast_to(common_ch[None, :, :], p.shape),
               fail=int((~common_ch).sum()))
    else:
        record("p_Atot_pi_q", np.zeros_like(p),
               np.zeros_like(p, dtype=bool),
               np.zeros_like(p, dtype=bool), fail=1)
    # A from U/D
    rec_L = 0.5 * (ops["LR_sum"] + ops["LR_diff"])
    rec_R = 0.5 * (ops["LR_sum"] - ops["LR_diff"])
    err = np.stack([np.abs(rec_L - A[0]), np.abs(rec_R - A[1])], axis=0)
    record("A_from_LR_UD", err, all_28, all_28)
    # muscle group split identities
    for name in ("left", "right"):
        g = ops[f"group_{name}"]
        c = ops[f"complement_{name}"]
        record(f"x_group_{name}_split", (g + c) - x, all_x, all_x)
    # Parseval sum p = A
    record("parseval_p_A", np.sum(p, axis=0) - A, all_28, all_28)
    # S = p/df and sum S*df = A
    record("psd_S_p_relation", S * delta_f - p,
           np.ones_like(p, dtype=bool), np.ones_like(p, dtype=bool))
    record("psd_parseval_S_A", np.sum(S, axis=0) * delta_f - A,
           all_28, all_28)
    # eta sums to one where G>0
    G_ok = G > 0.0
    if np.any(G_ok):
        s = np.sum(np.where(np.isfinite(eta[G_ok]), eta[G_ok], 0.0),
                   axis=(1, 2))
        record("eta_sum_one", s - 1.0, G_ok, G_ok)
    else:
        record("eta_sum_one", np.zeros(0), np.zeros(0, dtype=bool),
               np.zeros(0, dtype=bool))
    # phase undefined consistency: p==0 <=> phase undefined
    zero_amp = (p == 0.0)
    mismatch = int(np.count_nonzero(zero_amp != phase_undef))
    record("phase_undefined_consistency", np.zeros_like(p),
           np.ones_like(p, dtype=bool), np.ones_like(p, dtype=bool),
           fail=mismatch)
    return out


# ---------------------------------------------------------------------------
# Full native operator computation on one complete trial
# ---------------------------------------------------------------------------
def compute_native_emg(r: np.ndarray, constant_mask: np.ndarray | None = None,
                       fs_hz: float = SPECS.FS_HZ,
                       epsilon_uV: float = EPSILON_UV,
                       zero_rms_threshold: float = ZERO_RMS_THRESHOLD,
                       env_window_samples: int = SPECS.ENV_WINDOW_SAMPLES,
                       env_left_offset: int = SPECS.ENV_LEFT_OFFSET):
    r = np.asarray(r, dtype=np.float64)
    wf = center_waveform(r, constant_mask=constant_mask)
    const = wf["constant_zero_variance"]
    amp = amplitude_features(wf["x"], const,
                             zero_rms_threshold=zero_rms_threshold)
    e = sliding_rms_envelope(wf["x"], window_samples=env_window_samples,
                             left_offset=env_left_offset)
    env = envelope_features(wf["x"], e,
                            zero_rms_threshold=zero_rms_threshold,
                            epsilon_uV=epsilon_uV,
                            window_samples=env_window_samples,
                            left_offset=env_left_offset)
    spec = spectrum_objects(wf["x"], amp["A"], amp["a"], fs_hz=fs_hz,
                            zero_rms_threshold=zero_rms_threshold)
    part = channel_partition(amp["A"], amp["a"], e, const,
                             zero_rms_threshold=zero_rms_threshold)
    m_left = np.zeros((2, 8), dtype=np.float64)
    m_left[0, :] = 1.0
    m_right = np.zeros((2, 8), dtype=np.float64)
    m_right[1, :] = 1.0
    x = wf["x"]
    group_left = x * m_left[None, :, :]
    group_right = x * m_right[None, :, :]
    degenerate = amp["degenerate_zero_amplitude"]
    zero_act = amp["zero_activation"]
    channel_status = np.empty((2, 8), dtype=object)
    channel_status[:] = "ok"
    channel_status[zero_act] = "zero_activation"
    channel_status[const] = "constant_zero_variance"
    q_status = np.empty((2, 8), dtype=object)
    q_status[:] = "ok"
    q_status[~spec["q_defined"]] = "undefined_degenerate_zero_amplitude"
    pi_status = np.empty((2, 8), dtype=object)
    pi_status[:] = "ok"
    pi_status[const] = "undefined_constant_zero_variance"
    pi_status[zero_act] = "undefined_zero_activation"
    if not bool(part["A_tot"] > 0.0):
        pi_status[part["pi_undefined"]] = "undefined_Atot_zero"
    status = {
        "constant_zero_variance": const.copy(),
        "zero_activation": zero_act.copy(),
        "degenerate_zero_amplitude": degenerate.copy(),
        "u_degenerate": degenerate.copy(),
        "peak_to_rms_undefined": degenerate.copy(),
        "v_env_degenerate": env["degenerate_v_env"].copy(),
        "q_defined": spec["q_defined"].copy(),
        "q_undefined": spec["q_undefined"].copy(),
        "phase_defined": spec["phase_defined"].copy(),
        "phase_undefined": spec["phase_undefined"].copy(),
        "pi_defined": part["pi_defined"].copy(),
        "pi_undefined": part["pi_undefined"].copy(),
        "eta_undefined_G_zero": part["eta_undefined"].copy(),
        "eta_valid_mask": part["eta_valid_mask"].copy(),
        "asym_undefined": part["asym_undefined"].copy(),
        "A_tot_defined": bool(part["A_tot"] > 0.0),
        "channel_status": channel_status,
        "q_status": q_status,
        "pi_status": pi_status,
    }
    ops = {
        "r": wf["r"], "mu": wf["mu"], "x": x,
        "high_abs_flag": wf["high_abs_flag"],
        "v_abs": np.abs(x), "z_sq": x * x,
        "A": amp["A"], "a": amp["a"], "u": amp["u"],
        "mav": amp["mav"], "peak": amp["peak"],
        "peak_to_rms": amp["peak_to_rms"],
        "e": e, "a_env": env["a_env"], "v_env": env["v_env"],
        "e_eps": env["e_eps"], "xi": env["xi"],
        "n_fft": spec["n_fft"], "n_freq": spec["n_freq"],
        "fs_hz": spec["fs_hz"], "delta_f_hz": spec["delta_f_hz"],
        "freq_hz": spec["freq_hz"], "kappa": spec["kappa"],
        "D": spec["D"], "abs_D": spec["abs_D"],
        "p": spec["p"], "S": spec["S"], "q": spec["q"],
        "phase": spec["phase"],
        "A_tot": part["A_tot"], "A_tot_all16": part["A_tot_all16"],
        "pi": part["pi"], "G": part["G"], "eta": part["eta"],
        "LR_sum": part["LR_sum"], "LR_diff": part["LR_diff"],
        "asym": part["asym"],
        "group_left": group_left,
        "complement_left": x - group_left,
        "group_right": group_right,
        "complement_right": x - group_right,
        "status": status,
        "diagnostics": {
            **wf["diagnostics"],
            **amp["diagnostics"],
            **env["diagnostics"],
            **spec["diagnostics"],
            **part["diagnostics"],
            "high_abs_sample_count": int(
                np.count_nonzero(wf["high_abs_flag"])),
            "high_abs_any": bool(np.any(wf["high_abs_flag"])),
            "envelope_weighted_mean_square": env[
                "weighted_mean_square_from_load"],
        },
    }
    ops["operator_metrics"] = native_operator_metrics(ops)
    return ops


# ---------------------------------------------------------------------------
# Fixed-frequency-grid spectral adaptation (hosted separately from native
# identities; operates on native spectral objects, never on 1024-point time)
# ---------------------------------------------------------------------------
def target_frequency_grid(T: int = SPECS.SPECTRAL_GRID_POINTS,
                          f_min: float = SPECS.SPECTRAL_GRID_F_MIN_HZ,
                          f_max: float = SPECS.SPECTRAL_GRID_F_MAX_HZ):
    T = int(T)
    f = np.linspace(float(f_min), float(f_max), T, dtype=np.float64)
    h = (float(f_max) - float(f_min)) / float(T - 1)
    w = np.full(T, h, dtype=np.float64)
    w[0] = h / 2.0
    w[-1] = h / 2.0
    return f, w, h


def adapt_spectral_objects(ops: dict, T: int = SPECS.SPECTRAL_GRID_POINTS):
    """Adapt native spectral objects to the fixed frequency input grid.

    Returns adapted arrays and separate adaptation diagnostics.  Native
    spectral identities are verified elsewhere in ``ops['operator_metrics']``.
    """
    f_nat = np.asarray(ops["freq_hz"], dtype=np.float64)
    n_freq = int(ops["n_freq"])
    delta_f_nat = float(ops["delta_f_hz"])
    f_tgt, w_tgt, h_tgt = target_frequency_grid(T)
    A = np.asarray(ops["A"], dtype=np.float64)
    q_native_defined = np.asarray(ops["status"]["q_defined"], dtype=bool)
    active = q_native_defined
    S_nat = np.asarray(ops["S"], dtype=np.float64)
    D_nat = np.asarray(ops["D"], dtype=np.complex128)
    # shape densities
    q_adapt = np.zeros((T, 2, 8), dtype=np.float64)
    p_adapt = np.zeros((T, 2, 8), dtype=np.float64)
    S_adapt = np.zeros((T, 2, 8), dtype=np.float64)
    q_mass_raw_error = {}
    shape_l1_change = {}
    for side in range(2):
        for m in range(8):
            if not active[side, m]:
                continue
            # native PSD shape density S/A = q/df
            dens = S_nat[:, side, m] / A[side, m]
            dens_t = np.interp(f_tgt, f_nat, dens, left=dens[0],
                               right=dens[-1])
            mass = dens_t * w_tgt
            msum = float(np.sum(mass))
            if msum > 0:
                q_t = mass / msum
            else:
                q_t = np.zeros(T, dtype=np.float64)
            q_adapt[:, side, m] = q_t
            p_adapt[:, side, m] = A[side, m] * q_t
            S_adapt[:, side, m] = p_adapt[:, side, m] / w_tgt
            # diagnostics: native q mass at native grid ==1; compare shapes
            q_nat = ops["q"][:, side, m]
            # L1 distance between shape densities integrated on target vs
            # native; use cumulative density interpolation for comparison.
            cdf_nat = np.cumsum(q_nat)
            cdf_ad_t = np.cumsum(q_t)
            # compare quantile curves at common frequencies (or sample shape)
            dens_ad_at_nat = np.interp(
                f_nat, f_tgt, q_t / w_tgt, left=(q_t / w_tgt)[0],
                right=(q_t / w_tgt)[-1])
            l1 = float(np.sum(np.abs(dens_ad_at_nat - dens) * delta_f_nat))
            shape_l1_change[f"{side}_{m}"] = l1
            q_mass_raw_error[f"{side}_{m}"] = float(abs(msum - 1.0))
    # phase from adapted complex density
    # complex Fourier coefficient density D/N interpolated real/imag
    D_adapt = np.zeros((T, 2, 2, 8), dtype=np.float64)  # freq, re/im, side, m
    for side in range(2):
        for m in range(8):
            re = np.real(D_nat[:, side, m]) / float(ops["n_fft"])
            im = np.imag(D_nat[:, side, m]) / float(ops["n_fft"])
            D_adapt[:, 0, side, m] = np.interp(f_tgt, f_nat, re,
                                               left=re[0], right=re[-1])
            D_adapt[:, 1, side, m] = np.interp(f_tgt, f_nat, im,
                                               left=im[0], right=im[-1])
    D_complex = D_adapt[:, 0] + 1j * D_adapt[:, 1]
    absD_adapt = np.abs(D_complex)
    phase_defined = absD_adapt > 0.0
    phase_adapt = np.zeros((T, 2, 8), dtype=np.float64)
    phase_adapt[phase_defined] = np.angle(D_complex[phase_defined])
    # q sum error on active channels
    q_sums = np.sum(q_adapt, axis=0)
    q_sum_err = float(np.max(np.abs(q_sums[active] - 1.0))) \
        if np.any(active) else 0.0
    target_mass_ratio = np.full((2, 8), np.nan, dtype=np.float64)
    for side in range(2):
        for m in range(8):
            if active[side, m] and A[side, m] > 0:
                target_mass_ratio[side, m] = float(
                    np.sum(p_adapt[:, side, m]) / A[side, m])
    diag = {
        "native_n_freq": n_freq,
        "native_delta_f_hz": delta_f_nat,
        "native_max_freq_hz": float(f_nat[-1]),
        "target_n_freq": int(T),
        "target_spacing_hz": float(h_tgt),
        "target_f_min_hz": float(f_tgt[0]),
        "target_f_max_hz": float(f_tgt[-1]),
        "interpolation_method": "linear_np_interp_in_frequency",
        "target_endpoint_clamped_beyond_native_max":
            bool(f_nat[-1] < f_tgt[-1] - 1e-12),
        "spectral_shape_l1_change_max": (
            float(max(shape_l1_change.values()))
            if shape_l1_change else 0.0),
        "spectral_shape_l1_change_mean": (
            float(np.mean(list(shape_l1_change.values())))
            if shape_l1_change else 0.0),
        "q_mass_raw_sum_error_max": (
            float(max(q_mass_raw_error.values()))
            if q_mass_raw_error else 0.0),
        "q_adapt_sum_max_abs_error_active": q_sum_err,
        "spectral_target_mass_ratio_sum_p_over_A_native_min": (
            float(np.nanmin(target_mass_ratio[active]))
            if np.any(active) else None),
        "spectral_target_mass_ratio_sum_p_over_A_native_max": (
            float(np.nanmax(target_mass_ratio[active]))
            if np.any(active) else None),
        "mass_anchored_to_native_A_c": True,
        "adapted_objects_distinct_from_native_dft_identities": True,
        "adapted_complex_density_not_dft_of_resampled_time": True,
    }
    return {
        "freq_hz": f_tgt,
        "cell_weight_hz": w_tgt,
        "cell_weight_sum_hz": float(np.sum(w_tgt)),
        "D": D_adapt,
        "p": p_adapt,
        "S": S_adapt,
        "q": q_adapt,
        "q_valid": np.broadcast_to(active[None, :, :], q_adapt.shape).copy(),
        "phase": phase_adapt,
        "phase_defined": phase_defined,
        "phase_valid": phase_defined.copy(),
        "diagnostics": diag,
    }
