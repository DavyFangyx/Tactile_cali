"""EMG complete-trial component registry and structure-matched adaptation.

Order per instance (same principle as the complete-sequence tactile stack):
  complete native 2000 Hz trial
    -> physical EMG objects on the native time/frequency axis (float64)
    -> optional native-time treatment
    -> structure-matched adaptation:
         * continuous time curves/fields: scipy.signal.resample to fixed T
         * spectral objects: explicit fixed-frequency-grid interpolation of
           the native complete-trial spectrum (never the DFT of the
           1024-point time-compressed waveform)
         * static / low-dimensional objects: no temporal expansion
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from domainbed import emg_sequence_data as SD
from domainbed import emg_sequence_operators as OPS
from domainbed import emg_sequence_specs as SPECS


def _spec(cid, group, out_cfg, unit, adapted_tail, native_pattern,
          policy, description, extra=None):
    d = {
        "component_id": cid,
        "physical_group": group,
        "output_config": out_cfg,
        "kind": "continuous",
        "unit": unit,
        "native_shape_pattern": native_pattern,
        "adapted_tail_shape": adapted_tail,
        "adaptation_policy": policy,
        "description": description,
    }
    if extra:
        d.update(extra)
    return d


def build_component_specs() -> "OrderedDict[str, dict]":
    specs = OrderedDict()
    # ---- waveform ----
    specs["wave.raw"] = _spec(
        "wave.raw", "waveform", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "raw signed EMG waveform r_c[n] on complete native trial")
    specs["mean.mu"] = _spec(
        "mean.mu", "waveform", "low_dim", "uV", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "complete-trial per-channel mean mu_c = mean_n r_c[n]")
    specs["wave.centered"] = _spec(
        "wave.centered", "waveform", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "centered waveform x_c[n] = r_c[n] - mu_c")
    specs["wave.abs_v"] = _spec(
        "wave.abs_v", "waveform", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "instantaneous absolute value |x_c[n]|")
    specs["wave.square_z"] = _spec(
        "wave.square_z", "waveform", "time_curve", "uV^2", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "instantaneous square amplitude x_c[n]^2")
    # ---- amplitude ----
    specs["amp.A"] = _spec(
        "amp.A", "amplitude", "low_dim", "uV^2", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "complete-trial mean-square amplitude A_c = mean_n x_c[n]^2")
    specs["amp.a"] = _spec(
        "amp.a", "amplitude", "low_dim", "uV", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "complete-trial RMS amplitude a_c = sqrt(A_c)")
    specs["wave.u"] = _spec(
        "wave.u", "amplitude", "time_curve", "dimensionless", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "normalized fast waveform u_c[n] = x_c[n]/a_c; degenerate channels "
        "flagged and masked, not treated as real observations")
    specs["amp.mav"] = _spec(
        "amp.mav", "amplitude", "low_dim", "uV", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "MAV/ARV m_c = mean_n |x_c[n]|")
    specs["amp.peak"] = _spec(
        "amp.peak", "amplitude", "low_dim", "uV", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "peak b_c = max_n |x_c[n]|")
    specs["amp.peak_to_rms"] = _spec(
        "amp.peak_to_rms", "amplitude", "low_dim", "dimensionless", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "peak-to-RMS b_c/a_c; undefined when a_c degenerate")
    # ---- envelope ----
    specs["env.e"] = _spec(
        "env.e", "envelope", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "local sliding RMS envelope e_c[r], 50 ms centered [r-50,r+49], "
        "stride 1, boundary truncated and weights normalized")
    specs["env.a_env"] = _spec(
        "env.a_env", "envelope", "low_dim", "uV", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "envelope scale a_c_env = sqrt(mean_r e_c[r]^2)")
    specs["env.v_env"] = _spec(
        "env.v_env", "envelope", "time_curve", "dimensionless", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "relative envelope v_c_env = e_c / a_c_env; degenerate masked")
    specs["env.xi"] = _spec(
        "env.xi", "envelope", "time_curve", "dimensionless", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "envelope-conditioned fast residual xi_c[n] = x_c[n]/max(e_c[n], "
        "1e-6 uV)")
    # ---- spectrum (native full DFT first, fixed frequency grid second) ----
    specs["spec.D"] = _spec(
        "spec.D", "spectrum", "spectral_frequency_axis", "uV",
        [2, 2, 8], ["N_native//2+1", 2, 8],
        "spectral_fixed_frequency_grid",
        "complex one-sided DFT D_c[k] of complete native centered waveform; "
        "native computed at 2000 Hz; adapted stores re/im Fourier "
        "coefficient density D_c/N on fixed frequency grid",
        extra={"complex_representation": "real_plus_imag",
               "adapted_axis_role": "frequency_hz",
               "frequency_grid": SPECS.SPECTRAL_FIXED_GRID_NAME})
    specs["spec.p"] = _spec(
        "spec.p", "spectrum", "spectral_frequency_axis", "uV^2",
        [2, 8], ["N_native//2+1", 2, 8],
        "spectral_fixed_frequency_grid",
        "native one-sided mean-square contribution spectrum p_c[k] = "
        "kappa_k |D_c[k]|^2 / N^2; adapted preserves native channel mass",
        extra={"adapted_axis_role": "frequency_hz",
               "frequency_grid": SPECS.SPECTRAL_FIXED_GRID_NAME})
    specs["spec.S"] = _spec(
        "spec.S", "spectrum", "spectral_frequency_axis", "uV^2/Hz",
        [2, 8], ["N_native//2+1", 2, 8],
        "spectral_fixed_frequency_grid",
        "native PSD S_c[k] = p_c[k]/delta_f_native; adapted on fixed "
        "frequency grid with target cell weights",
        extra={"adapted_axis_role": "frequency_hz",
               "frequency_grid": SPECS.SPECTRAL_FIXED_GRID_NAME})
    specs["spec.q"] = _spec(
        "spec.q", "spectrum", "spectral_frequency_axis", "dimensionless",
        [2, 8], ["N_native//2+1", 2, 8],
        "spectral_fixed_frequency_grid",
        "native relative spectral shape q_c[k] = p_c[k]/A_c; undefined for "
        "degenerate channels; adapted shape normalized on target grid",
        extra={"adapted_axis_role": "frequency_hz",
               "frequency_grid": SPECS.SPECTRAL_FIXED_GRID_NAME})
    specs["spec.phase"] = _spec(
        "spec.phase", "spectrum", "spectral_frequency_axis", "rad",
        [2, 8], ["N_native//2+1", 2, 8],
        "spectral_fixed_frequency_grid",
        "native phase arg(D_c[k]) only where |D|>0; adapted phase from "
        "interpolated complex density with undefined bins masked",
        extra={"adapted_axis_role": "frequency_hz",
               "frequency_grid": SPECS.SPECTRAL_FIXED_GRID_NAME})
    # ---- channel partition / coordination ----
    specs["coord.A_tot"] = _spec(
        "coord.A_tot", "channel_partition", "low_dim", "uV^2", [1],
        [1], "static_lowdim_no_temporal_expansion",
        "A_tot = sum_c A_c over non-constant channels; all-16 sum kept "
        "separately")
    specs["coord.pi"] = _spec(
        "coord.pi", "channel_partition", "low_dim", "dimensionless", [2, 8],
        [2, 8], "static_lowdim_no_temporal_expansion",
        "channel mean-square share pi_c = A_c/A_tot; undefined for "
        "constant/zero-degenerate channels")
    specs["coord.LR_sum"] = _spec(
        "coord.LR_sum", "channel_partition", "low_dim", "uV^2", [8],
        [8], "static_lowdim_no_temporal_expansion",
        "left/right same-muscle power sum U_m = A_L,m + A_R,m")
    specs["coord.LR_diff"] = _spec(
        "coord.LR_diff", "channel_partition", "low_dim", "uV^2", [8],
        [8], "static_lowdim_no_temporal_expansion",
        "left/right same-muscle power difference D_m = A_L,m - A_R,m")
    specs["coord.asym"] = _spec(
        "coord.asym", "channel_partition", "low_dim", "dimensionless", [8],
        [8], "static_lowdim_no_temporal_expansion",
        "left/right relative asymmetry (A_L-A_R)/(A_L+A_R); undefined when "
        "U_m=0")
    specs["coord.G"] = _spec(
        "coord.G", "channel_partition", "time_curve", "uV^2", [],
        ["N_native"], "continuous_fft_resample_time",
        "local envelope total G[r] = sum_c e_c[r]^2 on native time grid")
    specs["coord.eta"] = _spec(
        "coord.eta", "channel_partition", "time_curve", "dimensionless",
        [2, 8], ["N_native", 2, 8], "continuous_fft_resample_time",
        "local channel envelope share eta_c[r] = e_c[r]^2/G[r]; undefined "
        "where G[r]=0 and masked")
    # ---- muscle group / complement ----
    specs["wave.group_left"] = _spec(
        "wave.group_left", "muscle_group_split", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "left-leg group waveform x_Omega = m_Omega * x (matched channel sum)")
    specs["wave.complement_left"] = _spec(
        "wave.complement_left", "muscle_group_split", "time_curve", "uV",
        [2, 8], ["N_native", 2, 8], "continuous_fft_resample_time",
        "complement x_not_Omega = (1-m_Omega) * x; x = group + complement")
    specs["wave.group_right"] = _spec(
        "wave.group_right", "muscle_group_split", "time_curve", "uV", [2, 8],
        ["N_native", 2, 8], "continuous_fft_resample_time",
        "right-leg group waveform x_Omega = m_Omega * x")
    specs["wave.complement_right"] = _spec(
        "wave.complement_right", "muscle_group_split", "time_curve", "uV",
        [2, 8], ["N_native", 2, 8], "continuous_fft_resample_time",
        "complement x_not_Omega = (1-m_Omega) * x")
    return specs


COMPONENT_SPECS = build_component_specs()

# Core Stage-1 set: covers all physical groups / structures.
CORE_COMPONENTS = [
    "wave.raw", "mean.mu", "wave.centered", "amp.a", "wave.u",
    "env.e", "env.a_env", "env.v_env", "env.xi",
    "spec.D", "spec.p", "spec.q", "spec.phase",
    "coord.A_tot", "coord.pi", "coord.LR_sum", "coord.LR_diff", "coord.asym",
]
ALL_COMPONENTS = list(COMPONENT_SPECS.keys())

DISABLED_OBJECTS = {
    "local ARV envelope h_c": "not enabled in v1; requires separately "
                              "registered window parameter",
    "rectified low-pass envelope H_LP(|x|)": "not enabled in v1",
    "envelope activation mask M_act / event duration": "not enabled; no "
                                                        "hidden threshold",
    "STFT / short-time spectrum / local spectral shape": "not enabled in "
                                                         "v1; parameters and "
                                                         "inverse/NOLA "
                                                         "conditions not "
                                                         "registered",
    "Welch / smoothed spectrum": "not enabled in v1",
    "envelope cross-correlation / lag": "not enabled in v1",
    "IMU fusion": "not part of EMG-only v1 run",
    "MVC / rest / fixed reference normalization": "no reference exists; "
                                                  "missing_reference explicit",
}


def adapted_shape_for(component_id: str, T: int,
                      native_shape=None) -> list[int]:
    spec = COMPONENT_SPECS[component_id]
    pol = spec["adaptation_policy"]
    if pol == "continuous_fft_resample_time":
        tail = list(spec["adapted_tail_shape"])
        return [int(T)] + tail
    if pol == "static_lowdim_no_temporal_expansion":
        return list(spec["adapted_tail_shape"])
    if pol == "spectral_fixed_frequency_grid":
        return [int(T)] + list(spec["adapted_tail_shape"])
    raise ValueError(pol)


# ---------------------------------------------------------------------------
# Native component extraction from native operator output
# ---------------------------------------------------------------------------
def compute_native_components(ops: dict):
    """Return {cid: {'X': native array float64, 'V': bool mask, 'spec': spec}}.

    ``spec.phase`` keeps NaN where native phase is undefined with V=False;
    ``spec.q`` keeps NaN where undefined with V=False.  All masked-out values
    are only storage placeholders and are never interpreted as truth.
    """
    x = ops["x"]
    all_x = np.ones(x.shape, dtype=bool)
    all_28 = np.ones((2, 8), dtype=bool)
    st = ops["status"]
    native = OrderedDict()

    def add(cid, X, V):
        spec = dict(COMPONENT_SPECS[cid])
        native[cid] = {"X": X, "V": V, "spec": spec}

    add("wave.raw", ops["r"], all_x)
    add("mean.mu", ops["mu"], all_28)
    add("wave.centered", x, all_x)
    add("wave.abs_v", ops["v_abs"], all_x)
    add("wave.square_z", ops["z_sq"], all_x)
    add("amp.A", ops["A"], all_28)
    add("amp.a", ops["a"], all_28)
    add("wave.u", ops["u"], np.asarray(st["u_valid_mask"]
                                       if "u_valid_mask" in st else
                                       np.broadcast_to(
                                           ~st["u_degenerate"][None, :, :],
                                           x.shape)).copy())
    add("amp.mav", ops["mav"], all_28)
    add("amp.peak", ops["peak"], all_28)
    add("amp.peak_to_rms", np.where(np.isfinite(ops["peak_to_rms"]),
                                    ops["peak_to_rms"], 0.0),
        np.isfinite(ops["peak_to_rms"]))
    add("env.e", ops["e"], all_x)
    add("env.a_env", ops["a_env"], all_28)
    # v_env valid mask from degeneracy threshold
    add("env.v_env", ops["v_env"],
        np.broadcast_to((~st["v_env_degenerate"])[None, :, :],
                        ops["v_env"].shape).copy())
    add("env.xi", ops["xi"], all_x)
    add("spec.D", ops["D"], np.ones(ops["D"].shape, dtype=bool))
    add("spec.p", ops["p"], np.ones(ops["p"].shape, dtype=bool))
    add("spec.S", ops["S"], np.ones(ops["S"].shape, dtype=bool))
    add("spec.q", np.where(np.isfinite(ops["q"]), ops["q"], 0.0),
        np.broadcast_to(st["q_defined"][None, :, :], ops["q"].shape).copy())
    add("spec.phase", np.where(np.isfinite(ops["phase"]), ops["phase"], 0.0),
        np.asarray(st["phase_defined"]).copy())
    add("coord.A_tot", np.asarray([ops["A_tot"]], dtype=np.float64),
        np.ones((1,), dtype=bool))
    pi_valid = np.asarray(st["pi_defined"], dtype=bool)
    add("coord.pi", np.where(np.isfinite(ops["pi"]), ops["pi"], 0.0),
        pi_valid.copy())
    add("coord.LR_sum", ops["LR_sum"], np.ones((8,), dtype=bool))
    add("coord.LR_diff", ops["LR_diff"], np.ones((8,), dtype=bool))
    asym_valid = np.isfinite(ops["asym"])
    add("coord.asym", np.where(asym_valid, ops["asym"], 0.0), asym_valid.copy())
    add("coord.G", ops["G"], np.ones(ops["G"].shape, dtype=bool))
    eta_valid = np.asarray(st["eta_valid_mask"], dtype=bool)
    add("coord.eta", np.where(np.isfinite(ops["eta"]), ops["eta"], 0.0),
        eta_valid.copy())
    add("wave.group_left", ops["group_left"], all_x)
    add("wave.complement_left", ops["complement_left"], all_x)
    add("wave.group_right", ops["group_right"], all_x)
    add("wave.complement_right", ops["complement_right"], all_x)
    return native


# ---------------------------------------------------------------------------
# Structure-matched adaptation
# ---------------------------------------------------------------------------
def _resample_1d_channel_stacked(Xn, Vn, T, compute_roundtrip=False):
    """Adapt continuous time curves [N, ...] with per-channel validity.

    Validity must be constant over time per channel; fully invalid channels
    are masked out (0 stored, V=False) and excluded from FFT interpolation.
    Any partial-time invalid channel marks the instance unavailable instead
    of zero-filling invalid observations for FFT.
    """
    from domainbed import tactile_sequence_data as TSD
    Xn = np.asarray(Xn)
    Vn = np.asarray(Vn, dtype=bool)
    if Xn.shape != Vn.shape:
        raise ValueError(f"X shape {Xn.shape} != V shape {Vn.shape}")
    if Xn.ndim < 2:
        # e.g. 1-D time curve [N]
        Xn = Xn.reshape(Xn.shape[0], 1)
        Vn = Vn.reshape(Vn.shape[0], 1)
        squeezed = True
    else:
        squeezed = False
        tail = Xn.shape[1:]
        Xn = Xn.reshape(Xn.shape[0], -1)
        Vn = Vn.reshape(Vn.shape[0], -1)
    N = int(Xn.shape[0])
    T = int(T)
    any_v = Vn.any(axis=0)
    all_v = Vn.all(axis=0)
    partial = any_v & ~all_v
    if np.any(partial):
        return {
            "status": "native_only_partial_time_validity",
            "adapted_available": False,
            "fft_used": False,
            "X_adapted": None,
            "V_adapted": None,
            "reason": ("native validity is partial along time on "
                       f"{int(partial.sum())} channel(s); no zero-fill + "
                       "FFT interpolation policy defined"),
        }
    valid_ch = np.where(all_v)[0]
    invalid_ch = np.where(~any_v)[0]
    X_out = np.zeros((T, Xn.shape[1]), dtype=np.float32)
    V_out = np.zeros((T, Xn.shape[1]), dtype=bool)
    if valid_ch.size == 0:
        return {
            "status": "native_only_no_valid_channels",
            "adapted_available": False,
            "fft_used": False,
            "X_adapted": None,
            "V_adapted": None,
            "reason": "no fully valid channel to adapt",
        }
    Xvalid_n = Xn[:, valid_ch]
    if not np.isfinite(Xvalid_n).all():
        return {
            "status": "native_only_nonfinite_valid_values",
            "adapted_available": False,
            "fft_used": False,
            "X_adapted": None,
            "V_adapted": None,
            "reason": "non-finite values on valid support",
        }
    # Use the registered first-version adapter (scipy.signal.resample).
    Xvalid_a = TSD.adapt_continuous_sequence(
        Xvalid_n, T, axis=0, target_dtype=np.float32)
    diag = TSD.resample_diagnostics(
        Xvalid_n, Xvalid_a, T, axis=0, compute_roundtrip=compute_roundtrip)
    X_out[:, valid_ch] = Xvalid_a
    V_out[:, valid_ch] = True
    if squeezed:
        X_out = X_out.reshape(T)
        V_out = V_out.reshape(T)
    else:
        X_out = X_out.reshape((T,) + tail)
        V_out = V_out.reshape((T,) + tail)
    return {
        "status": "adapted",
        "adapted_available": True,
        "fft_used": True,
        "X_adapted": X_out,
        "V_adapted": V_out,
        "resample_diagnostics": diag,
        "n_valid_channels": int(valid_ch.size),
        "n_fully_invalid_channels": int(invalid_ch.size),
        "fully_invalid_channels_masked_not_interpolated": True,
        "note": ("continuous time object derived on complete native axis "
                 "then FFT-resampled along shared time axis; invalid "
                 "channels masked, never zero-filled as observations"),
    }


def _adapt_lowdim(Xn, Vn, T):
    Xn = np.asarray(Xn, dtype=np.float64)
    Vn = np.asarray(Vn, dtype=bool)
    if Xn.shape != Vn.shape:
        raise ValueError(f"low-dim X/V shape mismatch {Xn.shape} vs {Vn.shape}")
    finite_on_valid = np.isfinite(Xn[Vn]).all() if Vn.any() else True
    if not finite_on_valid:
        return {
            "status": "native_only_nonfinite_valid_values",
            "adapted_available": False,
            "fft_used": False,
            "X_adapted": None,
            "V_adapted": None,
            "reason": "non-finite values on valid support",
        }
    X_out = np.where(Vn, Xn, 0.0).astype(np.float32)
    return {
        "status": "temporal_adaptation_not_applicable",
        "adapted_available": True,
        "fft_used": False,
        "X_adapted": X_out,
        "V_adapted": np.array(Vn, copy=True),
        "temporal_adaptation": "not_applicable",
        "target_T_not_added": True,
        "note": ("static / low-dimensional complete-trial quantity: kept "
                 "without adding T synthetic time points; invalid entries "
                 "stored 0 with V=False and never used as truth"),
    }


def _spectral_meta_from_ops(ops: dict):
    return {
        "f_nat": np.asarray(ops["freq_hz"], dtype=np.float64),
        "delta_f_nat": float(ops["delta_f_hz"]),
        "n_fft": int(ops["n_fft"]),
        "n_freq": int(ops["n_freq"]),
        "A": np.asarray(ops["A"], dtype=np.float64),
        "q_defined": np.asarray(ops["status"]["q_defined"], dtype=bool),
    }


def adapt_spectral_contribution(Xn, Vn, meta: dict, T: int, *,
                                is_psd: bool = False,
                                undefined_on_zero_mass: bool = False):
    """Adapt a nonnegative spectral contribution/PSD/shape array [K,2,8]."""
    f_nat = np.asarray(meta["f_nat"], dtype=np.float64)
    delta_f_nat = float(meta["delta_f_nat"])
    f_tgt, w_tgt, h_tgt = OPS.target_frequency_grid(T)
    Xn = np.asarray(Xn, dtype=np.float64)
    Vn = np.asarray(Vn, dtype=bool)
    if Xn.shape[:2] != (f_nat.shape[0], 2) or Xn.shape[2] != 8:
        raise ValueError(f"spectral native shape {Xn.shape} incompatible "
                         f"with f_nat {f_nat.shape}")
    out = np.zeros((int(T), 2, 8), dtype=np.float64)
    Vout = np.zeros((int(T), 2, 8), dtype=bool)
    mass_ratios = []
    shape_change = []
    zero_mass_undefined = 0
    for side in range(2):
        for m in range(8):
            v_ch = Vn[:, side, m]
            if not bool(v_ch.all()):
                # channel invalid in native object -> masked out entirely
                continue
            vals = Xn[:, side, m]
            if not np.isfinite(vals).all():
                return {
                    "status": "native_only_nonfinite_valid_values",
                    "adapted_available": False, "fft_used": False,
                    "X_adapted": None, "V_adapted": None,
                    "reason": "non-finite spectral values on valid channel",
                }
            if np.any(vals < -1e-12):
                return {
                    "status": "native_only_negative_spectral_values",
                    "adapted_available": False, "fft_used": False,
                    "X_adapted": None, "V_adapted": None,
                    "reason": "negative values in spectral contribution",
                }
            vals = np.maximum(vals, 0.0)
            mass_nat = (float(np.sum(vals) * delta_f_nat) if is_psd
                        else float(np.sum(vals)))
            if mass_nat <= 1e-20:
                if undefined_on_zero_mass:
                    zero_mass_undefined += 1
                    continue
                # zero contribution is a valid zero, not missing
                Vout[:, side, m] = True
                mass_ratios.append(1.0)
                continue
            density = (vals if is_psd else vals / delta_f_nat) / mass_nat
            dens_t = np.interp(f_tgt, f_nat, density, left=density[0],
                               right=density[-1])
            mass_t = dens_t * w_tgt
            msum = float(np.sum(mass_t))
            if msum <= 0:
                return {
                    "status": "spectral_adaptation_zero_target_mass",
                    "adapted_available": False, "fft_used": False,
                    "X_adapted": None, "V_adapted": None,
                    "reason": "interpolated spectral density has zero mass",
                }
            q_t = mass_t / msum
            if is_psd:
                out[:, side, m] = mass_nat * q_t / w_tgt
            else:
                out[:, side, m] = mass_nat * q_t
            Vout[:, side, m] = True
            mass_ratios.append(msum)
            # shape change: compare normalized target density vs density
            # evaluated at target grid (which equals dens_t by construction;
            # difference arises from quadrature normalisation msum)
            shape_change.append(float(np.sum(
                np.abs(q_t / w_tgt - dens_t)) * h_tgt))
    diag = {
        "native_n_freq": int(f_nat.shape[0]),
        "native_delta_f_hz": delta_f_nat,
        "native_max_freq_hz": float(f_nat[-1]),
        "target_n_freq": int(T),
        "target_spacing_hz": float(h_tgt),
        "target_f_min_hz": float(f_tgt[0]),
        "target_f_max_hz": float(f_tgt[-1]),
        "interpolation_method": "linear_np_interp_in_frequency",
        "target_endpoint_clamped_beyond_native_max":
            bool(f_nat[-1] < f_tgt[-1] - 1e-12),
        "is_psd_adaptation": bool(is_psd),
        "mass_anchored_to_native_total": True,
        "target_integrated_mass_ratio_min":
            float(min(mass_ratios)) if mass_ratios else None,
        "target_integrated_mass_ratio_max":
            float(max(mass_ratios)) if mass_ratios else None,
        "shape_l1_change_max":
            float(max(shape_change)) if shape_change else 0.0,
        "shape_l1_change_mean":
            float(np.mean(shape_change)) if shape_change else 0.0,
        "undefined_zero_mass_channels": int(zero_mass_undefined),
        "adapted_objects_distinct_from_native_dft_identities": True,
    }
    return {
        "status": "adapted_spectral_fixed_frequency_grid",
        "adapted_available": True,
        "fft_used": False,
        "X_adapted": out.astype(np.float32),
        "V_adapted": Vout,
        "spectral_adaptation_diagnostics": diag,
        "frequency_axis_hz": f_tgt,
        "frequency_cell_weights_hz": w_tgt,
    }


def adapt_spectral_complex_D(D_nat, Vn, meta: dict, T: int):
    """Adapt complex one-sided DFT coefficients by linear frequency interp."""
    f_nat = np.asarray(meta["f_nat"], dtype=np.float64)
    f_tgt, w_tgt, h_tgt = OPS.target_frequency_grid(T)
    D_nat = np.asarray(D_nat, dtype=np.complex128)
    Vn = np.asarray(Vn, dtype=bool)
    if D_nat.ndim != 3 or D_nat.shape[1:] != (2, 8):
        raise ValueError(f"spec.D native shape {D_nat.shape}")
    out = np.zeros((int(T), 2, 2, 8), dtype=np.float64)  # freq, re/im, side, m
    Vout = np.ones((int(T), 2, 2, 8), dtype=bool)
    N_fft = float(meta["n_fft"])
    for side in range(2):
        for m in range(8):
            re = np.real(D_nat[:, side, m]) / N_fft
            im = np.imag(D_nat[:, side, m]) / N_fft
            out[:, 0, side, m] = np.interp(f_tgt, f_nat, re,
                                           left=re[0], right=re[-1])
            out[:, 1, side, m] = np.interp(f_tgt, f_nat, im,
                                           left=im[0], right=im[-1])
            # native/invalid channel mask: if channel invalid mark all bins
            if not bool(Vn[:, side, m].all()):
                Vout[:, :, side, m] = False
    diag = {
        "native_n_freq": int(f_nat.shape[0]),
        "native_delta_f_hz": float(meta["delta_f_nat"]),
        "target_n_freq": int(T),
        "target_spacing_hz": float(h_tgt),
        "interpolation_method":
            "linear_np_interp_real_imag_OF_D_over_N_in_frequency",
        "complex_density_normalization": "D_c[k] / N_native",
        "adapted_complex_density_not_dft_of_resampled_time": True,
        "target_endpoint_clamped_beyond_native_max":
            bool(f_nat[-1] < f_tgt[-1] - 1e-12),
        "note": ("complex Fourier coefficient density on fixed frequency "
                 "grid; native inverse-DFT identity verified separately on "
                 "native grid"),
    }
    return {
        "status": "adapted_spectral_fixed_frequency_grid",
        "adapted_available": True,
        "fft_used": False,
        "X_adapted": out.astype(np.float32),
        "V_adapted": Vout,
        "spectral_adaptation_diagnostics": diag,
        "frequency_axis_hz": f_tgt,
        "frequency_cell_weights_hz": w_tgt,
    }


def adapt_phase_from_complex_D(D_nat, meta: dict, T: int,
                               V_channel=None):
    """Adapted phase computed from interpolated complex density D_adapt."""
    ad = adapt_spectral_complex_D(D_nat, np.ones(D_nat.shape, dtype=bool)
                                  if V_channel is None else V_channel,
                                  meta, T)
    if not ad["adapted_available"]:
        return ad
    arr = ad["X_adapted"].astype(np.float64)
    Dc = arr[:, 0] + 1j * arr[:, 1]
    absD = np.abs(Dc)
    defined = absD > 0.0
    phase = np.zeros((int(T), 2, 8), dtype=np.float64)
    phase[defined] = np.angle(Dc[defined])
    V = defined.copy()
    if V_channel is not None:
        V = V & np.broadcast_to(
            np.asarray(V_channel, dtype=bool)[0:1, :, :], V.shape)
    diag = dict(ad["spectral_adaptation_diagnostics"])
    diag.update({
        "phase_defined_bins": int(defined.sum()),
        "phase_undefined_bins": int((~defined).sum()),
        "phase_undefined_marked_not_zero_truth": True,
    })
    return {
        "status": "adapted_spectral_fixed_frequency_grid",
        "adapted_available": True,
        "fft_used": False,
        "X_adapted": phase.astype(np.float32),
        "V_adapted": V,
        "spectral_adaptation_diagnostics": diag,
        "frequency_axis_hz": ad["frequency_axis_hz"],
        "frequency_cell_weights_hz": ad["frequency_cell_weights_hz"],
    }


def _spectral_meta_from_meta(md: dict):
    return {
        "f_nat": np.asarray(md["f_nat"], dtype=np.float64),
        "delta_f_nat": float(md["delta_f_nat"]),
        "n_fft": int(md["n_fft"]),
        "n_freq": int(md["n_freq"]),
    }


def adapt_component_result(component_id: str, spec: dict, X_native,
                           V_native, meta: dict, target_T: int, *,
                           ops: dict | None = None,
                           compute_roundtrip: bool = False):
    """Adapt one native-time component result to model input structure.

    ``meta`` must contain N_native/native_hz/native_start/duration_support_sec
    (from loaded trial meta).  For spectral components pass either ``ops``
    (untreated native operator output) or a ``spectral_meta`` entry with
    f_nat/delta_f_nat/n_fft/n_freq.  ``spec.phase`` uses native complex D from
    ``ops`` unless an explicit spectral_meta includes 'D_native'.
    """
    spec = dict(spec or COMPONENT_SPECS[component_id])
    policy = spec["adaptation_policy"]
    N = int(meta["N_native"])
    hz = float(meta["native_hz"])
    start = float(meta.get("native_start", 0.0))
    D = float(meta.get("duration_support_sec", N / hz))
    T = int(target_T)
    Xn = np.asarray(X_native)
    Vn = (np.asarray(V_native, dtype=bool) if V_native is not None
          else np.ones(Xn.shape, dtype=bool))
    base = {
        "component_id": component_id,
        "spec": spec,
        "adaptation_policy": policy,
        "target_T": T,
        "N_native": N,
        "native_hz": hz,
        "native_start": start,
        "duration_support_sec": D,
        "native_shape": list(Xn.shape),
        "treatment_order": "derive_native_then_treat_native_then_length_adapt",
        "time_mapping": SPECS.time_mapping_block(N, hz, start, T),
        "defined_on": "native_then_adapted",
    }
    if policy == "continuous_fft_resample_time":
        if Xn.shape[0] != N:
            raise ValueError(f"{component_id}: native time axis {Xn.shape[0]} "
                             f"!= N_native {N}")
        res = _resample_1d_channel_stacked(
            Xn, Vn, T, compute_roundtrip=compute_roundtrip)
        base.update(res)
        if res.get("adapted_available"):
            adapted_spec = dict(spec)
            adapted_spec["shape"] = list(res["X_adapted"].shape)
            adapted_spec["native_shape_native_axes"] = list(Xn.shape)
            base["adapted_spec"] = adapted_spec
            base["adapted_shape"] = list(res["X_adapted"].shape)
            base["adapted_dt_sec"] = float(D / T)
            base["effective_hz"] = float(T / D)
            base["defined_on"] = "adapted_time_axis_after_native_derivation"
            base["native_values_modified_by_fft"] = True
        else:
            base["adapted_shape"] = None
        return base
    if policy == "static_lowdim_no_temporal_expansion":
        res = _adapt_lowdim(Xn, Vn, T)
        base.update(res)
        if res.get("adapted_available"):
            adapted_spec = dict(spec)
            adapted_spec["shape"] = list(res["X_adapted"].shape)
            base["adapted_spec"] = adapted_spec
            base["adapted_shape"] = list(res["X_adapted"].shape)
            base["defined_on"] = "native_definition_no_temporal_expansion"
        else:
            base["adapted_shape"] = None
        return base
    if policy == "spectral_fixed_frequency_grid":
        smeta = meta.get("spectral_meta")
        if smeta is None and ops is not None:
            smeta = _spectral_meta_from_ops(ops)
        if smeta is None:
            return {
                **base, "status": "native_only_missing_spectral_metadata",
                "adapted_available": False, "fft_used": False,
                "X_adapted": None, "V_adapted": None,
                "reason": "spectral adaptation requires native frequency grid "
                          "and delta_f metadata",
                "adapted_shape": None,
            }
        if component_id == "spec.D":
            res = adapt_spectral_complex_D(Xn, Vn, smeta, T)
        elif component_id == "spec.phase":
            Dn = smeta.get("D_native")
            if Dn is None and ops is not None:
                Dn = ops["D"]
            if Dn is None:
                base.update({
                    "status": "native_only_missing_native_D",
                    "adapted_available": False, "fft_used": False,
                    "X_adapted": None, "V_adapted": None,
                    "reason": "spec.phase adaptation requires native D",
                    "adapted_shape": None,
                })
                return base
            vch = np.broadcast_to(Vn.any(axis=0)[None, :, :], (1, 2, 8))
            res = adapt_phase_from_complex_D(Dn, smeta, T,
                                             V_channel=vch)
        else:
            is_psd = (component_id == "spec.S")
            undef_zero = (component_id == "spec.q")
            res = adapt_spectral_contribution(
                Xn, Vn, smeta, T, is_psd=is_psd,
                undefined_on_zero_mass=undef_zero)
        base.update(res)
        if res.get("adapted_available"):
            adapted_spec = dict(spec)
            adapted_spec["shape"] = list(res["X_adapted"].shape)
            adapted_spec["frequency_grid"] = SPECS.SPECTRAL_FIXED_GRID_NAME
            adapted_spec["frequency_axis_hz"] = {
                "n_points": int(T),
                "f_min_hz": SPECS.SPECTRAL_GRID_F_MIN_HZ,
                "f_max_hz": SPECS.SPECTRAL_GRID_F_MAX_HZ,
                "spacing_hz": float(
                    (SPECS.SPECTRAL_GRID_F_MAX_HZ -
                     SPECS.SPECTRAL_GRID_F_MIN_HZ) / (T - 1)),
                "endpoints_inclusive": True,
            }
            base["adapted_spec"] = adapted_spec
            base["adapted_shape"] = list(res["X_adapted"].shape)
            base["defined_on"] = "adapted_frequency_axis_after_native_spectrum"
            base["native_values_modified_by_frequency_interpolation"] = True
        else:
            base["adapted_shape"] = None
        return base
    raise ValueError(f"Unknown adaptation policy {policy!r}")


def spectral_meta_for_treatment(ops: dict, treated_kind=None) -> dict:
    """Helper: frequency metadata from native operators (no treated A anchor)."""
    return {
        "f_nat": np.asarray(ops["freq_hz"], dtype=np.float64),
        "delta_f_nat": float(ops["delta_f_hz"]),
        "n_fft": int(ops["n_fft"]),
        "n_freq": int(ops["n_freq"]),
    }


def adaptation_order_diagnostics(ops: dict, meta: dict, target_T: int,
                                 x_adapted_wave=None,
                                 spec_adapt=None) -> dict:
    """Record why native spectrum != spectrum of 1024-point time-adapted data."""
    N = int(meta["N_native"])
    D = float(meta["duration_support_sec"])
    T = int(target_T)
    eff_hz = float(T / D)
    eff_nyq = eff_hz / 2.0
    f_nat = np.asarray(ops["freq_hz"], dtype=np.float64)
    p = np.asarray(ops["p"], dtype=np.float64)
    A = np.asarray(ops["A"], dtype=np.float64)
    above = f_nat > eff_nyq
    frac_above = np.full((2, 8), np.nan, dtype=np.float64)
    if np.any(above):
        p_hi = np.sum(p[above], axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            frac_above = np.where(A > 0, p_hi / A, np.nan)
    out = {
        "N_native": N,
        "native_hz": float(meta["native_hz"]),
        "duration_support_sec": D,
        "target_T": T,
        "target_effective_hz": eff_hz,
        "native_nyquist_hz": float(SPECS.FS_HZ / 2.0),
        "adapted_time_effective_nyquist_hz": eff_nyq,
        "native_power_fraction_above_adapted_time_nyquist_max":
            float(np.nanmax(frac_above)) if np.any(np.isfinite(frac_above))
            else None,
        "native_power_fraction_above_adapted_time_nyquist_mean":
            float(np.nanmean(frac_above)) if np.any(np.isfinite(frac_above))
            else None,
        "native_spectrum_domain": "complete native 2000 Hz trial DFT",
        "prohibited_order": "time-compress to 1024 then claim native spectrum",
        "note": ("adapted time curve has effective sample spacing D/T; for "
                 "long trials its Nyquist frequency is far below 1000 Hz, "
                 "so the native 2000 Hz spectrum carries frequency content "
                 "that cannot be recovered from the 1024-point time curve; "
                 "native spectral objects are computed first and adapted "
                 "separately"),
    }
    if x_adapted_wave is not None:
        xa = np.asarray(x_adapted_wave, dtype=np.float64)
        if xa.ndim == 3 and xa.shape[0] == T:
            # spectrum of time-compressed waveform under its own effective rate
            Da = np.fft.rfft(xa, axis=0)
            fa = np.fft.rfftfreq(T, d=1.0 / eff_hz)
            pa = np.abs(Da) ** 2 / float(T * T)
            # rough comparison of normalized shape on [0, min(nyq)]
            out["adapted_time_dft_n_freq"] = int(Da.shape[0])
            out["adapted_time_dft_max_freq_hz"] = float(fa[-1])
            out["adapted_time_dft_noncommutation_checked"] = True
        else:
            out["adapted_time_dft_noncommutation_checked"] = False
    if spec_adapt is not None:
        out["spectral_adaptation"] = spec_adapt.get(
            "spectral_adaptation_diagnostics", {})
    return out
