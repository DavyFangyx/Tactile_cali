"""Specification constants, task card and schema helpers for the EMG
complete-instance full-sequence HAR protocol (v1, 2026-12-20).

This module is EMG-only.  It follows the field conventions of the tactile
complete-sequence protocol (``z_notes/实验文档/01_研究方案与任务输入.md``
section 2.3 and ``tactile_sequence_specs.py``) while defining EMG-specific
schema identifiers, task card and instance registration rules.  No tactile
module is modified.
"""
from __future__ import annotations

import hashlib
import json
import os

DATASET = "EMGMovePortAction"
BASE_DATASET = "MovePortEMG"
TASK_ID = "tauch_cali.har.moveport.emg_posture4.full_sequence"
TASK_VERSION = "emg_full_sequence_har.v1"
PROTOCOL_VERSION = "complete_sequence_input.v1"
TASK_CARD_SCHEMA = "emg_full_sequence_task_card/v1"
INSTANCE_MANIFEST_SCHEMA = "emg_sequence_instance_manifest/v1"
REGISTRATION_SCHEMA = "emg_sequence_registration/v1"
SPLIT_SCHEMA = "emg_full_sequence_instance_split/v1"
SPLIT_VERSION = 1
CACHE_SCHEMA = "emg_full_sequence_component_cache/v1"
RESULT_SCHEMA = "emg_full_sequence_component_experiments/v1"
FEATURE_CACHE_SCHEMA = "emg_sequence_component_feature_cache/v1"
OPERATOR_SCHEMA = "emg_sequence_native_operator_checks/v1"
ADAPTATION_SCHEMA = "emg_sequence_adaptation_diagnostics/v1"

DEFAULT_TARGET_T = 1024
SENSITIVITY_TS = (512, 1024, 2048)
RESAMPLE_METHOD = "scipy.signal.resample(X, num=T, axis=0)"
FREEZE_DATE = "2026-12-20"

FS_HZ = 2000.0
DT_S = 1.0 / FS_HZ
ZERO_RMS_THRESHOLD = 1e-12
EPSILON_UV = 1e-6
HIGH_ABS_THRESHOLD_UV = 3200.0
ENV_WINDOW_MS = 50.0
ENV_WINDOW_SAMPLES = 100
ENV_LEFT_OFFSET = 50  # centered window [r-50, r+49]

# Fixed target frequency grid for spectral structure adaptation.  The native
# DFT is always computed on the complete native 2000 Hz trial; this grid is
# only used to place the native spectral objects on a common model input axis.
SPECTRAL_FIXED_GRID_NAME = "emg_fixed_frequency_grid_v1"
SPECTRAL_GRID_POINTS = DEFAULT_TARGET_T
SPECTRAL_GRID_F_MIN_HZ = 0.0
SPECTRAL_GRID_F_MAX_HZ = FS_HZ / 2.0

RAW_CHANNEL_NAMES = (
    "R_Vlat", "R_RF", "R_ST", "R_TA",
    "L_Vlat", "L_RF", "L_ST", "L_TA",
    "R_MG", "R_LG", "R_SOL", "R_IL",
    "L_MG", "L_LG", "L_SOL", "L_IL",
)
SIDE_ORDER = ("left", "right")
MUSCLE_ORDER = ("Vlat", "RF", "ST", "TA", "MG", "LG", "SOL", "IL")
LEFT_RAW_ROWS = (4, 5, 6, 7, 12, 13, 14, 15)
RIGHT_RAW_ROWS = (0, 1, 2, 3, 8, 9, 10, 11)
RAW_ROWS_TO_CANONICAL = {"left": list(LEFT_RAW_ROWS),
                         "right": list(RIGHT_RAW_ROWS)}
CANONICAL_FLAT_TO_RAW_ROW = (4, 5, 6, 7, 12, 13, 14, 15,
                              0, 1, 2, 3, 8, 9, 10, 11)
CANONICAL_FLAT_CHANNEL_ORDER = (
    "L_Vlat", "L_RF", "L_ST", "L_TA", "L_MG", "L_LG", "L_SOL", "L_IL",
    "R_Vlat", "R_RF", "R_ST", "R_TA", "R_MG", "R_LG", "R_SOL", "R_IL",
)

ACTION_CONDITIONS = ("still", "back", "forward", "halfsquat")
GAIT_CONDITIONS = ("treadmill_normal", "treadmill_leghigh",
                   "treadmill_dragging", "ground_gait")
ALL_CONDITIONS = ACTION_CONDITIONS + GAIT_CONDITIONS
LABEL_MAP = {"still": 0, "back": 1, "forward": 2, "halfsquat": 3}
LABEL_ID_TO_NAME = {0: "still", 1: "back", 2: "forward", 3: "halfsquat"}
# New tactile full-sequence cache condition order (still, forward, back,
# halfsquat).  EMG primary label_id keeps the registered EMG order above;
# cross-modal joins must use condition name, never integer label ids.
TACTILE_LABEL_ORDER = ("still", "forward", "back", "halfsquat")
TACTILE_LABEL_MAP = {"still": 0, "forward": 1, "back": 2, "halfsquat": 3}
TACTILE_LABEL_ID_BY_EMG_NAME = {
    "still": 0, "back": 2, "forward": 1, "halfsquat": 3,
}

HEALTHY_MAIN_SUBJECTS = tuple(range(1, 25))
PATHOLOGIC_SUBJECTS = (25,)
COMPLETE_FOUR_CLASS_SUBJECTS = tuple(range(1, 18))
MISSING_POSTURES_BY_SUBJECT = {
    "18": ["forward"], "19": ["forward"], "20": ["forward"],
    "21": ["forward"], "22": ["back"], "23": ["forward", "halfsquat"],
    "24": ["halfsquat"],
}

REQUIRED_INSTANCE_REGISTRATION_FIELDS = (
    "recording_id", "wear_condition", "session", "trial", "split_group",
)

REQUIRED_TASK_CARD_FIELDS = (
    "task_id", "task_version", "dataset", "task_card_schema", "status",
    "target_semantics", "target_source", "label_mapping",
    "included_classes", "unit_of_observation", "instance_boundary_source",
    "allowed_context", "causal", "exclusion_rules", "source_rate",
    "sequence_adapter", "evaluation_unit", "split_group", "pending_items",
    "source_root", "registration_schema", "instance_registration",
    "model_visible_duration", "model_visible_time_coords",
)

MUSCLE_GROUP_MASKS_FLAT16 = {
    "all_channels": [1] * 16,
    "left_leg": [1] * 8 + [0] * 8,
    "right_leg": [0] * 8 + [1] * 8,
}


def model_visible_information_block():
    return {
        "model_visible_duration": {
            "visible": True,
            "type": "boolean_with_description_and_source",
            "field": "duration_support_sec",
            "description": (
                "True native complete-trial duration D_n = N_native * dt_n "
                "(seconds) is preserved per instance and supplied as a scalar "
                "input to a complete-field baseline through log1p(D_n) "
                "embedding when such a baseline is run.  Structure-matched "
                "component encoders consume only the fixed-T / fixed-grid "
                "adapted object mathbf{A}_k(X_k); duration is recorded in "
                "result metadata and is not silently injected into component "
                "encoders."),
            "source": (
                "DomainBed/domainbed/emg_sequence_data.py:build_instance_"
                "metadata; DomainBed/domainbed/emg_sequence_specs.py:"
                "time_mapping_block"),
        },
        "model_visible_time_coords": {
            "visible": False,
            "type": "boolean_with_description_and_source",
            "raw_time_coordinates_input": False,
            "relative_time_coordinates_input": False,
            "absolute_timestamps_input": False,
            "description": (
                "Raw/normalized sample time coordinates, relative time "
                "indices and wall-clock timestamps are not passed as model "
                "inputs.  Models receive the fixed-T adapted continuous "
                "object (or fixed-frequency-grid spectral object / unchanged "
                "static low-dimensional object) and, for a complete-field "
                "baseline only, the scalar duration D_n."),
            "source": (
                "DomainBed/domainbed/emg_sequence_components.py:adapt_"
                "component_result; DomainBed/domainbed/emg_sequence_data.py:"
                "time_mapping_block"),
        },
    }


def instance_registration_block(dataset: str = DATASET) -> dict:
    return {
        "schema": REGISTRATION_SCHEMA,
        "dataset": dataset,
        "required_fields": list(REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        "field_conventions": {
            "recording_id": (
                "relative path under data/moveport/extracted "
                "(<subject>/<condition>/emg_<suffix>.csv); original file "
                "name retained; source_path retained"),
            "wear_condition": (
                "not_recorded (MovePort file/metadata naming contains no "
                "wear-condition field; subject-level analysis only; no wear "
                "identifier fabricated)"),
            "wear_condition_separately_recorded": False,
            "wear_condition_convention": "not_recorded_subject_level_only",
            "session": (
                "subject:condition record identifier (directory-derived, "
                "e.g. S1:still)"),
            "trial": (
                "emg_<suffix>.csv filename suffix preserved verbatim (e.g. "
                "1/2); explicit not_recorded if absent"),
            "split_group": "instance_id (one complete emg_*.csv trial file)",
            "missing_value_policy": (
                "unknown/missing values are recorded as explicit "
                "not_recorded markers and never fabricated"),
        },
        "note": (
            "registration fields follow z_notes/实验文档/01_研究方案与任务输入."
            "md section 2.3; values are grounded in the audited MovePort "
            "directory/file metadata; missing/unknown values are explicit "
            "markers"),
    }


def sequence_adapter_block(target_T: int = DEFAULT_TARGET_T) -> dict:
    return {
        "first_version_method": RESAMPLE_METHOD,
        "resample_library": "scipy.signal.resample",
        "resample_function": (
            "resample(X, num=T, axis=0, window=None, domain='time')"),
        "target_T_default": int(DEFAULT_TARGET_T),
        "sensitivity_T": list(SENSITIVITY_TS),
        "parameterizable_T": True,
        "order": (
            "complete native 2000 Hz trial -> physical operators on the true "
            "native time axis -> optional treatment on the native object -> "
            "structure-matched length/axis adaptation"),
        "applies_to": (
            "continuous real-valued complete native time curves/fields "
            "[N, ...]: FFT resample along the shared complete time axis to "
            "fixed T; all 16 channels share the same time mapping"),
        "not_applied_to": {
            "static_fields_and_low_dim_quantities": (
                "trial-level means, RMS, MAV, peak, channel shares and "
                "left/right sum/difference/asymmetry are kept on their "
                "native definition without expansion to T synthetic points"),
            "spectral_objects": (
                "native DFT/D/p/S/q/phase are computed on the complete "
                "native 2000 Hz trial FIRST; the fixed-frequency-grid input "
                "adaptation is a separate frequency-axis interpolation in "
                "the frequency domain, never an FFT of a time-compressed "
                "1024-point waveform"),
            "events_and_event_times": (
                "not enabled in EMG v1; if added later they remain on the "
                "native time axis in seconds"),
        },
        "spectral_adaptation": spectral_adaptation_block(target_T),
        "support_convention": (
            "half-open sample support [a_n, a_n + D_n), "
            "D_n = N_n * delta_t_n, delta_t_n = 1/2000 s; endpoint difference "
            "(N_native - 1) * delta_t_n stored separately"),
        "time_mapping": time_mapping_block(1024, FS_HZ, 0.0, target_T),
        "invariants": {
            "no_spatial_interpolation": True,
            "no_amplitude_or_unit_rescale": True,
            "no_auto_zscore_or_normalization": True,
            "no_automatic_negative_clipping": True,
            "no_automatic_padding_or_0.5s_window_fallback": True,
            "invalid_or_missing_not_zero_filled_for_fft": True,
            "native_spectrum_computed_on_full_2000hz_sequence": True,
            "spectral_objects_not_computed_from_1024_point_time_compression":
                True,
            "static_lowdim_not_expanded_to_T": True,
        },
        "output_dtype": (
            "float32 cached adapted objects; float64 native operator "
            "computation and identity verification"),
    }


def spectral_adaptation_block(target_T: int = DEFAULT_TARGET_T) -> dict:
    n_pts = int(target_T)
    h = (SPECTRAL_GRID_F_MAX_HZ - SPECTRAL_GRID_F_MIN_HZ) / float(n_pts - 1)
    return {
        "grid_name": SPECTRAL_FIXED_GRID_NAME,
        "native_spectrum_domain": (
            "one-sided DFT of complete centered native waveform x_c[n], "
            "n=0..N_native-1, computed at native fs=2000 Hz with rectangular "
            "window, no zero-padding, freq_k = k*fs/N_native, "
            "delta_f_native = fs/N_native, kappa_k = 1 at DC and Nyquist "
            "(even N) and 2 elsewhere"),
        "native_identities": (
            "verified in float64 on the complete native grid: "
            "sum_k p_c[k] = A_c = sum_k S_c[k]*delta_f_native; p=A*q; "
            "(p,phase)->D->x inverse DFT; phase undefined iff |D|=0"),
        "target_grid": {
            "n_points": n_pts,
            "f_min_hz": SPECTRAL_GRID_F_MIN_HZ,
            "f_max_hz": SPECTRAL_GRID_F_MAX_HZ,
            "spacing_hz": h,
            "coordinate_formula": (
                "f_j = j * (fs/2) / (T - 1), j = 0..T-1; endpoints 0 and "
                "fs/2 inclusive"),
            "inclusive_endpoints": True,
            "is_dft_bin_grid_of_adapted_time_waveform": False,
            "integration_weights": (
                "trapezoidal weights w_0=w_{T-1}=h/2, w_j=h otherwise; "
                "sum_j w_j = fs/2 = 1000 Hz"),
        },
        "policies": {
            "spec.D": (
                "interpolate real and imaginary parts of native complex "
                "Fourier coefficient D_c[k]/N_native linearly in frequency "
                "onto the fixed grid; stored as [T,2(re,im),2,8]; this is a "
                "frequency-grid adapted complex spectral coefficient "
                "density, not the DFT of a resampled time waveform"),
            "spec.p, spec.S, spec.q": (
                "interpolate native PSD shape density S_c/A_c linearly in "
                "frequency onto target grid, apply trapezoidal cell weights "
                "w_j, normalize target shape to sum 1 -> q_adapt; anchor "
                "mass p_adapt = A_c_native * q_adapt and S_adapt = "
                "p_adapt / w_j.  This preserves sum_j p_adapt = A_c_native "
                "and p_adapt=A_c_native*q_adapt on the adapted grid while "
                "recording the native-vs-adapted interpolation error; "
                "degenerate A_c=0 channels have q undefined (V=False), "
                "never filled as a real distribution"),
            "spec.phase": (
                "phase of the interpolated adapted complex density D_adapt; "
                "defined only where |D_adapt|>0, undefined bins flagged and "
                "stored 0 with V=False, never treated as observed 0"),
        },
        "diagnostics_recorded_separately_from_native_identities": [
            "native_n_freq", "native_delta_f_hz", "target_n_freq",
            "target_spacing_hz", "interpolation_method",
            "spectral_shape_l1_change_native_to_target",
            "spectral_target_mass_ratio_sum_p_over_A_native",
            "q_adapt_sum_max_abs_error_active",
            "native_vs_adapt_then_time_spectrum_noncommutation_note",
        ],
        "prohibited": (
            "computing a 'native' spectrum from the 1024-point time-adapted "
            "waveform or zero-filling degenerate channels as spectral truth"),
    }


def time_mapping_block(N_native: int, native_hz: float, native_start: float,
                       target_T: int | None = None) -> dict:
    N_native = int(N_native)
    dt_n = 1.0 / float(native_hz)
    D = N_native * dt_n
    out = {
        "support_convention": "half-open [a_n, a_n + D_n), "
                              "D_n = N_n * delta_t_n",
        "native_dt_sec": dt_n,
        "native_sample_times": "t_i = native_start + i * native_dt_sec, "
                               "i = 0..N_native-1",
        "native_first_timestamp": float(native_start),
        "native_last_timestamp": float(native_start + (N_native - 1) * dt_n),
        "duration_support_sec": float(D),
        "endpoint_difference_sec": float((N_native - 1) * dt_n),
        "shared_time_mapping_all_channels": True,
    }
    if target_T is not None:
        T = int(target_T)
        out.update({
            "target_T": T,
            "target_dt_sec": float(D / T),
            "effective_hz": float(T / D),
            "target_sample_times": "t_bar_j = native_start + j * D_n / T, "
                                   "j = 0..T-1",
            "target_first_timestamp": float(native_start),
            "target_last_timestamp": float(native_start + (T - 1) * D / T),
            "resample_method": RESAMPLE_METHOD,
            "resample_axis": 0,
            "fft_periodic_extension_assumed": True,
        })
    else:
        out.update({"target_T": None, "target_dt_sec": None,
                    "effective_hz": None, "resample_method": None})
    return out


def registration_fields_from_record(record: dict) -> dict:
    inst = str(record["instance_id"])
    return {
        "registration_schema": REGISTRATION_SCHEMA,
        "recording_id": record.get("recording_id", "not_recorded"),
        "wear_condition": record.get("wear_condition", "not_recorded"),
        "wear_condition_separately_recorded": False,
        "wear_condition_convention": "not_recorded_subject_level_only",
        "wear_condition_basis": (
            "MovePort file/metadata naming contains no wear-condition field; "
            "subject-level analysis only; no wear identifier fabricated"),
        "session": record.get("session", "not_recorded"),
        "trial": record.get("trial", "not_recorded"),
        "split_group": record.get("split_group", inst),
        "recording_id_basis": (
            "relative path under data/moveport/extracted "
            "(<subject>/<condition>/emg_<suffix>.csv); source_path retained"),
        "session_basis": "subject:condition directory-derived record identifier",
        "trial_basis": (
            "emg_<suffix>.csv filename suffix preserved verbatim; explicit "
            "not_recorded if absent"),
    }


def compute_json_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=_json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def task_card_hash_of(card: dict) -> str:
    if card.get("task_card_hash"):
        return str(card["task_card_hash"])
    return compute_json_hash(
        {k: v for k, v in card.items() if k != "task_card_hash"})


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def build_task_card(project_root: str, audit_summary: dict,
                    target_T: int = DEFAULT_TARGET_T) -> dict:
    """Build the frozen EMG complete-trial task card."""
    card = {
        "task_id": TASK_ID,
        "task_version": TASK_VERSION,
        "dataset": DATASET,
        "base_dataset": BASE_DATASET,
        "task_card_schema": TASK_CARD_SCHEMA,
        "status": "frozen_complete_trial_protocol",
        "target_semantics": {
            "summary": (
                "offline sequence-level 4-class posture-condition "
                "classification of complete MovePort emg_*.csv trial files "
                "from directories still/back/forward/halfsquat; healthy "
                "subjects S1-S24 primary, S25 patient excluded; one trial = "
                "one HAR supervision instance, never 0.5 s windows"),
            "target_kind": "sequence_level_multiclass_label",
            "label_source": (
                "data/moveport/extracted/<subject>/<condition>/emg_<suffix>."
                "csv condition directory name"),
            "not_window_level_annotation": True,
            "single_label_per_complete_trial": True,
        },
        "target_source": {
            "primary": (
                "data/moveport/extracted/<subject>/<condition>/emg_<suffix>."
                "csv"),
            "directory_set": list(ACTION_CONDITIONS),
            "subject_range": (
                "S1-S24 healthy only; S25 is the patient subject and is "
                "excluded/recorded separately"),
            "status": (
                "audited local directory structure; 392 total emg_*.csv, 92 "
                "healthy main action trials, 71 S1-S17 trials"),
        },
        "label_mapping": {
            "directory_to_class": {
                c: {"label_id": int(LABEL_MAP[c]),
                    "tactile_label_id": int(TACTILE_LABEL_ID_BY_EMG_NAME[c]),
                    "source_directory":
                        f"data/moveport/extracted/<subject>/{c}/emg_<suffix>.csv"}
                for c in ACTION_CONDITIONS
            },
            "class_names": list(ACTION_CONDITIONS),
            "emg_label_id_to_name": LABEL_ID_TO_NAME,
            "tactile_full_sequence_label_order": list(TACTILE_LABEL_ORDER),
            "tactile_label_id_map": {
                c: {"emg_label_id": int(LABEL_MAP[c]),
                    "tactile_label_id":
                        int(TACTILE_LABEL_ID_BY_EMG_NAME[c]),
                    "condition": c}
                for c in ACTION_CONDITIONS
            },
            "cross_modal_join_rule": (
                "Cross-modal joins use condition name plus an explicit "
                "time/sample mapping; never join by integer label id or "
                "window/row index."),
            "excluded_directories": list(GAIT_CONDITIONS),
        },
        "included_classes": list(ACTION_CONDITIONS),
        "unit_of_observation": (
            "complete emg_*.csv trial file (all native samples at 2000 Hz, "
            "16 channels mapped to canonical [N,2,8] left/right x 8 muscles; "
            "all samples retained, no 0.5 s windowing)"),
        "instance_boundary_source": {
            "rule": (
                "one emg_<suffix>.csv file in one of the four condition "
                "directories = one complete trial instance; full native file "
                "interval [0, N_native/2000) seconds retained without "
                "cropping, windowing or padding"),
            "status": "frozen_complete_file_boundary",
            "verified": True,
            "verification_source": (
                "audit of all 392 files in MovePort_EMG_数据审计.md and "
                "MovePort_EMG_逐文件审计.csv; no time column, regular 2000 "
                "Hz sample grid, no NaN/Inf"),
            "no_automatic_0.5s_window_cut": True,
            "frozen_boundary_source_type": "complete_trial_file",
            "trial_naming": (
                "emg_<suffix>.csv; suffix preserved verbatim (e.g. 1/2)"),
        },
        "allowed_context": (
            "complete trial interval I_n on the 2000 Hz native time axis "
            "[0, N_native/2000) support; offline whole-trial classification"),
        "causal": False,
        "exclusion_rules": [
            "exclude subject S25 (patient) from healthy S1-S24 main task; "
            "record separately",
            "exclude non-task gait condition directories treadmill_normal, "
            "treadmill_leghigh, treadmill_dragging, ground_gait",
            "do not fabricate or zero-fill missing subject x posture files; "
            "record actual missing cells (S18/19/20/21/23 missing forward; "
            "S22 missing back; S23/S24 missing halfsquat)",
            "keep multiple trial files of the same subject x posture "
            "(S3 still x2, S8 forward x2, S15 back x2, S20 still x2) as "
            "separate instances; do not split one trial into 0.5 s windows",
            "constant channels (exact raw max==min, e.g. S3 L_IL, S20 R_LG) "
            "are flagged constant_zero_variance and not imputed; keep raw "
            "values and fixed offset, separate from zero_activation",
        ],
        "inclusion_rules": [
            "include all emg_*.csv files under S1-S24 for condition in "
            "{still, back, forward, halfsquat} that pass format/validity "
            "audit (16 channel rows, expected row names, finite float64 "
            "values, N>=1)",
            "one complete trial file = one instance; multiple trials remain "
            "separate split groups",
            "S1-S17 complete-four-class subset is a sensitivity/balance "
            "subset of the same 92 instances (71 trials)",
        ],
        "source_rate": {
            "native": (
                "2000 Hz uniform sample grid; CSV has no time column (columns "
                "are sample indices 0..N-1); sequence-local time axis"),
            "fs_hz": FS_HZ,
            "dt_sec": DT_S,
            "time_clock": "sequence-local sample-index time; native_start=0.0",
            "duration_definition": (
                "D_n = N_native / 2000 Hz support; endpoint difference "
                "(N_native-1)/2000 stored separately"),
            "unit": (
                "source µV per README ('Microvolts'); raw values used "
                "unchanged; µV^2 for mean-square; µV^2/Hz for PSD; no force "
                "calibration"),
            "n_channels_raw": 16,
            "canonical_view_shape": ["N", 2, 8],
            "side_order": list(SIDE_ORDER),
            "muscle_order": list(MUSCLE_ORDER),
            "raw_rows_to_canonical": RAW_ROWS_TO_CANONICAL,
            "raw_channel_names_row_order": list(RAW_CHANNEL_NAMES),
            "canonical_flat_channel_order":
                list(CANONICAL_FLAT_CHANNEL_ORDER),
        },
        "sequence_adapter": sequence_adapter_block(target_T),
        "evaluation_unit": {
            "unit": "complete trial instance",
            "sequence_level_single_prediction_per_instance": True,
            "not_multi_instance_overlap_windows": True,
            "subject_reporting": (
                "24-fold outer leave-one-subject-out (S1-S24) primary; "
                "17-fold S1-S17 complete-four-class sensitivity; per-fold "
                "macro mean/std across subjects; record class coverage"),
            "metrics": [
                "accuracy", "balanced_accuracy", "macro_f1",
                "cross_entropy", "chance_and_source_train_prior_baselines",
            ],
        },
        "split_group": {
            "unit": "instance_id (one complete emg_*.csv trial file)",
            "outer_protocol": "leave_one_subject_out",
            "outer_identity": (
                "subject (S1-S24 healthy primary; S1-S17 sensitivity; S25 "
                "excluded)"),
            "source_train_val_group": (
                "instance_id / complete trial file: all physical operators, "
                "treatments, encoders, probes, PCA, clustering and binning "
                "inherit the same outer split; no derived object or "
                "treatment crosses sides"),
            "validation_subject_absent_from_test": True,
            "identity_readout_scope": "source_val",
            "source_val_definition": (
                "deterministic class-stratified grouped split (val_fraction "
                "0.2) of source-domain complete trials; used for encoder "
                "reconstruction checkpoint selection and readout/identity "
                "analysis; outer test subject never in source train/val"),
            "old_window_split_compatible": False,
            "old_window_mapping_compatible": False,
            "note": (
                "EMG trials are complete-instance units; legacy 0.5 s window "
                "indices, hashes and row mappings are incompatible"),
        },
        "source_root": "data/moveport/extracted",
        "audit_summary": audit_summary,
        "pending_items": [
            "EMG waveform has no manual/video-verified per-frame action "
            "onset/offset annotation; complete trial directory condition "
            "label is the registered supervision unit (same boundary status "
            "as complete-file protocol)",
            "external rest/MVC/steady-activation static references are not "
            "available; reference-dependent treatments stay "
            "missing_reference and no zero/other-subject reference is "
            "fabricated",
            "STFT/short-time spectra, Welch/smoothed spectra, local ARV "
            "envelope, rectified low-pass envelope, activation masks/event "
            "durations, envelope cross-correlation lags and IMU fusion are "
            "not enabled in this v1 full-sequence run",
        ],
        "known_limitations": [
            "no independent static reference (rest/MVC/fixed amplitude/"
            "spectrum/envelope); still is a posture condition, not rest "
            "noise",
            "constant channels in 9 healthy main trials (S3 L_IL x5 trials, "
            "S20 R_LG x4 trials) carry fixed offset and zero centered "
            "variance; raw/mean identity readout sensitivity must report "
            "affected trials",
            "some subjects miss one posture (not fabricated); per-fold test "
            "class coverage is recorded",
        ],
        "freeze_version": "emg_full_sequence_har.v1",
        "freeze_date": FREEZE_DATE,
        "frozen": True,
        "labels_and_inclusion_frozen": True,
        "registration_schema": REGISTRATION_SCHEMA,
        "instance_registration": instance_registration_block(DATASET),
    }
    card.update(model_visible_information_block())
    card["task_card_hash"] = compute_json_hash(card)
    card["task_card_validation"] = validate_task_card(card)
    return card


def validate_task_card(card: dict) -> dict:
    errors = []
    for k in REQUIRED_TASK_CARD_FIELDS:
        if k not in card:
            errors.append(f"missing required field: {k}")
        elif card[k] is None:
            errors.append(f"required field is None: {k}")
    if card.get("task_version") != TASK_VERSION:
        errors.append(f"task_version mismatch: {card.get('task_version')}")
    if not isinstance(card.get("causal"), bool):
        errors.append("causal must be boolean")
    ia = card.get("sequence_adapter")
    if isinstance(ia, dict):
        if ia.get("resample_library") != "scipy.signal.resample":
            errors.append("sequence_adapter must specify scipy.signal.resample")
        if int(ia.get("target_T_default", -1)) != DEFAULT_TARGET_T:
            errors.append("default target_T must be 1024")
        if "axis=0" not in str(ia.get("first_version_method", "")):
            errors.append("sequence_adapter method must resample axis=0")
    ir = card.get("instance_registration")
    if not isinstance(ir, dict):
        errors.append("instance_registration must be a dict")
    else:
        if ir.get("schema") != REGISTRATION_SCHEMA:
            errors.append("instance_registration schema mismatch")
        conv = ir.get("field_conventions")
        if not isinstance(conv, dict):
            errors.append("instance_registration missing field_conventions")
        else:
            for f in REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                if f not in conv or not conv.get(f):
                    errors.append(
                        f"instance_registration missing convention for {f}")
    for mv in ("model_visible_duration", "model_visible_time_coords"):
        b = card.get(mv)
        if not isinstance(b, dict) or not isinstance(b.get("visible"), bool) \
                or not str(b.get("description", "")).strip() \
                or not str(b.get("source", "")).strip():
            errors.append(f"{mv} must include boolean visible, description, "
                          f"source")
    return {"valid": len(errors) == 0, "errors": errors,
            "required_fields": list(REQUIRED_TASK_CARD_FIELDS)}


def save_task_card(path: str, card: dict) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = dict(card)
    out["task_card_hash"] = compute_json_hash(
        {k: v for k, v in card.items() if k != "task_card_hash"})
    out["task_card_validation"] = validate_task_card(out)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=_json_default)
    return out
