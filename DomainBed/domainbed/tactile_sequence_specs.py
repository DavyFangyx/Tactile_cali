"""Task-card specifications for the complete-sequence HAR protocol.

The definitions here follow
``z_notes/实验文档/01_研究方案与任务输入.md`` (full labelled
trial / action-instance input, first-version length adapter
``scipy.signal.resample`` with default ``T*=1024``).

Everything that has not been verified against videos or an official
instance-boundary annotation is explicitly marked ``pending_audit`` /
``unverified`` in the task cards.  No boundary is inferred from pressure
stability and no 0.5 s window cutting is reintroduced.
"""
from __future__ import annotations

import hashlib
import json
import os

TASK_CARD_SCHEMA = "tactile_full_sequence_task_card/v1"
TASK_VERSION = "full_sequence_har.v2"
PROTOCOL_VERSION = "complete_sequence_input.v1"
DEFAULT_TARGET_T = 1024
SENSITIVITY_TS = (512, 1024, 2048)
RESAMPLE_METHOD = "scipy.signal.resample(X, num=T, axis=0)"
FROZEN_TASK_CARD_STATUS = "frozen_with_known_boundary_limitation"
FREEZE_DATE = "2026-12-20"

DATASET_NAMES = (
    "TactileSelfAction",
    "TactileUnderPressureAction",
    "TactileMovePortAction",
)

REQUIRED_TASK_CARD_FIELDS = (
    "task_id",
    "task_version",
    "target_semantics",
    "target_source",
    "label_mapping",
    "unit_of_observation",
    "instance_boundary_source",
    "allowed_context",
    "causal",
    "included_classes",
    "exclusion_rules",
    "source_rate",
    "sequence_adapter",
    "evaluation_unit",
    "split_group",
)

# ---------------------------------------------------------------------------
# Self-collected labels (user-confirmed 2026-12-07)
# ---------------------------------------------------------------------------
SELF_ACTIONS = {
    "01": "站立-重心左右移动",
    "02": "单脚站立-落地",
    "03": "折返走路（慢）",
    "04": "折返走路（快）",
    "05": "绕圈跑",
    "06": "深蹲",
    "07": "开合跳",
    "08": "折返跑",
    "09": "横移",
    "10": "坐下-站起",
    "11": "上楼梯",
}
SELF_ACTION_INDICES = {k: i for i, k in enumerate(sorted(SELF_ACTIONS))}
SELF_CLASSES = [SELF_ACTIONS[k] for k in sorted(SELF_ACTIONS)]

# ---------------------------------------------------------------------------
# UnderPressure project-derived 4-class mapping
# ---------------------------------------------------------------------------
UP_CLASSES = ["Walk", "Jog", "Stairs", "Jump"]
UP_CLASS_INDICES = {c: i for i, c in enumerate(UP_CLASSES)}
UP_PREFIX_RULES = [
    ("Walk", "Walk", "prefix Walk*"),
    ("Jog", "Jog", "prefix Jog*"),
    ("Stairs", "Stairs", "prefix Stairs*"),
    ("Jump", "Jump", "prefix Jump*"),
    ("Hop", "Jump", "prefix Hop* merged into Jump per protocol"),
]
UP_EXCLUDED_SEQUENCE_PREFIXES = {
    "IdleCrouchingSittingKneeing":
        "sequence is not in the project-derived 4-class mapping (mixed "
        "idle/crouch/sit/knee activity); excluded rather than forced into a "
        "class",
}


def up_class_for_sequence(seq: str):
    """Return (class_name, class_index) for a project-derived 4-class name."""
    seq = str(seq)
    for prefix, cls, _ in UP_PREFIX_RULES:
        if seq.startswith(prefix):
            return cls, UP_CLASS_INDICES[cls]
    return None


# ---------------------------------------------------------------------------
# MovePort task conditions
# ---------------------------------------------------------------------------
MOVEPORT_CLASSES = ["still", "forward", "back", "halfsquat"]
MOVEPORT_CLASS_INDICES = {c: i for i, c in enumerate(MOVEPORT_CLASSES)}
MOVEPORT_NON_TASK_CONDITIONS = (
    "treadmill_normal", "treadmill_dragging", "treadmill_leghigh",
    "ground_gait",
)
MOVEPORT_PATIENT_SUBJECT = 25


def moveport_subject_valid(subject) -> bool:
    try:
        s = int(subject)
    except (TypeError, ValueError):
        return False
    return 1 <= s <= 24


# ---------------------------------------------------------------------------
# Shared sequence adapter block
# ---------------------------------------------------------------------------
def sequence_adapter_block():
    return {
        "first_version_method": RESAMPLE_METHOD,
        "resample_library": "scipy.signal.resample",
        "resample_function": "resample(X, num=T, axis=0, window=None, "
                             "domain='time')",
        "target_T_default": int(DEFAULT_TARGET_T),
        "sensitivity_T": list(SENSITIVITY_TS),
        "parameterizable_T": True,
        "applies_to": "continuous real-valued complete native sequence fields "
                      "and curves (same shared time mapping for both feet "
                      "and all spatial cells)",
        "not_applied_to": {
            "binary_contact_or_validity_mask": "nearest native sample via "
                                               "common support time mapping; "
                                               "bool semantics preserved; no "
                                               "FFT",
            "static_fields_and_low_dim_quantities": "no temporal expansion; "
                                                    "no 1024 synthetic time "
                                                    "points",
            "events_and_event_times": "remain on the native time axis in "
                                      "seconds; native contact duration "
                                      "computed with native dt",
        },
        "support_convention": "half-open sample support [a_n, a_n + D_n), "
                              "D_n = N_n * delta_t_n; target times "
                              "t_bar_j = a_n + j*D_n/T*; endpoint-difference "
                              "(N_n-1)*delta_t_n stored separately",
        "time_mapping": {
            "native_times": "t_i = a_n + i * delta_t_n, i=0..N_n-1",
            "target_times": "t_bar_j = a_n + j * D_n / T*, j=0..T*-1",
            "target_dt_sec": "D_n / T*",
            "effective_hz": "T* / D_n (support convention, not (T*-1)/D_n)",
            "nearest_binary_indices": "round(j * N_n / T*) clipped to "
                                      "[0, N_n-1]",
        },
        "invariants": {
            "no_spatial_interpolation": True,
            "no_amplitude_or_unit_rescale": True,
            "no_auto_zscore_or_normalization": True,
            "no_automatic_negative_clipping": True,
            "no_automatic_padding_or_0.5s_window_fallback": True,
            "invalid_or_missing_not_zero_filled_for_fft": True,
        },
        "adaptation_error": {
            "fft_periodic_extension_assumed": True,
            "boundary_ringing_recorded": True,
            "diagnostics": [
                "identity_T_eq_N",
                "dc_max_abs_error / dc_max_rel_error",
                "l2_rel_change",
                "fft_vs_linear_ref_rel_rmse",
                "edge_fft_vs_linear_ref_rel_rmse (boundary/ringing proxy)",
                "periodic_edge_jump_native / periodic_edge_jump_adapted",
                "roundtrip_rmse_rel (optional)",
            ],
            "not_lossless_original_field": True,
        },
        "output_dtype": "float32 (real continuous fields; native float64 "
                        "intermediate during scipy resample)",
    }


def _boundary_block(rule: str, pending: list, extra=None):
    out = {
        "rule": rule,
        "status": "pending_audit",
        "verified": False,
        "pending_audit": list(pending),
        "no_automatic_0.5s_window_cut": True,
        "no_boundary_from_pressure_stability": True,
        "requires_manual_or_video_or_official_annotation_verification": True,
    }
    if extra:
        out.update(extra)
    return out


def _split_group_block(dataset: str):
    if dataset == "TactileSelfAction":
        return {
            "unit": "instance_id (one complete aligned dual-foot session)",
            "outer_protocol": "leave_one_subject_out",
            "outer_identity": "subject (S5-S8, S10-S14; S9 excluded: no "
                              "dual-foot session)",
            "source_train_val_group": "instance_id / session code; no "
                                      "derived component, treatment or "
                                      "sub-block may cross sides",
            "additional_protocol": "leave-one-session-out grouped CV "
                                   "(optional extra split for selfcollected)",
            "old_window_split_compatible": False,
            "old_window_mapping_compatible": False,
            "note": "subject and date(wear condition) are confounded in the "
                    "available selfcollected data (one date per subject); "
                    "cross-wear generalization is not established",
        }
    if dataset == "TactileUnderPressureAction":
        return {
            "unit": "instance_id (subject:sequence complete aligned sequence)",
            "outer_protocol": "leave_one_subject_out",
            "outer_identity": "subject (S1-S10)",
            "source_train_val_group": "instance_id / sequence recording; no "
                                      "derived component, treatment or "
                                      "sub-block may cross sides",
            "old_window_split_compatible": False,
            "old_window_mapping_compatible": False,
            "note": "sequence names with -1/-2 suffix are distinct recorded "
                    "sequence files and remain separate instances; their "
                    "official semantics require confirmation",
        }
    return {
        "unit": "instance_id (subject:condition:ips_suffix complete trial)",
        "outer_protocol": "leave_one_subject_out",
        "outer_identity": "subject (S1-S24 healthy; S25 patient excluded)",
        "source_train_val_group": "instance_id / trial file; no derived "
                                  "component, treatment or sub-block may "
                                  "cross sides",
        "old_window_split_compatible": False,
        "old_window_mapping_compatible": False,
        "note": "84 of 88 observed subject x class combinations have only "
                "1 independent trial (4 have 2 trials: S3 still, S8 forward, "
                "S15 back, S20 still); 7 subjects miss one of the 4 "
                "conditions and 8 subject x class combinations are absent; "
                "class coverage of per-subject validation is limited and "
                "must be reported rather than filled",
    }


DATASET_FREEZE_SPECS = {
    "TactileSelfAction": {
        "inclusion_rules": [
            "include every session_manifest.csv row whose left and right npz "
            "each have >50 valid rows (isfinite wall_time_day_s and "
            "row_quality_flags==0) and a non-empty common time overlap",
            "one included manifest row = one complete aligned dual-foot "
            "session instance over the whole left/right common valid overlap; "
            "no 0.5 s windowing and no cropping based on pressure stability",
            "label each session by its user-confirmed action code (01-11) "
            "from the frozen label mapping",
            "report missing subject x class combinations and single-trial "
            "combinations explicitly; never fabricate, duplicate or "
            "zero-fill instances or a missing foot",
        ],
        "known_limitations": [
            "Manual/video verification of every session's action start/end, "
            "preparation/ending segments, possible multiple action phases "
            "within one session, and manifest-action-vs-observed-content "
            "correspondence has not been completed.  The frozen boundary "
            "source is the complete session file/common overlap without "
            "pressure-stability cropping; this limitation is recorded, not "
            "fabricated as verified.",
            "Subject and date (wear condition) are confounded in the "
            "available self-collected data (one date per subject); cross-wear "
            "generalization is not established.",
            "S7, S8 and S10 have missing action classes (15 absent subject x "
            "class combinations); missing combinations are reported rather "
            "than filled.",
        ],
        "frozen_dataset_scope": {
            "reference_audit_included_instances": 249,
            "reference_audit_subjects": 9,
            "included_classes": 11,
            "included_unit": "complete aligned dual-foot session from "
                            "session_manifest.csv",
            "label_mapping_frozen": "user-confirmed 11 action names "
                                    "(codes 01-11)",
            "excluded": "64 single-foot/insufficient-valid-row sessions "
                        "(including S9 with no dual-foot session); S1-S4 are "
                        "quarantined/absent from the manifest",
            "boundary_source": "one manifest row = complete aligned "
                               "dual-foot session file; common valid "
                               "wall_time_day_s overlap at 30 Hz regularized "
                               "grid; no further cropping",
            "outer_split": "leave-one-subject-out over subjects S5-S8, "
                           "S10-S14; source train/val grouped by complete "
                           "instance/session",
        },
        "boundary_source_type": "complete_session_file",
        "pending_items": [
            "Known boundary limitation: video/manual verification of action "
            "start/end, preparation/ending segments and action-content "
            "correspondence has not been completed; complete session file "
            "boundary is retained in this frozen task version.",
            "T* is fixed at 1024 for the first main version; 512/1024/2048 "
            "source-domain sensitivity is descriptive/source-domain only "
            "(never selected from outer test).",
            "Independent static-reference calibration trials and thresholds "
            "for the new complete-instance ranges are not yet frozen; "
            "sample-internal reference control is not a formal independent "
            "static reference.",
        ],
    },
    "TactileUnderPressureAction": {
        "inclusion_rules": [
            "include processed_v1 index rows with status == ok whose sequence "
            "name starts with Walk*, Jog*, Stairs*, Jump* or Hop*",
            "map sequence-name prefixes to the project-derived 4-class task "
            "{Walk, Jog, Stairs, Jump}; Hop* is merged into Jump; this is a "
            "project-derived sequence classification task, not claimed to be "
            "an official HAR label set",
            "one included sequence npz = one complete processed_v1 sequence "
            "instance over the full synchronized sequence support; no 0.5 s "
            "windowing and no per-action boundary cropping",
            "retain -1/-2 suffix sequence files as distinct recorded "
            "instances; never fabricate cell areas or zero-fill missing "
            "pressure",
        ],
        "known_limitations": [
            "Official/per-sequence action-instance boundaries and start/end/"
            "transition segments are not available/verified; the frozen "
            "boundary source is the complete processed_v1 sequence file.  "
            "This limitation is recorded, not fabricated as verified.",
            "Sequence content versus project-derived name-prefix class and "
            "the frozen Hop->Jump merge (with IdleCrouchingSittingKneeing "
            "excluded) have not been verified against video or official "
            "annotations.",
            "The official semantics of -1/-2 suffix sequence files (repeated "
            "trials vs distinct entries) are not confirmed; they are kept as "
            "separate instances.",
        ],
        "frozen_dataset_scope": {
            "reference_audit_included_instances": 208,
            "reference_audit_subjects": 10,
            "included_classes": 4,
            "included_class_names": ["Walk", "Jog", "Stairs", "Jump"],
            "included_unit": "complete processed_v1 sequence npz",
            "label_mapping_frozen": "sequence-name prefix mapping: Walk*->"
                                    "Walk, Jog*->Jog, Stairs*->Stairs, Jump*/"
                                    "Hop*->Jump (Hop->Jump merge frozen); "
                                    "IdleCrouchingSittingKneeing excluded",
            "excluded": "10 IdleCrouchingSittingKneeing sequences; any "
                        "missing/unreadable/bad-shape pressure npz; no "
                        "0.5 s cutting",
            "boundary_source": "one processed_v1 sequence npz = complete "
                               "sequence file on synchronized time axis; no "
                               "further cropping",
            "outer_split": "leave-one-subject-out over subjects S1-S10; "
                           "source train/val grouped by complete sequence "
                           "instance",
        },
        "boundary_source_type": "complete_sequence_file",
        "pending_items": [
            "Known boundary limitation: official/per-sequence action "
            "boundaries, start/end/transition segments and sequence-content-"
            "vs-prefix verification are not available; complete processed_v1 "
            "sequence file boundary is retained in this frozen task version.",
            "Hop->Jump merge and exclusion of IdleCrouchingSittingKneeing "
            "are frozen label rules for this task version; a future task "
            "version may revise them only after annotation confirmation.",
            "Suffix -1/-2 sequence files remain separate instances; their "
            "official semantics require confirmation.",
            "T* is fixed at 1024 for the first main version; 512/1024/2048 "
            "source-domain sensitivity is descriptive/source-domain only "
            "(never selected from outer test); independent static references "
            "for new complete-instance ranges remain unfrozen.",
        ],
    },
    "TactileMovePortAction": {
        "inclusion_rules": [
            "include healthy subjects S1-S24 only and trials named ips_*.csv "
            "with 682 channels inside the four condition directories "
            "still/forward/back/halfsquat",
            "one included CSV file = one complete IPS trial instance using "
            "all samples; no stable-middle cropping, no 0.5 s windowing and "
            "no spatial cell dropping",
            "label each trial by its condition directory name "
            "still/forward/back/halfsquat",
            "keep multiple trial files of the same subject x class as "
            "separate instances; report missing conditions without "
            "fabricating or zero-padding trials",
        ],
        "known_limitations": [
            "Matching video_<suffix>.avi files exist for all 92 included "
            "healthy trials, but video content, action start/end, posture "
            "transitions and whether initial/final adjustment segments "
            "belong to the trial were not manually verified.  The frozen "
            "boundary source is the complete trial CSV file; this limitation "
            "is recorded, not fabricated as verified.",
            "Condition labels come from directory names; per-frame/transition "
            "semantics are not annotated, and 84/88 observed subject x class "
            "combinations have only 1 independent trial.",
            "Toe/heel orientation of the 11x31 sensor grid is not documented; "
            "column index layout is retained as-is.",
        ],
        "frozen_dataset_scope": {
            "reference_audit_included_instances": 92,
            "reference_audit_subjects": 24,
            "included_classes": 4,
            "included_class_names": ["still", "forward", "back", "halfsquat"],
            "included_unit": "complete IPS trial CSV file",
            "label_mapping_frozen": "condition directory name -> class: "
                                    "still/forward/back/halfsquat",
            "excluded": "patient subject S25 (22 trials); non-task condition "
                        "directories treadmill_normal/treadmill_dragging/"
                        "treadmill_leghigh/ground_gait (278 trials); no "
                        "0.5 s cutting",
            "boundary_source": "one ips_<suffix>.csv file = complete IPS trial "
                               "on the 60 Hz sample-index axis; all rows "
                               "retained without further cropping",
            "outer_split": "leave-one-subject-out over healthy subjects "
                           "S1-S24; source train/val grouped by complete "
                           "trial instance",
        },
        "boundary_source_type": "complete_trial_file",
        "pending_items": [
            "Known boundary limitation: although matching videos are present "
            "for all 92 trials, manual/video verification of action "
            "start/end, posture transitions and initial/final adjustment "
            "segments has not been completed; complete trial file boundary "
            "is retained in this frozen task version.",
            "Directory-name condition semantics and keeping multiple trials "
            "per subject x class separate are frozen for this task version; "
            "missing forward/back/halfsquat conditions are reported without "
            "fabrication.",
            "Toe/heel orientation of the 11x31 sensor grid is not documented.",
            "T* is fixed at 1024 for the first main version; 512/1024/2048 "
            "source-domain sensitivity is descriptive/source-domain only "
            "(never selected from outer test); per-subject validation class "
            "coverage is limited.",
        ],
    },
}


def _attach_freeze_metadata(card: dict, dataset: str) -> dict:
    spec = DATASET_FREEZE_SPECS[dataset]
    card["status"] = FROZEN_TASK_CARD_STATUS
    card["task_card_status"] = "frozen"
    card["frozen"] = True
    card["labels_and_inclusion_frozen"] = True
    card["freeze_version"] = TASK_VERSION
    card["freeze_date"] = FREEZE_DATE
    card["boundary_verification_status"] = (
        "known_limitation_pending_manual_or_video_verification")
    card["inclusion_rules"] = list(spec["inclusion_rules"])
    card["known_limitations"] = list(spec["known_limitations"])
    card["frozen_dataset_scope"] = dict(spec["frozen_dataset_scope"])
    card["pending_items"] = list(spec["pending_items"])
    b = card.get("instance_boundary_source")
    if isinstance(b, dict):
        b["kind"] = "complete_session"
        b["frozen_boundary_source_type"] = spec["boundary_source_type"]
        b["frozen_at_complete_file_level"] = True
        b["manual_or_video_verification_completed"] = False
        b["known_limitation"] = True
        b["known_limitation_note"] = (
            "Task labels and inclusion/exclusion rules are frozen, and the "
            "boundary source is frozen at the complete session/sequence/"
            "trial file level.  Manual/video or official annotation "
            "verification of action start/end and transitions is not "
            "completed; this is recorded as a known limitation and is not "
            "marked verified.")
    return card


def build_task_card(dataset: str, project_root: str | None = None,
                    audit_summary: dict | None = None) -> dict:
    """Build the machine-readable first-version task card for a dataset."""
    if dataset not in DATASET_NAMES:
        raise ValueError(f"Unknown dataset {dataset!r}")
    project_root = os.path.abspath(project_root or ".")
    adapter = sequence_adapter_block()

    if dataset == "TactileSelfAction":
        label_mapping = {
            code: {"class_index": SELF_ACTION_INDICES[code],
                   "name": name,
                   "label_source": "user-confirmed action-name table "
                                   "(selfcollected_action_labels.md)"}
            for code, name in sorted(SELF_ACTIONS.items())
        }
        card = {
            "task_id": "tauch_cali.har.selfcollected.full_sequence",
            "task_version": TASK_VERSION,
            "dataset": dataset,
            "task_card_schema": TASK_CARD_SCHEMA,
            "status": "draft_pending_user_confirmation",
            "target_semantics": {
                "summary": "offline sequence-level action recognition: one "
                           "complete aligned dual-foot collection trial/"
                           "session -> one action category among the 11 "
                           "user-named actions",
                "target_kind": "sequence_level_multiclass_label",
                "label_source": "experiments/subject_specificity_pilot/"
                                "session_manifest.csv:action + "
                                "experiments/posture_benchmark/labels/"
                                "selfcollected_actions.json",
                "label_semantics_status": "user_confirmed_action_names; "
                                          "per-recording content and "
                                          "boundary correspondence "
                                          "pending_audit",
                "not_official_har_benchmark_label": True,
            },
            "target_source": {
                "primary": "experiments/subject_specificity_pilot/"
                           "session_manifest.csv",
                "label_table": "experiments/posture_benchmark/labels/"
                               "selfcollected_actions.json",
                "label_table_md": "docs/selfcollected_action_labels.md",
                "session_id_grammar": "S<subject><action 2 digits><rep 1 "
                                      "digit>; manifest carries date, "
                                      "subject, action, rep, code, path",
                "status": "verified_for_file_mapping; action-vs-content "
                          "pending_audit",
            },
            "label_mapping": label_mapping,
            "included_classes": sorted(SELF_ACTIONS.keys()),
            "included_class_names": {k: SELF_ACTIONS[k]
                                     for k in sorted(SELF_ACTIONS)},
            "unit_of_observation": "complete aligned dual-foot collection "
                                   "session from session_manifest.csv (one "
                                   "row = one instance); both feet valid; "
                                   "left/right common wall_time_day_s "
                                   "overlap; preserve native layout/units/"
                                   "validity",
            "instance_boundary_source": _boundary_block(
                "one manifest row = one aligned dual-foot session; common "
                "valid-row overlap in wall_time_day_s; existing 30 Hz "
                "interpolation and >50-valid-row-per-foot rule; no further "
                "cropping",
                [
                    "video/annotation verification of action start/end and "
                    "preparation/ending segments for every session",
                    "whether a session contains multiple action phases or "
                    "non-action segments",
                    "correspondence between manifest action label and "
                    "actual observed content",
                ],
                extra={
                    "source_files": "tactile_canonical_v31/<date>/<subject>/"
                                    "<code>/{left,right}.npz",
                    "valid_row_rule": "isfinite(wall_time_day_s) and "
                                      "row_quality_flags==0; required >50 "
                                      "valid rows per foot (matches existing "
                                      "regularization); cell_valid mask "
                                      "preserved",
                    "raw_sampling": "asynchronous native receive; nominal "
                                    "grid 30 Hz after interpolation; raw "
                                    "median dt ~0.031 s; original sample "
                                    "rate/duration stored per instance",
                },
            ),
            "allowed_context": "the complete instance time interval I_n "
                               "(all valid rows within the left/right "
                               "common overlap, including recorded "
                               "preparation/ending context); offline "
                               "whole-instance action label prediction",
            "causal": False,
            "exclusion_rules": [
                "exclude sessions with a single empty/invalid foot (left "
                "foot has 0 valid rows; never zero-pad the missing foot)",
                "S1-S4 are already quarantined invalid and are not present "
                "in session_manifest.csv",
                "exclude sessions with <=50 valid rows on either foot or "
                "insufficient common overlap",
                "do not exclude a recording merely because its class is "
                "missing for some subjects; report missing subject x class "
                "combinations instead",
                "do not split a session into 0.5 s windows for the main "
                "task; no boundary changes from pressure stability",
            ],
            "source_rate": {
                "native": "asynchronous raw receive; median dt ~0.031 s "
                          "(~32 Hz), p95 ~0.0485 s per earlier audit "
                          "(recomputed in this audit per instance)",
                "regularized_grid_hz": 30.0,
                "native_regularization_rule": "valid rows per foot "
                                              "(isfinite time & "
                                              "row_quality_flags==0), "
                                              "common [lo,hi] overlap, "
                                              "t_grid = arange(lo, hi+1e-9, "
                                              "1/30); linear interpolation "
                                              "per channel; cell_valid mask "
                                              "preserved via nearest source "
                                              "row",
                "time_clock": "wall_time_day_s (absolute day seconds), "
                              "native_start recorded per instance",
                "duration_definition": "D_n = N_n * delta_t_n on the 30 Hz "
                                       "grid; raw overlap duration and raw "
                                       "first/last timestamps stored "
                                       "separately",
            },
            "sequence_adapter": adapter,
            "evaluation_unit": "one complete session instance = one label; "
                               "sequence-level CE, accuracy, macro-F1 and "
                               "per-subject/per-class coverage; no window "
                               "replication",
            "split_group": _split_group_block(dataset),
            "pending_items": [
                "task card boundary/action-content correspondence requires "
                "video or manual verification",
                "freeze final task version after boundary audit",
                "T* selection for the final main table (first version uses "
                "T*=1024; source-domain sensitivity only, not outer test)",
            ],
            "source_root": "data/selfcollected/tactile_canonical_v31",
            "manifest_csv": "experiments/subject_specificity_pilot/"
                            "session_manifest.csv",
            "label_table_json": "experiments/posture_benchmark/labels/"
                                "selfcollected_actions.json",
        }
    elif dataset == "TactileUnderPressureAction":
        label_mapping = {
            "rules": [
                {"prefix": p, "class_name": c,
                 "class_index": UP_CLASS_INDICES[c], "note": note}
                for p, c, note in UP_PREFIX_RULES
            ],
            "excluded_sequences": dict(UP_EXCLUDED_SEQUENCE_PREFIXES),
            "class_names": list(UP_CLASSES),
            "note": "project-derived 4-class grouping by sequence name "
                    "prefix; not claimed to be an official HAR protocol "
                    "label set; Hop merged into Jump",
        }
        card = {
            "task_id": "tauch_cali.har.underpressure.project4class."
                       "full_sequence",
            "task_version": TASK_VERSION,
            "dataset": dataset,
            "task_card_schema": TASK_CARD_SCHEMA,
            "status": "draft_pending_user_confirmation",
            "target_semantics": {
                "summary": "offline sequence-level 4-class classification of "
                           "complete selected UnderPressure sequences using "
                           "the project-derived sequence-name-prefix mapping "
                           "Walk/Jog/Stairs/Jump (Hop merged into Jump)",
                "target_kind": "sequence_level_multiclass_label",
                "label_source": "data/underpressure/processed_v1/index.csv:"
                                "sequence name prefix mapping defined in "
                                "this task card",
                "label_semantics_status": "project_derived_pending_audit; "
                                          "not_official_har_label; Hop->Jump "
                                          "merge pending_user_confirmation",
                "not_official_har_benchmark_label": True,
            },
            "target_source": {
                "primary": "data/underpressure/processed_v1/index.csv",
                "sequence_files": "data/underpressure/processed_v1/"
                                  "<subject>/<sequence>.npz",
                "selection_column": "status == ok (218 rows all ok)",
                "row_to_class_rule": "sequence.startswith(prefix) -> class "
                                     "walk/jog/stairs/jump (Hop -> Jump)",
                "status": "file mapping verified; official instance "
                          "boundaries and per-sequence content pending_audit",
            },
            "label_mapping": label_mapping,
            "included_classes": list(UP_CLASSES),
            "unit_of_observation": "complete selected UnderPressure sequence "
                                   "file produced by processed_v1 (official "
                                   "mocap/insoles sync and resampling "
                                   "output per sequence recording); full "
                                   "16-cell pressure per foot with "
                                   "per-subject-size cell areas",
            "instance_boundary_source": _boundary_block(
                "one processed_v1 sequence npz = one instance; official "
                "processed alignment defines the sequence interval via "
                "mocap<->insole sync; no official per-action instance "
                "boundary exists in processed_v1 metadata, so the complete "
                "sequence is retained without cropping",
                [
                    "official/per-sequence action-instance boundaries and "
                    "start/end/transition segments are not available/verified",
                    "whether suffix variants (-1/-2) are repeated trials or "
                    "separate official sequence entries",
                    "sequence content vs project-derived class prefix and "
                    "Hop/Jump merge",
                ],
                extra={
                    "alignment_source": "processed_v1 built by official "
                                        "preprocess syncing rules (mocap ∩ "
                                        "insoles); sync offsets stored in "
                                        "each npz (sync_mocap, "
                                        "sync_left_insole, "
                                        "sync_right_insole)",
                    "no_official_instance_segmentation_annotation": True,
                    "raw_sampling": "uniform 100 Hz output grid "
                                    "(insole framerate snapped to 100 Hz); "
                                    "npz framerate=100.0",
                    "metadata_preserved": ["weight_kg", "insole_size",
                                           "cell_areas", "sync arrays",
                                           "raw_mocap_frames",
                                           "raw_insole_frames"],
                },
            ),
            "allowed_context": "the complete selected sequence interval I_n "
                               "on the processed_v1 synchronized time axis "
                               "[0, N_n/100 Hz) support; offline whole-"
                               "sequence classification",
            "causal": False,
            "exclusion_rules": [
                "exclude rows with status != ok (none in current 218-row "
                "index)",
                "exclude IdleCrouchingSittingKneeing sequences (10 rows): "
                "not in the project-derived 4-class mapping and mixed "
                "activity; do not force into a class",
                "exclude missing/unreadable npz files or bad pressure shape "
                "(!= [T,2,16]); never fabricate cell areas or zero-fill "
                "missing pressure as valid",
                "do not cut sequences into 0.5 s windows",
                "suffix -1/-2 sequence files are retained as separate "
                "instances (not merged); pending confirmation",
            ],
            "source_rate": {
                "native": "100 Hz uniform (processed_v1 framerate=100.0 for "
                          "all 218 sequences)",
                "dt_sec": 0.01,
                "time_clock": "sequence-local time after official sync, "
                              "native_start=0.0; sync offsets recorded in "
                              "metadata",
                "duration_definition": "D_n = N_n / 100 Hz support; npz "
                                       "duration_s stored separately "
                                       "(|duration_s - N/100| <= 0.01 s)",
                "unit": "pressure N/cm^2; field = pressure * cell_areas "
                        "(cm^2) -> N; per-subject insole_size (4/6) area "
                        "table from npz cell_areas verified against layout "
                        "arrays",
            },
            "sequence_adapter": adapter,
            "evaluation_unit": "one complete sequence instance = one label; "
                               "sequence-level CE, accuracy, macro-F1 and "
                               "per-subject/per-class coverage; no window "
                               "replication",
            "split_group": _split_group_block(dataset),
            "pending_items": [
                "official/per-instance action boundaries and label "
                "semantics require video/official annotation confirmation",
                "confirm whether Hop is merged into Jump and whether "
                "IdleCrouchingSittingKneeing remains excluded",
                "confirm treatment of -1/-2 suffix sequence files",
                "freeze final task version after boundary audit; T* "
                "sensitivity must stay source-domain only",
            ],
            "source_root": "data/underpressure/processed_v1",
            "index_csv": "data/underpressure/processed_v1/index.csv",
        }
    else:
        label_mapping = {
            "directory_to_class": {
                c: {"class_index": MOVEPORT_CLASS_INDICES[c],
                    "source_directory": f"data/moveport/extracted/<subject>/"
                                        f"{c}/ips_<suffix>.csv"}
                for c in MOVEPORT_CLASSES
            },
            "class_names": list(MOVEPORT_CLASSES),
            "excluded_directories": list(MOVEPORT_NON_TASK_CONDITIONS),
            "note": "class labels come from the four condition directory "
                    "names; not a window-level or per-frame action annotation",
        }
        card = {
            "task_id": "tauch_cali.har.moveport.posture4.full_sequence",
            "task_version": TASK_VERSION,
            "dataset": dataset,
            "task_card_schema": TASK_CARD_SCHEMA,
            "status": "draft_pending_user_confirmation",
            "target_semantics": {
                "summary": "offline sequence-level 4-class posture-condition "
                           "classification of complete IPS trial files from "
                           "the four condition directories still/forward/"
                           "back/halfsquat (subjects S1-S24 healthy; S25 "
                           "patient excluded)",
                "target_kind": "sequence_level_multiclass_label",
                "label_source": "data/moveport/extracted/<subject>/"
                                "<condition>/ips_<suffix>.csv condition "
                                "directory name",
                "label_semantics_status": "directory_condition_labels; "
                                          "per-frame/transition semantics "
                                          "and trial-to-condition "
                                          "correspondence pending_audit",
                "not_window_level_annotation": True,
            },
            "target_source": {
                "primary": "data/moveport/extracted/<subject>/<condition>/"
                           "ips_<suffix>.csv",
                "directory_set": list(MOVEPORT_CLASSES),
                "subject_range": "S1-S24 healthy only; S25 is the patient "
                                 "subject and is excluded/recorded "
                                 "separately",
                "video_files": "matching video_<suffix>.avi exists for all "
                               "92 healthy trials in the four directories; "
                               "content not manually watched in this audit",
                "status": "file/video presence verified; actual video "
                          "content and boundary verification pending_audit",
            },
            "label_mapping": label_mapping,
            "included_classes": list(MOVEPORT_CLASSES),
            "unit_of_observation": "complete IPS trial file (all CSV rows/"
                                   "samples, 682 channels = 2 feet x 11 x "
                                   "31 spatial grid, all_cells retained); "
                                   "psi values unchanged",
            "instance_boundary_source": _boundary_block(
                "one ips_<suffix>.csv file in one of the four condition "
                "directories = one complete trial instance; matching "
                "video_<suffix>.avi presence recorded; file start/end kept "
                "in full without stable-middle cropping or 0.5 s windowing",
                [
                    "video/annotation verification of action start/end, "
                    "posture transitions and whether initial/final "
                    "adjustment segments belong to the trial",
                    "whether multiple trials of the same subject x class "
                    "should remain separate instances or be combined",
                    "toe/heel orientation of the 11x31 sensor grid is not "
                    "documented; column index layout retained as-is",
                ],
                extra={
                    "trial_naming": "ips_<suffix>.csv and "
                                    "video_<suffix>.avi share suffix; "
                                    "suffix is '1' for 88 trials and '2' for "
                                    "4 healthy trials",
                    "video_presence_verified": True,
                    "video_content_manually_verified": False,
                    "raw_sampling": "uniform 60 Hz dataset convention; CSV "
                                    "has no explicit time column",
                    "metadata_preserved": ["video_path", "video_exists",
                                           "video_bytes", "condition",
                                           "file suffix", "source path "
                                           "hash"],
                },
            ),
            "allowed_context": "the complete IPS trial interval I_n on the "
                               "60 Hz time axis [0, N_n/60) support; "
                               "offline whole-trial classification",
            "causal": False,
            "exclusion_rules": [
                "exclude subject S25 (patient) from the healthy S1-S24 "
                "task; record separately",
                "exclude non-task condition directories "
                "(treadmill_normal, treadmill_dragging, treadmill_leghigh, "
                "ground_gait)",
                "exclude files not named ips_*.csv or with channel count "
                "!= 682; exclude missing subject x class directories "
                "without creating zero-padding or synthetic trials",
                "keep multiple trial files of the same subject x class as "
                "separate instance groups; do not split one trial into "
                "windows or fill missing conditions",
                "all 682 cells retained (all_cells); no cell dropping or "
                "spatial interpolation",
            ],
            "source_rate": {
                "native": "60 Hz uniform per dataset convention; CSV has no "
                          "time column (rows are sample index)",
                "dt_sec": 1.0 / 60.0,
                "time_clock": "sequence-local sample-index time; "
                              "native_start=0.0",
                "duration_definition": "D_n = N_n / 60 Hz support; "
                                       "endpoint difference (N_n-1)/60 "
                                       "stored separately",
                "unit": "raw IPS pressure psi; uniform cell-area proxy 1.0 "
                        "-> psi_cell_proxy (not converted to physical force)",
                "layout": "682 channels = 2 feet x 11 rows x 31 cols; "
                          "MATLAB reshape [11,31,2] linear index i+11*j+"
                          "341*k -> cached [2,11,31] via reshape"
                          "(N,2,31,11).transpose(0,1,3,2)",
            },
            "sequence_adapter": adapter,
            "evaluation_unit": "one complete trial instance = one label; "
                               "sequence-level CE, accuracy, macro-F1 and "
                               "per-subject/per-class coverage; 84/88 "
                               "observed subject x class combinations have "
                               "only 1 trial, so per-subject validation "
                               "coverage is limited and reported explicitly",
            "split_group": _split_group_block(dataset),
            "pending_items": [
                "manual/video verification of trial action boundaries and "
                "transition segments",
                "confirm condition semantics and whether multiple trials "
                "per subject x class remain separate",
                "confirm handling of missing forward/back/halfsquat "
                "conditions (no fabrication)",
                "freeze final task version after boundary audit; T* "
                "sensitivity must stay source-domain only",
            ],
            "source_root": "data/moveport/extracted",
        }
    if audit_summary is not None:
        card["audit_summary"] = audit_summary
        card["boundary_audit_summary_pending"] = True
    card["status"] = FROZEN_TASK_CARD_STATUS
    card["task_card_status"] = "frozen"
    card["frozen"] = True
    card["labels_and_inclusion_frozen"] = True
    card["freeze_version"] = TASK_VERSION
    card["freeze_date"] = FREEZE_DATE
    card["boundary_verification_status"] = (
        "known_limitation_pending_manual_or_video_verification")
    card = _attach_freeze_metadata(card, dataset)
    return card


def validate_task_card(card: dict) -> dict:
    """Validate required fields and explicit pending/unverified flags."""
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
    b = card.get("instance_boundary_source")
    if isinstance(b, dict):
        status = str(b.get("status", ""))
        if "pending" in status and not b.get("pending_audit"):
            errors.append("pending boundary status requires non-empty "
                          "pending_audit")
        if b.get("verified") is True and not b.get("verification_source"):
            errors.append("verified=True requires verification_source")
    elif not isinstance(b, str):
        errors.append("instance_boundary_source must be dict or str")
    ia = card.get("sequence_adapter")
    if isinstance(ia, dict):
        if ia.get("resample_library") != "scipy.signal.resample":
            errors.append("sequence_adapter must specify scipy.signal."
                          "resample")
        if ia.get("target_T_default") != DEFAULT_TARGET_T:
            errors.append("default target_T must be 1024 for first version")
        if "axis=0" not in str(ia.get("first_version_method", "")):
            errors.append("sequence_adapter method must resample axis=0")
    if card.get("dataset", "").startswith("Tactile") and \
            card.get("task_version") == TASK_VERSION:
        if card.get("status") == "draft_pending_user_confirmation" and \
                not card.get("pending_items"):
            errors.append("draft task card requires pending_items")
        if card.get("status") == FROZEN_TASK_CARD_STATUS:
            if card.get("frozen") is not True:
                errors.append("frozen task card requires frozen=True")
            if card.get("labels_and_inclusion_frozen") is not True:
                errors.append("frozen task card requires "
                              "labels_and_inclusion_frozen=True")
            if not card.get("known_limitations"):
                errors.append("frozen task card requires non-empty "
                              "known_limitations")
            if not card.get("pending_items"):
                errors.append("frozen task card requires non-empty "
                              "pending_items (known limitations/confirmations)")
            if not card.get("inclusion_rules"):
                errors.append("frozen task card requires inclusion_rules")
            if isinstance(card.get("instance_boundary_source"), dict):
                if card["instance_boundary_source"].get("verified") is False \
                        and not card["instance_boundary_source"].get(
                            "known_limitation"):
                    errors.append(
                        "unverified boundary in frozen card must be recorded "
                        "as a known_limitation")
    return {"valid": len(errors) == 0, "errors": errors,
            "required_fields": list(REQUIRED_TASK_CARD_FIELDS)}


def task_cards_dir(project_root: str | None = None) -> str:
    root = os.path.abspath(project_root or ".")
    return os.path.join(root, "experiments", "full_sequence_har",
                        "task_cards")


def task_card_path(dataset: str, project_root: str | None = None,
                   task_cards_dir_override: str | None = None) -> str:
    base = (os.path.abspath(task_cards_dir_override)
            if task_cards_dir_override else task_cards_dir(project_root))
    return os.path.join(base, f"{dataset}_task_card.json")


def save_task_card(path: str, card: dict) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    validation = validate_task_card(card)
    out = dict(card)
    out["task_card_hash"] = compute_json_hash(
        {k: v for k, v in card.items() if k != "task_card_hash"})
    out["task_card_validation"] = validation
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    return out


def load_task_card(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compute_json_hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      default=_json_default)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def task_card_hash_of(card: dict) -> str:
    """Return the canonical task-card hash (stable if a card was saved)."""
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
        if isinstance(o, np.ndarray):
            return o.tolist()
    except Exception:
        pass
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))
