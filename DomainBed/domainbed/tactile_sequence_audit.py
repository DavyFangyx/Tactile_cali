"""Task-card generation and complete-instance boundary audit for HAR main line.

Produces machine-readable task cards (JSON) and per-instance / per-subject-
class audit tables, plus a Chinese data-audit report.  No old 0.5 s window
counts are reused as instance counts.
"""
from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_data as SD

AUDIT_SCHEMA = "tactile_full_sequence_audit/v1"


def _median_stats(values):
    arr = np.asarray([v for v in values if v is not None and
                      np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "min": None, "median": None, "mean": None,
                "max": None, "sum": None}
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "median": float(np.median(arr)),
        "mean": float(arr.mean()),
        "max": float(arr.max()),
        "sum": float(arr.sum()),
    }


def summarize_records(records, classes, class_keys=None,
                      native_summaries=None) -> dict:
    """Summarize instance records and optional per-instance native metrics.

    Pure function; used by the audit script and unit tests.  Category gaps
    and single-trial subject x class combinations are reported explicitly.
    """
    records = list(records)
    n = len(records)
    subjects = sorted({str(r.get("subject")) for r in records},
                      key=SD._subject_sort_key)
    per_subject = Counter(str(r.get("subject")) for r in records)
    per_class = Counter(str(r.get("class_name")) for r in records)
    per_subject_class = OrderedDict()
    for r in records:
        key = (str(r.get("subject")), str(r.get("class_name")))
        per_subject_class[key] = per_subject_class.get(key, 0) + 1
    missing_combos = []
    single_trial_combos = []
    multi_trial_combos = []
    for s in subjects:
        for c in classes:
            cnt = int(per_subject_class.get((s, str(c)), 0))
            if cnt == 0:
                missing_combos.append({"subject": s, "class_name": str(c)})
            elif cnt == 1:
                single_trial_combos.append({"subject": s,
                                            "class_name": str(c),
                                            "n_instances": 1})
            else:
                multi_trial_combos.append({"subject": s,
                                           "class_name": str(c),
                                           "n_instances": int(cnt)})
    subject_missing_classes = {}
    for s in subjects:
        subject_missing_classes[s] = [
            str(c) for c in classes
            if int(per_subject_class.get((s, str(c)), 0)) == 0]
    subject_present_classes = {
        s: [str(c) for c in classes
            if int(per_subject_class.get((s, str(c)), 0)) > 0]
        for s in subjects
    }
    out = {
        "n_instances": int(n),
        "n_subjects": int(len(subjects)),
        "subjects": subjects,
        "per_subject_counts": {s: int(per_subject[s]) for s in subjects},
        "per_class_counts": {str(c): int(per_class[str(c)])
                             for c in classes},
        "per_subject_class_counts": [
            {"subject": s, "class_name": str(c),
             "n_instances": int(per_subject_class.get((s, str(c)), 0))}
            for s in subjects for c in classes
        ],
        "observed_subject_class_combinations": int(
            len([k for k, v in per_subject_class.items() if v > 0])),
        "possible_subject_class_combinations": int(
            len(subjects) * len(classes)),
        "missing_subject_class_combinations": missing_combos,
        "single_trial_subject_class_combinations": single_trial_combos,
        "multi_trial_subject_class_combinations": multi_trial_combos,
        "subject_missing_classes": subject_missing_classes,
        "subject_present_classes": subject_present_classes,
        "class_coverage_complete_per_subject": bool(
            len(missing_combos) == 0),
        "class_coverage_note": (
            "missing subject x class combinations are reported explicitly "
            "and never filled by synthetic samples or window duplication"),
    }
    if native_summaries is not None:
        ns = list(native_summaries)
        out["native"] = {
            "n_loaded": int(len(ns)),
            "durations_sec": _median_stats(
                [x.get("duration_support_sec") for x in ns]),
            "N_native": _median_stats([x.get("N_native") for x in ns]),
            "native_hz_counts": {
                str(k): int(v) for k, v in Counter(
                    [x.get("native_hz") for x in ns]).items()},
            "effective_hz_at_target_T": _median_stats(
                [x.get("effective_hz") for x in ns]),
            "validity_all_true_count": int(
                sum(1 for x in ns if x.get("native_valid_all", True))),
            "validity_incomplete_count": int(
                sum(1 for x in ns
                    if not x.get("native_valid_all", True))),
            "boundary_status_counts": {
                str(k): int(v) for k, v in Counter(
                    [x.get("boundary_status", "unknown") for x in ns]).items()},
            "units": {
                str(k): int(v) for k, v in Counter(
                    [x.get("field_unit") for x in ns]).items()},
        }
    return out


def _collect_native_summaries(dataset, records, project_root,
                              target_T=SPECS.DEFAULT_TARGET_T):
    summaries = []
    errors = []
    extras = {
        "self_raw_median_hz": [],
        "self_valid_row_fraction": [],
        "self_raw_max_gap_sec": [],
        "up_pressure_finite_fraction": [],
        "up_cell_area_verified_counts": Counter(),
        "up_insole_size_counts": Counter(),
        "up_weight_kg_range": [],
        "mp_video_present": 0,
        "mp_video_missing": 0,
        "mp_video_bytes": [],
        "mp_raw_min": [],
        "mp_raw_max": [],
        "raw_negative_count": 0,
    }
    for i, rec in enumerate(records):
        try:
            loaded = SD.load_native_sequence(rec, project_root)
        except Exception as exc:  # pragma: no cover - reported in audit
            errors.append({"instance_id": rec.get("instance_id"),
                           "error": str(exc)})
            continue
        nm = loaded["meta"]
        meta = SD.build_instance_metadata(rec, nm, target_T=target_T)
        summaries.append(meta)
        if dataset == "TactileSelfAction":
            rts = nm.get("raw_time_stats") or {}
            for side in ("left", "right"):
                st = rts.get(side) or {}
                if st.get("raw_median_hz"):
                    extras["self_raw_median_hz"].append(
                        float(st["raw_median_hz"]))
                if st.get("raw_n_rows"):
                    extras["self_valid_row_fraction"].append(
                        float(st["valid_rows"]) / float(st["raw_n_rows"]))
                if st.get("raw_max_gap_sec") is not None:
                    extras["self_raw_max_gap_sec"].append(
                        float(st["raw_max_gap_sec"]))
        elif dataset == "TactileUnderPressureAction":
            sm = nm.get("source_metadata") or {}
            if sm.get("pressure_finite_fraction") is not None:
                extras["up_pressure_finite_fraction"].append(
                    float(sm["pressure_finite_fraction"]))
            extras["up_cell_area_verified_counts"][
                str(sm.get("cell_area_verified_against_size_table"))] += 1
            extras["up_insole_size_counts"][str(sm.get("insole_size"))] += 1
            if sm.get("weight_kg") is not None:
                extras["up_weight_kg_range"].append(float(sm["weight_kg"]))
        else:
            sm = nm.get("source_metadata") or {}
            if sm.get("video_exists"):
                extras["mp_video_present"] += 1
                if sm.get("video_bytes"):
                    extras["mp_video_bytes"].append(float(sm["video_bytes"]))
            else:
                extras["mp_video_missing"] += 1
            if sm.get("raw_min") is not None:
                extras["mp_raw_min"].append(float(sm["raw_min"]))
            if sm.get("raw_max") is not None:
                extras["mp_raw_max"].append(float(sm["raw_max"]))
            extras["raw_negative_count"] += int(sm.get("negative_count", 0))
    summary_extra = {}
    if dataset == "TactileSelfAction":
        summary_extra = {
            "raw_median_hz_stats": _median_stats(extras["self_raw_median_hz"]),
            "valid_row_fraction_stats": _median_stats(
                extras["self_valid_row_fraction"]),
            "raw_max_gap_sec_stats": _median_stats(
                extras["self_raw_max_gap_sec"]),
        }
    elif dataset == "TactileUnderPressureAction":
        summary_extra = {
            "pressure_finite_fraction_stats": _median_stats(
                extras["up_pressure_finite_fraction"]),
            "cell_area_verified_counts": dict(
                extras["up_cell_area_verified_counts"]),
            "insole_size_counts": dict(extras["up_insole_size_counts"]),
            "weight_kg_stats": _median_stats(extras["up_weight_kg_range"]),
        }
    else:
        summary_extra = {
            "video_present_count": int(extras["mp_video_present"]),
            "video_missing_count": int(extras["mp_video_missing"]),
            "video_bytes_stats": _median_stats(extras["mp_video_bytes"]),
            "raw_min_stats": _median_stats(extras["mp_raw_min"]),
            "raw_max_stats": _median_stats(extras["mp_raw_max"]),
            "negative_value_count": int(extras["raw_negative_count"]),
        }
    return summaries, errors, summary_extra


def _write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write("")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fieldnames})


def _instance_csv_row(rec: dict, meta: dict | None = None):
    meta = meta or {}
    return {
        "instance_id": rec.get("instance_id"),
        "dataset": rec.get("dataset"),
        "subject": rec.get("subject"),
        "class_name": rec.get("class_name"),
        "class_key": rec.get("class_key"),
        "class_index": rec.get("class_index"),
        "label": rec.get("label"),
        "condition": json.dumps(rec.get("condition", {}),
                                ensure_ascii=False, sort_keys=True),
        "source_path": rec.get("source_path"),
        "N_native": meta.get("N_native"),
        "native_hz": meta.get("native_hz"),
        "native_start": meta.get("native_start"),
        "native_last_timestamp": meta.get("native_last_timestamp"),
        "duration_support_sec": meta.get("duration_support_sec"),
        "target_T": meta.get("target_T"),
        "effective_hz": meta.get("effective_hz"),
        "validity_all": (meta.get("validity") or {}).get(
            "native_valid_all"),
        "field_unit": meta.get("field_unit"),
        "raw_unit": meta.get("raw_unit"),
        "boundary_source": rec.get("boundary_source"),
        "boundary_status": rec.get("boundary_status", "pending_audit"),
        "boundary_pending_reasons": "; ".join(
            rec.get("boundary_pending_reasons", [])),
        "task_version": SD.TASK_VERSION,
        "split_group": rec.get("split_group"),
    }


def _exclusion_csv_row(rec: dict):
    return {
        "instance_id": rec.get("instance_id"),
        "dataset": rec.get("dataset"),
        "subject": rec.get("subject"),
        "class_name": rec.get("class_name"),
        "condition": json.dumps(rec.get("condition", {}),
                                ensure_ascii=False, sort_keys=True),
        "source_path": rec.get("source_path"),
        "exclusion_reason": rec.get("exclusion_reason"),
        "exclusion_detail": json.dumps(rec.get("exclusion_detail", {}),
                                       ensure_ascii=False, sort_keys=True),
        "task_version": SD.TASK_VERSION,
    }


def _per_subject_class_rows(summary):
    rows = []
    for r in summary["per_subject_class_counts"]:
        rows.append(dict(r))
    return rows


def audit_dataset(dataset: str, project_root: str | None = None,
                  load_native: bool = True,
                  target_T: int = SPECS.DEFAULT_TARGET_T,
                  task_cards_dir_override: str | None = None) -> dict:
    """Audit one dataset and build its machine-readable task card."""
    project_root = os.path.abspath(project_root or SD.DEFAULT_PROJECT_ROOT)
    rec_info = SD.build_instance_records(dataset, project_root,
                                         include_excluded=True)
    classes = rec_info["classes"]
    class_keys = rec_info["class_keys"]
    native_summaries, load_errors, summary_extra = [], [], {}
    if load_native:
        native_summaries, load_errors, summary_extra = \
            _collect_native_summaries(dataset, rec_info["included"],
                                      project_root, target_T=target_T)
    summary = summarize_records(
        rec_info["included"], classes, class_keys,
        native_summaries=(native_summaries if load_native else None))
    summary["dataset"] = dataset
    summary["task_version"] = SD.TASK_VERSION
    summary["task_card_schema"] = SPECS.TASK_CARD_SCHEMA
    summary["load_errors"] = load_errors
    summary["native_checks"] = summary_extra
    excluded_by_reason = Counter(
        str(r.get("exclusion_reason")) for r in rec_info["excluded"])
    summary["excluded_total"] = int(len(rec_info["excluded"]))
    summary["excluded_by_reason"] = {
        str(k): int(v) for k, v in excluded_by_reason.items()}
    # boundary audit pending count: all included records currently pending
    bc = Counter(str(r.get("boundary_status", "pending_audit"))
                 for r in rec_info["included"])
    summary["boundary_status_counts"] = {str(k): int(v)
                                         for k, v in bc.items()}
    summary["pending_audit_instance_count"] = int(sum(
        v for k, v in bc.items() if "pending" in k or k == "unverified"))
    summary["boundary_verified_instance_count"] = int(
        len(rec_info["included"]) -
        summary["pending_audit_instance_count"])
    # deterministic dataset-specific audit findings (no wall-clock timestamps
    # inside the task card so its hash is reproducible)
    findings = {}
    if dataset == "TactileSelfAction":
        all_recs = list(rec_info["included"]) + list(rec_info["excluded"])
        flag_mismatch = 0
        for r in all_recs:
            rts = r.get("raw_time_stats") or {}
            left_n = int((rts.get("left") or {}).get("valid_rows", 0))
            right_n = int((rts.get("right") or {}).get("valid_rows", 0))
            lflag = str(r.get("manifest_has_left_flag", "")).lower() == "true"
            rflag = str(r.get("manifest_has_right_flag", "")).lower() == "true"
            if (lflag and left_n <= SD.SELF_MIN_VALID_ROWS) or \
                    (rflag and right_n <= SD.SELF_MIN_VALID_ROWS):
                flag_mismatch += 1
        findings = {
            "manifest_has_left_right_true_but_foot_invalid_count":
                int(flag_mismatch),
            "note": "session_manifest.csv has_left/has_right are True for all "
                    "manifest rows even when an npz side has 0 valid rows; "
                    "inclusion is decided from actual valid rows (>50 per "
                    "foot), not from the manifest booleans",
            "single_foot_excluded_subjects": sorted(
                {str(r.get("subject")) for r in rec_info["excluded"]},
                key=SD._subject_sort_key),
        }
    elif dataset == "TactileUnderPressureAction":
        findings = {
            "pressure_all_finite_verified": bool(
                summary_extra.get("pressure_finite_fraction_stats", {}).get(
                    "min") == 1.0),
            "cell_areas_verified_against_size_table_all": bool(
                summary_extra.get("cell_area_verified_counts") ==
                {"True": len(rec_info["included"])}),
            "note": "all included sequences have finite pressure and "
                    "per-subject cell_areas matching the layout size table; "
                    "official per-sequence instance boundaries are absent",
        }
    else:
        findings = {
            "healthy_four_condition_trials": int(len(rec_info["included"])),
            "patient_S25_excluded_trials": int(sum(
                1 for r in rec_info["excluded"]
                if r.get("exclusion_reason") == "excluded_patient_S25")),
            "non_task_condition_trials_excluded": int(sum(
                1 for r in rec_info["excluded"]
                if r.get("exclusion_reason") == "non_task_condition_dir")),
            "video_present_count": int(summary_extra.get(
                "video_present_count", 0)),
            "video_content_manually_verified": False,
            "note": "all healthy trial files in the four task directories "
                    "have a matching video_<suffix>.avi present, but video "
                    "content/boundaries were not manually verified; S25 and "
                    "treadmill/ground_gait directories are excluded",
        }
    summary["audit_findings"] = findings
    # task card with audit summary (deterministic; no timestamp in card)
    compact_summary = {
        "n_included_instances": summary["n_instances"],
        "n_subjects": summary["n_subjects"],
        "subjects": summary["subjects"],
        "per_class_counts": summary["per_class_counts"],
        "per_subject_counts": summary["per_subject_counts"],
        "possible_subject_class_combinations":
            summary["possible_subject_class_combinations"],
        "observed_subject_class_combinations":
            summary["observed_subject_class_combinations"],
        "missing_subject_class_combinations":
            summary["missing_subject_class_combinations"],
        "single_trial_subject_class_combination_count":
            len(summary["single_trial_subject_class_combinations"]),
        "excluded_total": summary["excluded_total"],
        "excluded_by_reason": summary["excluded_by_reason"],
        "pending_audit_instance_count":
            summary["pending_audit_instance_count"],
        "durations_sec": (summary.get("native") or {}).get(
            "durations_sec"),
        "N_native": (summary.get("native") or {}).get("N_native"),
        "native_hz_counts": (summary.get("native") or {}).get(
            "native_hz_counts"),
        "native_checks": summary_extra,
        "audit_findings": findings,
    }
    card = SPECS.build_task_card(dataset, project_root,
                                 audit_summary=compact_summary)
    card_path = SPECS.task_card_path(dataset, project_root,
                                     task_cards_dir_override)
    saved_card = SPECS.save_task_card(card_path, card)
    # re-attach hash info without changing audit content
    summary["task_card_path"] = card_path
    summary["task_card_hash"] = saved_card.get("task_card_hash")
    summary["task_card_validation"] = saved_card.get(
        "task_card_validation")
    summary["instance_rows"] = [
        _instance_csv_row(r, meta) for r, meta in zip(
            rec_info["included"],
            native_summaries if load_native else [None] *
            len(rec_info["included"]))
    ]
    summary["exclusion_rows"] = [
        _exclusion_csv_row(r) for r in rec_info["excluded"]]
    summary["per_subject_class_rows"] = _per_subject_class_rows(summary)
    summary["_raw"] = {
        "records_info": rec_info,
        "native_summaries": native_summaries,
        "task_card": saved_card,
    }
    return summary


def _md_table(headers, rows):
    lines = ["| " + " | ".join(str(h) for h in headers) + " |",
             "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(
            "" if v is None else str(v) for v in r) + " |")
    return "\n".join(lines)


def _fmt_num(v, nd=3):
    if v is None:
        return "pending/unverified"
    try:
        return f"{float(v):.{nd}f}"
    except Exception:
        return str(v)


def render_chinese_audit_report(audits: dict) -> str:
    """Render a data-user-oriented Chinese audit report from audit dicts."""
    lines = [
        "# 完整序列 HAR 任务卡与实例边界审计报告",
        "",
        f"任务版本：`{SPECS.TASK_VERSION}`（冻结任务卡，标签映射与纳入/排除"
        f"规则已冻结）；协议版本：`{SPECS.PROTOCOL_VERSION}`；默认长度适配："
        f"`{SPECS.RESAMPLE_METHOD}`，`T*=1024`（512/1024/2048 仅用于源域"
        "长度敏感性检查）。本报告记录完整实例原始统计、冻结的纳入/排除"
        "规则以及边界待核验项；所有人工/视频/官方边界核验尚未完成，统一"
        "作为已知限制记录，不伪造已验证。未使用旧 0.5 s 窗口数量作为实例"
        "数，未按压力稳定性改边界，未自动切窗。",
        "",
        "## 1. 三数据集总览",
        "",
    ]
    overview = []
    for ds in SPECS.DATASET_NAMES:
        a = audits[ds]
        nat = a.get("native") or {}
        dur = nat.get("durations_sec") or {}
        nn = nat.get("N_native") or {}
        overview.append([
            ds, a["n_instances"], a["n_subjects"],
            a["excluded_total"], _fmt_num(dur.get("median"), 3),
            f"{_fmt_num(dur.get('min'), 3)}-"
            f"{_fmt_num(dur.get('max'), 3)}",
            _fmt_num(nn.get("median"), 1),
            a["pending_audit_instance_count"],
        ])
    lines.append(_md_table(
        ["数据集", "完整实例数", "受试者数", "排除记录数", "时长中位 [s]",
         "时长最小-最大 [s]", "N_native 中位", "边界 pending 实例数"],
        overview))
    lines += [
        "",
        "说明：时长按采样支撑约定 $D_n=N_n\\Delta t_n$ 统计；UnderPressure "
        "与 MovePort 为序列/试次文件级完整实例，自采为双足有效 session。",
        "",
    ]
    # per dataset sections
    for idx, ds in enumerate(SPECS.DATASET_NAMES, start=2):
        a = audits[ds]
        raw = a["_raw"]
        card = raw["task_card"]
        nat = a.get("native") or {}
        dur = nat.get("durations_sec") or {}
        nn = nat.get("N_native") or {}
        lines += [f"## {idx}. {ds}", ""]
        lines += [
            f"- 任务卡：`{a['task_card_path']}`（task_id="
            f"`{card.get('task_id')}`，task_version=`{SD.TASK_VERSION}`，"
            f"status=`{card.get('status')}`，task_card_hash=`"
            f"{card.get('task_card_hash')}`，冻结版本=`"
            f"{card.get('freeze_version')}`）。",
            f"- 目标语义：{card['target_semantics']['summary']}",
            f"- 标签状态：{card['target_semantics'].get('label_semantics_status')}",
            f"- 观测单位：{card['unit_of_observation']}",
            f"- 纳入规则：{'; '.join(card.get('inclusion_rules', []))}",
            f"- 排除规则：{'; '.join(card.get('exclusion_rules', []))}",
            f"- 冻结范围摘要：`{json.dumps(card.get('frozen_dataset_scope', {}), ensure_ascii=False)}`",
            f"- 允许上下文：{card['allowed_context']}；causal="
            f"`{card['causal']}`。",
            f"- 源采样：{card['source_rate']}",
            f"- 实例边界状态：`{card['instance_boundary_source']['status']}`"
            f"（标签与纳入规则已冻结；边界来源冻结为完整 session/sequence/"
            f"trial 文件级；人工/视频或官方边界核验未完成，作为已知限制"
            f"记录，已验证=`{card['instance_boundary_source'].get('verified')}`）；"
            f"待核验项：{'; '.join(card['instance_boundary_source']['pending_audit'])}",
            "- 已知限制：",
        ]
        for lim in card.get("known_limitations", []):
            lines.append(f"  - {lim}")
        lines += [
            "- 标签映射：`" + json.dumps(card["label_mapping"],
                                        ensure_ascii=False) + "`",
            "",
        ]
        # excluded/missing details
        lines += ["### " + str(idx) + ".1 实例统计与排除", ""]
        per_cls = [[k, v] for k, v in a["per_class_counts"].items()]
        lines.append("类别实例数：")
        lines.append("")
        lines.append(_md_table(["类别", "实例数"], per_cls))
        lines.append("")
        if "excluded_by_reason" in a and a["excluded_by_reason"]:
            ex_rows = [[k, v] for k, v in a["excluded_by_reason"].items()]
            lines.append("排除记录（按原因）：")
            lines.append("")
            lines.append(_md_table(["排除原因", "记录数"], ex_rows))
            lines.append("")
        lines.append(
            f"受试者×类别组合：可能 {a['possible_subject_class_combinations']} "
            f"个，实际 {a['observed_subject_class_combinations']} 个，缺失 "
            f"{len(a['missing_subject_class_combinations'])} 个，仅 1 条实例的"
            f"组合 {len(a['single_trial_subject_class_combinations'])} 个，"
            f"多条实例的组合 {len(a['multi_trial_subject_class_combinations'])} "
            f"个。")
        if a["missing_subject_class_combinations"]:
            miss = ", ".join(
                f"{m['subject']}×{m['class_name']}"
                for m in a["missing_subject_class_combinations"])
            lines.append(f"缺失组合：{miss}。")
        if a.get("subject_missing_classes"):
            subj_miss = [f"{s}: {', '.join(v)}" for s, v in
                         a["subject_missing_classes"].items() if v]
            if subj_miss:
                lines.append("每受试者缺失类别：" + "; ".join(subj_miss) + "。")
        lines.append("")
        lines.append("每受试者实例数：")
        lines.append("")
        lines.append(_md_table(
            ["受试者", "实例数"],
            [[k, v] for k, v in a["per_subject_counts"].items()]))
        lines.append("")
        # per subject x class matrix
        subjects = a["subjects"]
        classes = sorted(a["per_class_counts"].keys())
        mat = {(r["subject"], r["class_name"]): r["n_instances"]
               for r in a["per_subject_class_counts"]}
        rows_mat = [[s] + [mat.get((s, c), 0) for c in classes]
                    for s in subjects]
        lines.append("受试者×类别实例数矩阵：")
        lines.append("")
        lines.append(_md_table(["受试者"] + classes, rows_mat))
        lines.append("")
        # duration/sampling
        lines += ["### " + str(idx) + ".2 原始时长、采样与有效性", ""]
        if nat:
            lines += [
                f"- 时长支撑 $D_n$ [s]：min={_fmt_num(dur.get('min'), 3)}，"
                f"median={_fmt_num(dur.get('median'), 3)}，"
                f"mean={_fmt_num(dur.get('mean'), 3)}，"
                f"max={_fmt_num(dur.get('max'), 3)}。",
                f"- 原生采样点数 $N_n$：min={_fmt_num(nn.get('min'), 1)}，"
                f"median={_fmt_num(nn.get('median'), 1)}，"
                f"max={_fmt_num(nn.get('max'), 1)}。",
                f"- 原生采样率分布：{nat.get('native_hz_counts')}。",
                f"- 原生有效性全真实例：{nat.get('validity_all_true_count')}"
                f"；不完整 validity 实例：{nat.get('validity_incomplete_count')}。",
                f"- 原始字段单位分布：{nat.get('units')}。",
            ]
        checks = a.get("native_checks") or {}
        lines.append(f"- 原生审计附加检查：`{json.dumps(checks, ensure_ascii=False)}`")
        findings = a.get("audit_findings") or {}
        if findings:
            lines.append(
                f"- 审计发现：`{json.dumps(findings, ensure_ascii=False)}`")
        lines.append(
            f"- 原生加载错误数：{len(a.get('load_errors', []))}。")
        lines.append("")
        lines.append("### " + str(idx) + ".3 边界待人工/视频核验项")
        lines.append("")
        lines.append(
            f"所有 {a['pending_audit_instance_count']} 条已纳入实例的边界状态为 "
            f"`pending_audit`（已知限制，未标记已验证）；冻结边界来源为完整 "
            f"session/sequence/trial 文件，未验证真实动作起点/终点、准备/结束"
            f"段、是否单文件含多动作阶段或转换段。待核验清单：")
        for item in card["instance_boundary_source"]["pending_audit"]:
            lines.append(f"- {item}")
        lines.append(
            "- 本审计没有根据压力稳定性修改边界，也没有把任何文件切成 "
            "0.5 s 窗口。")
        lines.append("")
        lines.append("### " + str(idx) + ".4 划分与评价边界")
        lines.append("")
        sg = card["split_group"]
        lines += [
            f"- 划分单位：{sg['unit']}。",
            f"- 外层协议：{sg['outer_protocol']}；留出身份："
            f"{sg['outer_identity']}。",
            f"- 源域 train/val 分组：{sg['source_train_val_group']}。",
            f"- 旧窗口 split/mapping/hash 兼容："
            f"{sg['old_window_split_compatible']}。",
            f"- 备注：{sg['note']}。",
            "",
        ]
        # excluded rows summary
        ex_raw = raw["records_info"]["excluded"]
        if ex_raw:
            reason_detail = {}
            for r in ex_raw:
                reason = str(r.get("exclusion_reason"))
                bucket = reason_detail.setdefault(
                    reason, {"count": 0, "subjects": Counter(),
                             "conditions": Counter()})
                bucket["count"] += 1
                bucket["subjects"][str(r.get("subject"))] += 1
                bucket["conditions"][str(
                    r.get("condition_name") or
                    (r.get("condition") or {}).get("sequence") or
                    (r.get("condition") or {}).get("action") or
                    (r.get("condition") or {}).get("condition") or "")] += 1
            lines.append("### " + str(idx) + ".5 排除原因明细")
            lines.append("")
            for reason, b in reason_detail.items():
                lines.append(
                    f"- `{reason}`：{b['count']} 条；受试者计数 "
                    f"{dict(b['subjects'])}；条件/动作计数 "
                    f"{dict(b['conditions'])}。")
            lines.append("")
        lines += [
            "### " + str(idx) + ".6 本数据集已知限制与待确认项",
            "",
        ]
        for p in card.get("pending_items", []):
            lines.append(f"- {p}")
        lines.append("")
    lines += [
        "## 5. 全局已知限制与待用户确认项",
        "",
        f"- 任务版本 `{SPECS.TASK_VERSION}` 已冻结标签映射、纳入/排除规则与"
        "完整试次边界来源（完整 session/sequence/trial 文件级）；所有实例的"
        "人工/视频或官方边界核验仍未完成（`pending_audit`），作为已知限制"
        "记录，不伪造已验证；后续完成核验时以新任务版本更新。",
        "- 标签语义：自采 11 类来自用户确认动作名称表；UnderPressure 四类为"
        "序列名前缀项目派生任务（Hop→Jump 合并与 Idle 排除已在当前版本冻结，"
        "如需变更须新任务版本并重新标注）；MovePort 四类为目录条件名，非逐帧/"
        "转换段标注。",
        "- 首版长度适配固定使用 scipy.signal.resample、T*=1024；512/1024/2048 "
        "只用于源域/全数据描述性长度敏感性检查，不应依据外层测试选择 T。",
        "- 静态参考独立校准试次与阈值尚未按新完整实例时间范围冻结；代表成分"
        " smoke/正式成分实验中的样本内参考仅作为显式 control 标注，不作为"
        "正式独立静态参考结论。",
        "",
    ]
    return "\n".join(lines)


def run_audit(project_root: str | None = None,
              out_dir: str | None = None,
              datasets=None,
              load_native: bool = True,
              write: bool = True,
              target_T: int = SPECS.DEFAULT_TARGET_T):
    """Run audits for selected datasets, write cards/CSV/JSON/report."""
    project_root = os.path.abspath(project_root or SD.DEFAULT_PROJECT_ROOT)
    out_dir = os.path.abspath(
        out_dir or os.path.join(project_root, "experiments",
                                "full_sequence_har"))
    datasets = list(datasets or SPECS.DATASET_NAMES)
    task_cards_dir = os.path.join(out_dir, "task_cards")
    audit_dir = os.path.join(out_dir, "audit")
    os.makedirs(audit_dir, exist_ok=True)
    os.makedirs(task_cards_dir, exist_ok=True)
    audits = {}
    for ds in datasets:
        a = audit_dataset(ds, project_root, load_native=load_native,
                          target_T=target_T,
                          task_cards_dir_override=task_cards_dir)
        audits[ds] = a
        if write:
            _write_csv(os.path.join(audit_dir, f"{ds}_instances.csv"),
                       a["instance_rows"])
            _write_csv(os.path.join(
                audit_dir, f"{ds}_per_subject_class.csv"),
                a["per_subject_class_rows"])
            _write_csv(os.path.join(audit_dir, f"{ds}_exclusions.csv"),
                       a["exclusion_rows"])
            save_obj = {k: v for k, v in a.items()
                        if k not in ("instance_rows", "exclusion_rows",
                                     "per_subject_class_rows", "_raw")}
            SD._write_json(os.path.join(
                audit_dir, f"{ds}_audit_summary.json"), save_obj)
    if write:
        compact_all = {}
        for ds, a in audits.items():
            compact_all[ds] = {k: v for k, v in a.items()
                               if k not in ("instance_rows",
                                            "exclusion_rows",
                                            "per_subject_class_rows",
                                            "_raw")}
        SD._write_json(os.path.join(audit_dir, "audit_summary.json"), {
            "schema": AUDIT_SCHEMA,
            "task_version": SPECS.TASK_VERSION,
            "protocol_version": SPECS.PROTOCOL_VERSION,
            "default_target_T": SPECS.DEFAULT_TARGET_T,
            "sensitivity_Ts": list(SPECS.SENSITIVITY_TS),
            "datasets": compact_all,
        })
        report = render_chinese_audit_report(audits)
        with open(os.path.join(audit_dir, "审计报告.md"), "w",
                  encoding="utf-8") as f:
            f.write(report)
    return audits
