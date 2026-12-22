"""Protocols (task Y LOSO, identity S cross-recording) and readout evaluation.

Two isolated protocol families are built from complete instance metadata:

* Task Y: leave-one-subject-out (LOSO); test subject(s) never appear in
  source train/val.
* Identity S: within an outer source domain (excluding the outer held-out
  subject), complete independent recordings of the same subject are split
  into train/val/test, preferably within the same action.  A recording is
  never sliced across splits; insufficient independent recordings yield an
  explicit ``insufficient_independent_recordings`` support row and no
  evaluation, never a same-recording split.

Evaluation interface supports common support intersection across branches,
no-input baselines, linear primary and optional small-MLP supplementary
readouts, classification CE/accuracy/macro-F1-present/class-coverage and
regression MSE/MAE/R2, U_Q and conditional/joint increments, native recovery
errors, factor-subterm readouts, and coverage/exclusion reasons.  Encoders
reuse the existing structure-matched self-reconstruction templates and are
fitted on protocol source-train only without labels.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_stage2_decoupling as S2
from domainbed import tactile_sequence_component_encoders as ENC


def _sha256_json(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------
def _subject_sort_key(s):
    s = str(s)
    digits = "".join(ch for ch in s if ch.isdigit())
    prefix = "".join(ch for ch in s if not ch.isdigit())
    return (prefix, int(digits) if digits else 10 ** 12, s)


def _norm_record(rec, idx=None):
    iid = rec.get("instance_id")
    if iid is None:
        iid = rec.get("id", f"idx{idx if idx is not None else 0}")
    subject = rec.get("subject")
    if subject is None:
        raise ValueError(f"record {iid}: missing subject")
    action = rec.get("class_name", rec.get("action",
                                           rec.get("class_key",
                                                   rec.get("condition"))))
    if action is None and rec.get("label") is not None:
        action = str(rec["label"])
    recording_id = rec.get("recording_id")
    if recording_id is None:
        recording_id = rec.get("recording")
    if recording_id is not None:
        recording_id = str(recording_id) if str(recording_id).strip() != "" \
            else None
    split_group = rec.get("split_group", iid)
    return {
        "global_index": int(rec.get("global_index", idx if idx is not None
                                    else 0)),
        "instance_id": str(iid),
        "subject": str(subject),
        "action": None if action is None else str(action),
        "class_name": None if action is None else str(action),
        "provided_label": (int(rec["label"])
                           if rec.get("label") is not None and
                           str(rec.get("label")).lstrip("-").isdigit()
                           else rec.get("label")),
        "recording_id": recording_id,
        "split_group": str(split_group),
    }


def _normalize_records(records):
    if isinstance(records, dict) and "instances" in records:
        records = records["instances"]
    out = []
    seen = set()
    for i, r in enumerate(records):
        nr = _norm_record(r, i)
        # prefer explicit global_index if provided
        if r.get("global_index") is not None:
            nr["global_index"] = int(r["global_index"])
        if nr["instance_id"] in seen:
            raise ValueError(f"duplicate instance_id {nr['instance_id']}")
        seen.add(nr["instance_id"])
        out.append(nr)
    return out


def _split_meta(instances, indices, target_labels, label_by_id,
                extra_fields=()):
    ids = [instances[i]["instance_id"] for i in indices]
    recs = [instances[i]["recording_id"] for i in indices]
    subs = [instances[i]["subject"] for i in indices]
    acts = [instances[i]["action"] for i in indices]
    labs = [int(target_labels[i]) for i in indices] if labels_are_int(
        target_labels) else [target_labels[i] for i in indices]
    out = {
        "indices": [int(i) for i in indices],
        "global_indices": [int(instances[i]["global_index"])
                           for i in indices],
        "instance_ids": ids,
        "subjects": subs,
        "recordings": recs,
        "actions": acts,
        "labels": labs,
        "n_instances": len(indices),
        "n_unique_subjects": len(set(subs)),
        "n_unique_recordings": len(set(x for x in recs if x is not None)),
    }
    for f in extra_fields:
        out[f] = [instances[i].get(f) for i in indices]
    return out


def labels_are_int(seq):
    for x in seq:
        if x is None or isinstance(x, bool):
            return False
        try:
            int(x)
        except (TypeError, ValueError):
            return False
        if not (isinstance(x, (int, np.integer)) or
                (isinstance(x, float) and float(x).is_integer()) or
                (isinstance(x, str) and x.lstrip("-").isdigit())):
            return False
    return True


def _assign_groups(groups, val_fraction=0.2, seed=0):
    """Deterministic whole-group train/val assignment."""
    groups = [str(g) for g in sorted(set(groups))]
    if not groups:
        return [], [], {"reason": "no_groups"}
    rng = np.random.RandomState(int(seed))
    order = list(rng.permutation(len(groups)))
    perm = [groups[i] for i in order]
    n = len(perm)
    if n < 2:
        return perm, [], {"n_groups": n, "val_groups": 0,
                          "note": "fewer_than_two_groups_all_source_train"}
    n_val = int(round(float(val_fraction) * n))
    n_val = max(1, min(n - 1, n_val))
    val = sorted(perm[:n_val])
    train = sorted(perm[n_val:])
    return train, val, {"n_groups": n, "n_val_groups": len(val),
                        "val_fraction_requested": float(val_fraction),
                        "seed": int(seed),
                        "group_assignment": "whole split_group values"}


def _protocol_status(train_ids, val_ids, test_ids, n_classes_train,
                     n_classes_test):
    reasons = []
    if len(train_ids) == 0:
        reasons.append("empty_train_split")
    if len(val_ids) == 0:
        reasons.append("empty_validation_split")
    if len(test_ids) == 0:
        reasons.append("empty_test_split")
    if n_classes_train < 2:
        reasons.append("fewer_than_two_classes_in_train")
    if n_classes_test == 0:
        reasons.append("no_classes_in_test")
    return ("sufficient" if not reasons else "insufficient_data"), reasons


def build_task_loso_protocol(records, *, fold=0, held_out_subject=None,
                             val_fraction=0.2, seed=0, class_names=None,
                             task_name="Y"):
    """Build cross-person LOSO task protocol (held-out subject test)."""
    inst = _normalize_records(records)
    if not inst:
        raise ValueError("records empty")
    subjects = sorted({r["subject"] for r in inst}, key=_subject_sort_key)
    if held_out_subject is None:
        if fold < 0 or fold >= len(subjects):
            raise ValueError(f"fold {fold} out of range for {len(subjects)} "
                             f"subjects")
        held_out_subject = subjects[fold]
    held_out_subject = str(held_out_subject)
    if held_out_subject not in subjects:
        raise ValueError(f"held_out_subject {held_out_subject!r} not in "
                         f"records")
    source_subjects = [s for s in subjects if s != held_out_subject]
    test_indices = [i for i, r in enumerate(inst)
                    if r["subject"] == held_out_subject]
    source_indices = [i for i, r in enumerate(inst)
                      if r["subject"] != held_out_subject]
    source_groups = [inst[i]["split_group"] for i in source_indices]
    tr_groups, va_groups, ginfo = _assign_groups(
        source_groups, val_fraction=val_fraction, seed=seed)
    tr_set, va_set = set(tr_groups), set(va_groups)
    train_indices = [i for i in source_indices
                     if inst[i]["split_group"] in tr_set]
    val_indices = [i for i in source_indices
                   if inst[i]["split_group"] in va_set]
    # task labels
    actions = [r["action"] for r in inst]
    if class_names is None:
        uniq = sorted({str(a) for a in actions if a is not None})
        class_names = uniq
    else:
        class_names = [str(c) for c in class_names]
    class_to_index = {c: i for i, c in enumerate(class_names)}
    labels = []
    for i, r in enumerate(inst):
        a = str(r["action"])
        if a in class_to_index:
            labels.append(class_to_index[a])
        elif isinstance(r["provided_label"], (int, np.integer)) and \
                0 <= int(r["provided_label"]) < len(class_names):
            labels.append(int(r["provided_label"]))
        else:
            raise ValueError(f"instance {r['instance_id']}: action {a!r} "
                             f"not in class_names")
    splits = {
        "train": _split_meta(inst, train_indices, labels, None),
        "val": _split_meta(inst, val_indices, labels, None),
        "test": _split_meta(inst, test_indices, labels, None),
    }
    n_train_classes = len({labels[i] for i in train_indices})
    n_test_classes = len({labels[i] for i in test_indices})
    status, reasons = _protocol_status(
        train_indices, val_indices, test_indices,
        n_train_classes, n_test_classes)
    prot = {
        "schema": "tactile_stage2_protocol/v1",
        "protocol": "task_loso",
        "target": task_name,
        "split_unit": "subject_loso_cross_person",
        "held_out_subject": held_out_subject,
        "held_out_identity": {"type": "subject",
                              "subject": held_out_subject},
        "source_subjects": source_subjects,
        "subjects": subjects,
        "fold": int(fold) if fold is not None else None,
        "instances": inst,
        "classes": class_names,
        "class_to_index": class_to_index,
        "label_by_instance_id": {inst[i]["instance_id"]: int(labels[i])
                                 for i in range(len(inst))},
        "splits": splits,
        "status": status,
        "insufficient_reasons": reasons,
        "grouping_info": ginfo,
        "protocol_isolation": {
            "test_subject_excluded_from_train_val": bool(
                not (set(splits["test"]["subjects"]) &
                     (set(splits["train"]["subjects"]) |
                      set(splits["val"]["subjects"])))),
            "test_subject_disjoint_from_source_subjects": bool(
                held_out_subject not in source_subjects),
        },
    }
    return prot


def build_task_protocol_from_split_spec(split_spec, fold=0, class_names=None,
                                        task_name="Y"):
    """Build task protocol from an existing complete-sequence split spec."""
    folds = split_spec.get("folds", [])
    fold_spec = next((f for f in folds if int(f["fold"]) == int(fold)), None)
    if fold_spec is None:
        raise ValueError(f"fold {fold} not found in split spec")
    inst_raw = split_spec.get("instances", [])
    inst = _normalize_records(inst_raw)
    # instance order matches cache/split global_index; split indices index
    # into spec instances list.
    tr = [int(i) for i in fold_spec["train_indices"]]
    va = [int(i) for i in fold_spec["val_indices"]]
    te = [int(i) for i in fold_spec["test_indices"]]
    held = (fold_spec.get("held_out_identity") or {}).get("subject")
    # Strictly reject split specs that leak the held-out subject or overlap
    # split sides; do not merely record a boolean flag.
    tr_set, va_set, te_set = set(tr), set(va), set(te)
    if (tr_set & va_set) or (tr_set & te_set) or (va_set & te_set):
        raise ValueError(
            f"split spec fold {fold} has overlapping train/val/test indices")
    held_subject_set = None if held is None else {str(held)}
    tr_subj = {str(inst[i]["subject"]) for i in tr}
    va_subj = {str(inst[i]["subject"]) for i in va}
    te_subj = {str(inst[i]["subject"]) for i in te}
    if held_subject_set is not None:
        if (held_subject_set & (tr_subj | va_subj)):
            raise ValueError(
                f"split spec fold {fold} leaks held-out subject {held!r} "
                f"into source train/val")
        if not te_subj <= held_subject_set:
            raise ValueError(
                f"split spec fold {fold} test subjects {sorted(te_subj)!r} "
                f"are not limited to held-out subject {held!r}")
    elif tr_subj & te_subj or va_subj & te_subj:
        raise ValueError(
            f"split spec fold {fold} has subject leakage across test split")
    if class_names is None:
        uniq = sorted({str(r["action"]) for r in inst if r["action"] is not None})
        class_names = uniq
    c2i = {str(c): i for i, c in enumerate(class_names)}
    labels = []
    for r in inst:
        c = str(r["action"])
        if c in c2i:
            labels.append(c2i[c])
        elif isinstance(r["provided_label"], (int, np.integer)):
            labels.append(int(r["provided_label"]))
        else:
            raise ValueError(f"cannot map class {c!r}")
    splits = {
        "train": _split_meta(inst, tr, labels, None),
        "val": _split_meta(inst, va, labels, None),
        "test": _split_meta(inst, te, labels, None),
    }
    status, reasons = _protocol_status(
        tr, va, te,
        len({labels[i] for i in tr}), len({labels[i] for i in te}))
    return {
        "schema": "tactile_stage2_protocol/v1",
        "protocol": "task_loso",
        "target": task_name,
        "split_unit": "subject_loso_cross_person",
        "held_out_subject": None if held is None else str(held),
        "held_out_identity": fold_spec.get("held_out_identity"),
        "source_subjects": sorted(
            {inst[i]["subject"] for i in tr + va}, key=_subject_sort_key),
        "subjects": sorted({r["subject"] for r in inst},
                           key=_subject_sort_key),
        "fold": int(fold),
        "task_id": split_spec.get("task_id"),
        "split_hash": split_spec.get("split_hash"),
        "instances": inst,
        "classes": class_names,
        "class_to_index": c2i,
        "label_by_instance_id": {inst[i]["instance_id"]: int(labels[i])
                                 for i in range(len(inst))},
        "splits": splits,
        "status": status,
        "insufficient_reasons": reasons,
        "protocol_isolation": {
            "test_subject_excluded_from_train_val": bool(
                not (set(splits["test"]["subjects"]) &
                     (set(splits["train"]["subjects"]) |
                      set(splits["val"]["subjects"])))),
        },
    }


def build_identity_protocol(records, *, held_out_subject=None,
                            outer_source_subjects=None, per_action=True,
                            val_fraction=None, seed=0,
                            min_recordings_per_split=None,
                            action_key="action"):
    """Build identity S cross-recording protocol within outer source domain.

    Complete independent recordings (``recording_id``) of the same subject
    are split into train/val/test, preferentially within the same action.
    No recording is split across sides.

    Protocol-doc boundary: the design doc fixes the principle (same-subject
    independent recordings, train/val/test, no same-recording slicing,
    record insufficient support) but does NOT specify a numeric threshold or
    split ratio.  By default this implementation therefore imposes no extra
    numeric threshold: a stratum is insufficient only when three nonempty
    recording-disjoint splits cannot be formed (which structurally needs at
    least 3 independent recordings), and allocates deterministically one
    recording to validation, one to test, and the remainder to training.
    These allocation details are recorded as implementation conventions, not
    protocol decisions.  ``val_fraction``/``min_recordings_per_split`` may be
    supplied explicitly by a caller if desired and are then recorded as
    caller-specified conventions.
    """
    inst = _normalize_records(records)
    if not inst:
        raise ValueError("records empty")
    all_subjects = sorted({r["subject"] for r in inst},
                          key=_subject_sort_key)
    if outer_source_subjects is None:
        if held_out_subject is None:
            outer_source_subjects = list(all_subjects)
        else:
            outer_source_subjects = [s for s in all_subjects
                                     if s != str(held_out_subject)]
    else:
        outer_source_subjects = [str(s) for s in outer_source_subjects]
    if held_out_subject is not None:
        held_out_subject = str(held_out_subject)
        if held_out_subject in outer_source_subjects:
            raise ValueError("outer held-out subject leaked into identity "
                             "source subjects")
    source_set = set(outer_source_subjects)
    if min_recordings_per_split is None:
        min_rec = 1  # structural minimum: nonempty train/val/test
    else:
        min_rec = int(min_recordings_per_split)
        if min_rec < 1:
            raise ValueError("min_recordings_per_split must be >=1")
    needed = 3 * min_rec
    if val_fraction is not None:
        val_fraction = float(val_fraction)
        if not (0.0 < val_fraction < 1.0):
            raise ValueError("val_fraction must be in (0,1)")

    actions = sorted({r["action"] for r in inst if r["action"] is not None})
    strata = []
    split_indices = {"train": [], "val": [], "test": []}
    strata_support_rows = []
    # group instances per subject/action
    for subj in sorted(outer_source_subjects, key=_subject_sort_key):
        subj_indices = [i for i, r in enumerate(inst)
                        if r["subject"] == subj and r["subject"] in source_set]
        if not subj_indices:
            continue
        groups = actions if per_action else ["__all__"]
        for act in groups:
            if per_action:
                inds = [i for i in subj_indices if inst[i]["action"] == act]
            else:
                inds = list(subj_indices)
            if not inds:
                continue
            # group by recording_id; missing recording_id cannot form
            # independent recording split
            rec_to_idx = OrderedDict()
            n_missing_rec = 0
            for i in inds:
                rid = inst[i]["recording_id"]
                if rid is None:
                    n_missing_rec += 1
                    continue
                rec_to_idx.setdefault(rid, []).append(i)
            # if same recording_id appears in multiple actions, it is still
            # one independent recording unit; handled per stratum as grouped
            rec_ids = sorted(rec_to_idx.keys())
            row = {
                "subject": subj,
                "action": act if per_action else "__all__",
                "per_action": bool(per_action),
                "action_key": action_key,
                "n_instances": len(inds),
                "n_recordings": len(rec_ids),
                "recording_ids": rec_ids,
                "n_instances_missing_recording_id": n_missing_rec,
                "min_recordings_per_split": min_rec,
                "required_independent_recordings": needed,
            }
            if n_missing_rec > 0 and len(rec_ids) == 0:
                row.update({
                    "status": "insufficient_independent_recordings",
                    "reason": "missing_recording_id",
                    "evaluable": False,
                })
                strata_support_rows.append(row)
                continue
            if len(rec_ids) < needed:
                row.update({
                    "status": "insufficient_independent_recordings",
                    "reason": "fewer_than_required_independent_recordings",
                    "evaluable": False,
                    "n_missing_independent_recordings":
                        needed - len(rec_ids),
                })
                strata_support_rows.append(row)
                continue
            # deterministic whole-recording allocation with minimum counts
            stable = int(hashlib.sha256(
                f"{subj}|{act}".encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.RandomState(int(seed) + (stable % 100000))
            perm = [rec_ids[j] for j in rng.permutation(len(rec_ids))]
            n = len(perm)
            if val_fraction is None:
                # Minimal deterministic allocation (implementation convention,
                # not a protocol-mandated threshold/ratio).
                n_val = min_rec
                n_test = min_rec
                n_train = n - n_val - n_test
            else:
                n_val = max(min_rec, int(round(val_fraction * n)))
                n_test = max(min_rec, int(round(val_fraction * n)))
                while n_val + n_test > n - min_rec:
                    if n_val > min_rec:
                        n_val -= 1
                    elif n_test > min_rec:
                        n_test -= 1
                    else:
                        break
                n_train = n - n_val - n_test
            if n_train < min_rec or n_val < min_rec or n_test < min_rec:
                row.update({
                    "status": "insufficient_independent_recordings",
                    "reason": "allocation_cannot_meet_min_per_split",
                    "evaluable": False,
                })
                strata_support_rows.append(row)
                continue
            rec_assignment = {
                "train": sorted(perm[:n_train]),
                "val": sorted(perm[n_train:n_train + n_val]),
                "test": sorted(perm[n_train + n_val:]),
            }
            stratum_split_ids = {"train": [], "val": [], "test": []}
            for side in ("train", "val", "test"):
                for rid in rec_assignment[side]:
                    stratum_split_ids[side].extend(rec_to_idx[rid])
                split_indices[side].extend(stratum_split_ids[side])
            row.update({
                "status": "sufficient",
                "reason": None,
                "evaluable": True,
                "splits": {
                    side: {
                        "recording_ids": rec_assignment[side],
                        "instance_ids": [
                            inst[i]["instance_id"]
                            for i in stratum_split_ids[side]],
                        "n_recordings": len(rec_assignment[side]),
                        "n_instances": len(stratum_split_ids[side]),
                    } for side in ("train", "val", "test")},
                "recording_disjoint_across_splits": bool(
                    not (set(rec_assignment["train"]) &
                         set(rec_assignment["val"])) and
                    not (set(rec_assignment["train"]) &
                         set(rec_assignment["test"])) and
                    not (set(rec_assignment["val"]) &
                         set(rec_assignment["test"]))),
            })
            strata.append(row)
            strata_support_rows.append(row)

    # deduplicate? recording assignments per stratum could conflict globally
    # if same recording_id is reused across actions of same subject.  Detect
    # and mark conflict rather than leaking.
    conflict_recordings = []
    rec_sides = {}
    for row in strata:
        for side in ("train", "val", "test"):
            for rid in row["splits"][side]["recording_ids"]:
                key = (row["subject"], rid)
                rec_sides.setdefault(key, set()).add(side)
    for key, sides in rec_sides.items():
        if len(sides) > 1:
            conflict_recordings.append({"subject": key[0],
                                        "recording_id": key[1],
                                        "sides": sorted(sides)})
    if conflict_recordings:
        # do not silently leak: drop all affected strata from evaluation
        affected = {(c["subject"], c["recording_id"])
                    for c in conflict_recordings}
        for row in strata_support_rows:
            if row.get("status") != "sufficient":
                continue
            bad = False
            for side in ("train", "val", "test"):
                for rid in row["splits"][side]["recording_ids"]:
                    if (row["subject"], rid) in affected:
                        bad = True
            if bad:
                row["status"] = "insufficient_independent_recordings"
                row["reason"] = "recording_id_reused_across_splits_actions"
                row["evaluable"] = False
        split_indices = {"train": [], "val": [], "test": []}
        strata = [row for row in strata_support_rows
                  if row.get("status") == "sufficient"]
        # rebuild split indices from evaluable strata by matching instance ids
        id_to_idx = {r["instance_id"]: i for i, r in enumerate(inst)}
        split_indices = {"train": [], "val": [], "test": []}
        for row in strata:
            for side in ("train", "val", "test"):
                split_indices[side].extend(
                    [id_to_idx[x] for x in row["splits"][side]["instance_ids"]])

    # subject labels: only subjects with sufficient strata are candidate
    # evaluated identities; require presence in both train and test and in
    # train identity set.
    subject_label_names = sorted(
        {row["subject"] for row in strata}, key=_subject_sort_key)
    id_class_to_index = {s: i for i, s in enumerate(subject_label_names)}
    labels = [id_class_to_index.get(inst[i]["subject"], -1)
              for i in range(len(inst))]
    train_subjects = {inst[i]["subject"] for i in split_indices["train"]}
    test_subjects = {inst[i]["subject"] for i in split_indices["test"]}
    evaluated_subjects = sorted(
        {s for s in subject_label_names
         if s in train_subjects and s in test_subjects},
        key=_subject_sort_key)
    # remove instances of subjects not evaluated (should be only if no test
    # or no train, e.g. stratum excluded due conflict)
    for side in ("train", "val", "test"):
        split_indices[side] = [
            i for i in split_indices[side]
            if inst[i]["subject"] in evaluated_subjects]
    # remap classes to evaluated subjects only; keep evaluated label list
    eval_class_to_index = {s: i for i, s in enumerate(evaluated_subjects)}
    eval_labels = [eval_class_to_index.get(inst[i]["subject"], -1)
                   for i in range(len(inst))]
    splits = {
        side: _split_meta(inst, split_indices[side], eval_labels, None)
        for side in ("train", "val", "test")
    }
    # recompute strata split ids limited to evaluated subjects (record as-is
    # plus note excluded)
    reasons = []
    status = "sufficient"
    if not strata:
        status = "insufficient_data"
        reasons.append("no_sufficient_subject_action_strata")
    elif len(evaluated_subjects) < 2:
        status = "insufficient_data"
        reasons.append("fewer_than_two_evaluated_identities")
    for side in ("train", "val", "test"):
        if len(split_indices[side]) == 0:
            if "empty_%s_split" % side not in reasons:
                reasons.append("empty_%s_split" % side)
    if reasons:
        status = "insufficient_data"
    n_insufficient_rows = int(sum(
        1 for row in strata_support_rows
        if row.get("status") != "sufficient"))
    return {
        "schema": "tactile_stage2_protocol/v1",
        "protocol": "identity_cross_recording",
        "target": "S",
        "split_unit": "same_subject_independent_recordings_within_source_domain",
        "held_out_subject": held_out_subject,
        "outer_source_subjects": sorted(outer_source_subjects,
                                        key=_subject_sort_key),
        "evaluated_identities": evaluated_subjects,
        "per_action": bool(per_action),
        "min_recordings_per_split": min_rec,
        "val_fraction_requested": val_fraction,
        "protocol_numeric_threshold": None,
        "threshold_source": (
            "none_structural_minimum" if min_recordings_per_split is None
            else "caller_specified_implementation_registration"),
        "split_allocation_convention": (
            "minimal_deterministic_one_val_one_test_remaining_train"
            if val_fraction is None else
            "caller_specified_val_fraction_implementation_registration"),
        "sufficiency_threshold_note": (
            "No numeric threshold/ratio is specified by the design doc. "
            "Structural minimum for three nonempty recording-disjoint "
            "splits is one independent recording per train/val/test "
            "(>=3 recordings per subject x action); implementation records "
            "this and its deterministic allocation as conventions, not "
            "protocol decisions."),
        "instances": inst,
        "classes": evaluated_subjects,
        "class_to_index": eval_class_to_index,
        "label_by_instance_id": {
            inst[i]["instance_id"]: int(eval_labels[i])
            for i in range(len(inst)) if eval_labels[i] >= 0},
        "splits": splits,
        "status": status,
        "insufficient_reasons": reasons,
        "support": {
            "strata": strata_support_rows,
            "n_strata_total": len(strata_support_rows),
            "n_strata_sufficient": len(strata),
            "n_strata_insufficient": n_insufficient_rows,
            "insufficient_rows": [
                row for row in strata_support_rows
                if row.get("status") != "sufficient"],
            "no_same_recording_train_test_split": True,
            "recording_conflicts": conflict_recordings,
        },
        "protocol_isolation": {
            "outer_held_out_subject_excluded": bool(
                held_out_subject is None or
                held_out_subject not in set(split_indices_flat(
                    splits))),
        },
    }


def split_indices_flat(splits):
    for side in ("train", "val", "test"):
        for s in splits.get(side, {}).get("subjects", []):
            yield s


def action_onehot_features(instances, class_names):
    """Fixed action one-hot feature vectors keyed by instance_id.

    Used only as an input feature for identity-task confounding controls
    (action-only vs (Y, X)); never as an identity target label.
    """
    names = [str(c) for c in class_names]
    idx = {c: i for i, c in enumerate(names)}
    out = {}
    for r in instances:
        iid = str(r["instance_id"])
        act = r.get("action", r.get("class_name"))
        vec = np.zeros(len(names), dtype=np.float32)
        if act is not None and str(act) in idx:
            vec[idx[str(act)]] = 1.0
        out[iid] = vec
    return {
        "features_by_instance_id": out,
        "class_names": names,
        "dim": len(names),
        "role": "input_feature_for_identity_action_confounding_control",
        "is_identity_target": False,
    }


def summarize_identity_action_support(protocol, action_class_names=None):
    """Report identity x action instance/recording support for a protocol.

    Works on normalized protocol instances; counts are reported per split
    side for each evaluated identity x action cell and per action totals.
    Insufficient per-action strata recorded by the protocol remain explicit
    and are never fabricated.
    """
    inst = {str(r["instance_id"]): r
            for r in protocol.get("instances", [])}
    sides = ("train", "val", "test")
    side_ids = {s: [str(x) for x in
                    protocol.get("splits", {}).get(s, {}).get(
                        "instance_ids", [])] for s in sides}
    identities = list(protocol.get("evaluated_identities", []))
    if not identities and protocol.get("splits", {}).get("test"):
        identities = sorted(set(protocol["splits"]["test"].get(
            "subjects", [])))
    actions = sorted({str(r.get("action"))
                      for r in protocol.get("instances", [])
                      if r.get("action") is not None})
    cells = OrderedDict()
    for subj in identities:
        for act in actions:
            cell = {
                "identity": subj,
                "action": act,
                "sides": {},
                "total_instances": 0,
                "total_recordings": 0,
            }
            all_recs = set()
            for side in sides:
                ids = [iid for iid in side_ids[side]
                       if iid in inst and str(inst[iid]["subject"]) ==
                       str(subj) and str(inst[iid].get("action")) == act]
                recs = sorted({
                    str(inst[iid].get("recording_id"))
                    for iid in ids
                    if inst[iid].get("recording_id") is not None})
                cell["sides"][side] = {
                    "n_instances": len(ids),
                    "n_recordings": len(recs),
                    "recording_ids": recs,
                }
                cell["total_instances"] += len(ids)
                all_recs.update(recs)
            cell["total_recordings"] = len(all_recs)
            cells[f"{subj}::{act}"] = cell
    action_totals = {}
    for act in actions:
        action_totals[act] = {
            side: sum(cell["sides"][side]["n_instances"]
                      for cell in cells.values()
                      if cell["action"] == act)
            for side in sides}
    n_test_cells = sum(1 for cell in cells.values()
                       if cell["sides"]["test"]["n_instances"] > 0)
    return {
        "schema": "identity_action_support/v1",
        "protocol": protocol.get("protocol"),
        "per_action_mode": bool(protocol.get("per_action")),
        "evaluated_identities": identities,
        "actions": actions,
        "action_class_names": (
            [str(c) for c in action_class_names]
            if action_class_names is not None else actions),
        "cells": list(cells.values()),
        "n_cells_total": len(cells),
        "n_cells_with_test": n_test_cells,
        "action_side_instance_totals": action_totals,
        "strata_support": protocol.get("support", {}).get("strata", []),
        "n_strata_sufficient": protocol.get("support", {}).get(
            "n_strata_sufficient"),
        "n_strata_insufficient": protocol.get("support", {}).get(
            "n_strata_insufficient"),
        "insufficient_rows": protocol.get("support", {}).get(
            "insufficient_rows", []),
    }


def validate_protocol_isolation(task_protocol, identity_protocol):
    """Validate task/identity protocol isolation and leak freedom."""
    errors = []
    checks = {}
    held = task_protocol.get("held_out_subject")
    t_splits = task_protocol.get("splits", {})
    t_train = set(t_splits.get("train", {}).get("instance_ids", []))
    t_val = set(t_splits.get("val", {}).get("instance_ids", []))
    t_test = set(t_splits.get("test", {}).get("instance_ids", []))
    t_train_sub = set(t_splits.get("train", {}).get("subjects", []))
    t_val_sub = set(t_splits.get("val", {}).get("subjects", []))
    t_test_sub = set(t_splits.get("test", {}).get("subjects", []))
    task_checks = {
        "split_instance_disjoint": bool(
            not (t_train & t_val) and not (t_train & t_test) and
            not (t_val & t_test)),
        "held_out_subject_not_in_task_train_val": bool(
            held is None or held not in (t_train_sub | t_val_sub)),
        "task_test_subjects_only_held_out": bool(
            held is None or t_test_sub <= {held}),
        "task_train_val_subjects_exclude_held_out": bool(
            held is None or held not in (t_train_sub | t_val_sub)),
    }
    checks["task_protocol"] = task_checks
    for k, v in task_checks.items():
        if not v:
            errors.append(f"task_protocol: {k} failed")

    i_splits = identity_protocol.get("splits", {})
    i_train = set(i_splits.get("train", {}).get("instance_ids", []))
    i_val = set(i_splits.get("val", {}).get("instance_ids", []))
    i_test = set(i_splits.get("test", {}).get("instance_ids", []))
    i_train_sub = set(i_splits.get("train", {}).get("subjects", []))
    i_test_sub = set(i_splits.get("test", {}).get("subjects", []))
    # recording-level disjointness and no recording sliced
    inst_by_id = {r["instance_id"]: r
                  for r in identity_protocol.get("instances", [])}
    rec_side = {}
    for side, ids in (("train", i_train), ("val", i_val),
                      ("test", i_test)):
        for iid in ids:
            rid = inst_by_id.get(iid, {}).get("recording_id")
            if rid is None:
                continue
            rec_side.setdefault((inst_by_id[iid]["subject"], rid),
                                set()).add(side)
    rec_leaks = [{"subject": k[0], "recording_id": k[1],
                  "sides": sorted(v)} for k, v in rec_side.items()
                 if len(v) > 1]
    identity_checks = {
        "split_instance_disjoint": bool(
            not (i_train & i_val) and not (i_train & i_test) and
            not (i_val & i_test)),
        "evaluated_test_identities_present_in_train": bool(
            i_test_sub <= i_train_sub),
        "no_recording_sliced_across_splits": len(rec_leaks) == 0,
        "recording_id_present_for_all_evaluated_instances": bool(
            all(inst_by_id[i].get("recording_id") is not None
                for i in (i_train | i_val | i_test))),
        "outer_held_out_subject_excluded_from_identity":
            bool(held is None or held not in
                 {inst_by_id[i]["subject"]
                  for i in (i_train | i_val | i_test)}),
        "identity_evaluated_subjects_exclude_outer_held_out": bool(
            held is None or held not in
            set(identity_protocol.get("evaluated_identities", []))),
    }
    checks["identity_protocol"] = identity_checks
    for k, v in identity_checks.items():
        if not v:
            errors.append(f"identity_protocol: {k} failed")
    # cross-protocol: task held-out subject may not appear in identity
    # protocol at all (identity uses outer source domain excluding it)
    cross_checks = {
        "identity_uses_no_task_held_out_subject_instances": bool(
            held is None or not any(
                inst_by_id.get(i, {}).get("subject") == held
                for i in (i_train | i_val | i_test))),
        "both_protocols_use_separate_split_assignments": bool(
            task_protocol.get("split_unit") !=
            identity_protocol.get("split_unit")),
    }
    checks["cross_protocol"] = cross_checks
    for k, v in cross_checks.items():
        if not v:
            errors.append(f"cross_protocol: {k} failed")
    return {"valid": len(errors) == 0, "errors": errors, "checks": checks,
            "recording_leaks": rec_leaks}


# ---------------------------------------------------------------------------
# Common support intersection
# ---------------------------------------------------------------------------
def _normalize_evaluability_item(v):
    if isinstance(v, tuple):
        ok = bool(v[0])
        reason = v[1] if len(v) > 1 else None
        return ok, reason
    if isinstance(v, dict):
        ok = bool(v.get("evaluable", v.get("usable",
                                           v.get("available", False))))
        reason = v.get("reason")
        return ok, reason
    return bool(v), None


def _normalize_evaluability(x):
    if x is None:
        return None, {}
    reasons = {}
    ids = set()
    if isinstance(x, dict):
        for iid, v in x.items():
            ok, rsn = _normalize_evaluability_item(v)
            if ok:
                ids.add(str(iid))
            elif rsn:
                reasons[str(iid)] = str(rsn)
        return ids, reasons
    for item in x:
        if isinstance(item, str):
            ids.add(item)
        elif isinstance(item, dict) and "instance_id" in item:
            iid = str(item["instance_id"])
            ok, rsn = _normalize_evaluability_item(item)
            if ok:
                ids.add(iid)
            elif rsn:
                reasons[iid] = str(rsn)
        else:
            ids.add(str(item))
    return ids, reasons


def build_common_support(protocol, evaluability, *,
                         branches=("X", "theta", "R", "joint"),
                         sides=("train", "val", "test")):
    """Intersect evaluable instance support across branches per protocol side.

    ``evaluability`` maps branch -> set/list of evaluable instance ids or
    dict id -> bool/(bool, reason)/dict.  Common support is computed per side
    and must be used for retraining all branches on the same instances.
    """
    per_branch = {}
    branch_reasons = {}
    for b in branches:
        if b not in evaluability:
            raise KeyError(f"missing evaluability for branch {b!r}")
        ids, rmap = _normalize_evaluability(evaluability[b])
        per_branch[b] = ids
        branch_reasons[b] = rmap
    out = {
        "schema": "tactile_stage2_common_support/v1",
        "protocol": protocol.get("protocol"),
        "target": protocol.get("target"),
        "branches": list(branches),
        "sides": {},
        "original_counts": {},
        "common_counts": {},
        "exclusion_reason_counts": {},
        "per_branch_excluded_ids": {},
        "status": "sufficient",
        "reasons": [],
    }
    all_common = {}
    for side in sides:
        orig_ids = list(protocol.get("splits", {}).get(side, {}).get(
            "instance_ids", []))
        out["original_counts"][side] = len(orig_ids)
        side_branch_counts = {}
        excluded_reasons = {b: Counter() for b in branches}
        excluded_ids = {b: [] for b in branches}
        common = list(orig_ids)
        for b in branches:
            keep = []
            for iid in common:
                ok = iid in per_branch[b]
                if ok:
                    keep.append(iid)
                else:
                    rsn = branch_reasons[b].get(iid, "not_evaluable")
                    excluded_reasons[b][rsn] += 1
                    excluded_ids[b].append({"instance_id": iid,
                                            "reason": rsn})
            side_branch_counts[b] = len(keep)
            common = keep
        out["sides"][side] = {
            "instance_ids": common,
            "n_common": len(common),
            "original_n": len(orig_ids),
            "branch_common_or_surviving_counts": side_branch_counts,
            "per_branch_excluded_reason_counts": {
                b: dict(c) for b, c in excluded_reasons.items()},
            "per_branch_excluded_ids": excluded_ids,
        }
        out["common_counts"][side] = len(common)
        out["exclusion_reason_counts"][side] = {
            b: dict(c) for b, c in excluded_reasons.items()}
        all_common[side] = common
        if len(common) == 0:
            out["status"] = "insufficient_data"
            out["reasons"].append(f"empty_common_{side}_support")
    out["common_instance_ids"] = all_common
    out["common_counts"] = {
        "train": len(all_common.get("train", [])),
        "val": len(all_common.get("val", [])),
        "test": len(all_common.get("test", [])),
    }
    if out["status"] == "insufficient_data":
        # clear reasons deduplicate
        out["reasons"] = sorted(set(out["reasons"]))
    return out


# ---------------------------------------------------------------------------
# Readout metrics / probes
# ---------------------------------------------------------------------------
def classification_metrics_full(y_true, probs, class_names, prior=None,
                                prior_pred=None):
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return {"n_instances": 0, "ce": None, "accuracy": None,
                "macro_f1_present_classes": None,
                "n_classes_total": len(class_names), "n_classes_present": 0,
                "class_coverage_fraction": None,
                "missing_reference_classes": [],
                "present_reference_classes": []}
    pred = p.argmax(axis=1)
    true_p = np.clip(p[np.arange(n), y], 1e-12, 1.0)
    ce = float(np.mean(-np.log(true_p)))
    acc = float(np.mean(pred == y))
    present = sorted(set(int(x) for x in y.tolist()))
    f1s = []
    for c in present:
        tp = int(np.sum((pred == c) & (y == c)))
        fp = int(np.sum((pred == c) & (y != c)))
        fn = int(np.sum((pred != c) & (y == c)))
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    out = {
        "n_instances": n,
        "ce": ce,
        "accuracy": acc,
        "macro_f1_present_classes": float(np.mean(f1s)) if f1s else None,
        "n_classes_total": len(class_names),
        "n_classes_present": len(present),
        "class_coverage_fraction": float(len(present) /
                                         max(len(class_names), 1)),
        "present_reference_classes": [str(class_names[c]) for c in present
                                      if 0 <= c < len(class_names)],
        "missing_reference_classes": [
            str(class_names[c]) for c in range(len(class_names))
            if c not in present],
    }
    if prior is not None:
        pr = np.asarray(prior, dtype=np.float64)
        pr = pr / max(float(pr.sum()), 1e-12)
        if prior_pred is None:
            prior_pred = int(np.argmax(pr))
        p_true = np.clip(pr[y], 1e-12, 1.0)
        prior_ce = float(np.mean(-np.log(p_true)))
        pp = np.full(n, int(prior_pred), dtype=np.int64)
        pm = classification_metrics_full(y, np.eye(len(class_names))[pp],
                                         class_names, prior=None)
        out.update({
            "no_input_prior_ce": prior_ce,
            "no_input_prior_accuracy": float(np.mean(pp == y)),
            "no_input_prior_macro_f1_present_classes":
                pm["macro_f1_present_classes"],
            "no_input_prior_class_coverage_fraction":
                pm["class_coverage_fraction"],
            "no_input_prior_source": "source_train_labels",
        })
    return out


def regression_metrics(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.float64).reshape(-1)
    p = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("regression metric length mismatch")
    n = int(len(y))
    if n == 0:
        return {"n_instances": 0, "mse": None, "mae": None, "r2": None,
                "r2_status": "empty"}
    err = p - y
    mse = float(np.mean(err * err))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        r2 = None
        r2_status = "constant_target_undefined_r2"
    else:
        r2 = float(1.0 - ss_res / ss_tot)
        r2_status = "defined"
    return {"n_instances": n, "mse": mse, "mae": mae, "r2": r2,
            "r2_status": r2_status,
            "ss_res": ss_res, "ss_tot": ss_tot,
            "constant_target": bool(ss_tot <= 0)}


def _softmax(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)).astype(
        np.float32)


def _fit_readout_classification(Z_train, y_train, Z_val, y_val, Z_test,
                                y_test, class_names, config=None,
                                device="cpu", seed=0, arch="linear"):
    from domainbed import tactile_sequence_component_eval as EV
    cfg = dict(config or {})
    res = EV.fit_readout(
        Z_train, y_train, Z_val, y_val, Z_test, y_test, class_names,
        config=cfg, device=device, seed=seed, arch=arch)
    metrics_test = res["metrics"]["outer_test"]
    return {
        "summary": res["summary"],
        "metrics": res["metrics"],
        "metrics_test": metrics_test,
        "prior": res["prior"].tolist() if hasattr(res["prior"], "tolist")
        else list(res["prior"]),
        "probs_test": res["probs_test"],
        "pred_test": res["pred_test"],
        "probs_train": res["probs_train"],
        "probs_val": res["probs_val"],
        "pred_train": res["pred_train"],
        "pred_val": res["pred_val"],
        "model_state_dict": res["model_state_dict"],
        "model_config": res["model_config"],
    }


def _fit_readout_regression(Z_train, y_train, Z_val, y_val, Z_test, y_test,
                            config=None, device="cpu", seed=0,
                            arch="linear"):
    import torch
    import torch.nn as nn
    cfg = dict(config or {})
    ztr = np.asarray(Z_train, dtype=np.float64)
    zva = np.asarray(Z_val, dtype=np.float64)
    zte = np.asarray(Z_test, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    yva = np.asarray(y_val, dtype=np.float64).reshape(-1)
    yte = np.asarray(y_test, dtype=np.float64).reshape(-1)
    if ztr.shape[0] == 0:
        raise ValueError("regression readout train empty")
    mu = ztr.mean(axis=0)
    sd = ztr.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    ztr_n = (ztr - mu) / sd
    zva_n = (zva - mu) / sd
    zte_n = (zte - mu) / sd
    mean_y = float(ytr.mean())
    std_y = float(ytr.std())
    if not np.isfinite(std_y) or std_y <= 1e-8:
        std_y = 1.0
    dim = int(ztr.shape[1])
    torch.manual_seed(int(seed))
    if arch == "linear":
        model = nn.Linear(dim, 1)
        steps = int(cfg.get("steps", 300))
        lr = float(cfg.get("lr", 0.05))
        wd = float(cfg.get("weight_decay", 1e-2))
    elif arch == "mlp":
        hidden = max(4, int(cfg.get("mlp_hidden", 16)))
        model = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(inplace=True),
                              nn.Linear(hidden, 1))
        steps = int(cfg.get("mlp_steps", cfg.get("steps", 300)))
        lr = float(cfg.get("mlp_lr", cfg.get("lr", 0.05)))
        wd = float(cfg.get("weight_decay", 1e-2))
    else:
        raise ValueError(f"unknown readout arch {arch!r}")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    xtr = torch.as_tensor(ztr_n, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor((ytr - mean_y) / std_y,
                            dtype=torch.float32, device=device).reshape(-1, 1)
    xva = torch.as_tensor(zva_n, dtype=torch.float32, device=device)
    yva_t = torch.as_tensor((yva - mean_y) / std_y,
                            dtype=torch.float32, device=device).reshape(-1, 1)
    best_val = None
    best_state = None
    best_step = 0
    eval_every = max(1, int(cfg.get("eval_every", 25)))
    for step in range(1, int(steps) + 1):
        model.train()
        opt.zero_grad()
        pred = model(xtr)
        loss = nn.functional.mse_loss(pred, ytr_t)
        loss.backward()
        opt.step()
        if step == int(steps) or step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                vp = model(xva)
                vl = float(nn.functional.mse_loss(vp, yva_t).item())
            if best_val is None or vl < best_val:
                best_val = vl
                best_step = step
                best_state = copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        def _pred(z):
            t = torch.as_tensor(z, dtype=torch.float32, device=device)
            p = model(t).detach().cpu().numpy().reshape(-1)
            return p * std_y + mean_y
        ptr = _pred(ztr_n)
        pva = _pred(zva_n)
        pte = _pred(zte_n)
    prior = np.full(len(yte), mean_y, dtype=np.float64)
    return {
        "arch": arch,
        "config": cfg,
        "standardization": {"mean": mu.tolist(), "std": sd.tolist(),
                            "fitted_on": "protocol_train_only"},
        "best_step": best_step,
        "best_val_loss": best_val,
        "train_pred": ptr, "val_pred": pva, "test_pred": pte,
        "metrics": {
            "train": regression_metrics(ytr, ptr),
            "val": regression_metrics(yva, pva),
            "outer_test": regression_metrics(yte, pte),
            "test": regression_metrics(yte, pte),
        },
        "no_input_benchmark": {
            "prediction": "protocol_train_mean",
            "train_mean": mean_y,
            "test_metrics": regression_metrics(yte, prior),
        },
        "model_state_dict": {
            k: v.detach().cpu().clone()
            for k, v in model.state_dict().items()},
        "model_config": {
            "arch": arch,
            "embedding_dim": int(dim),
            "n_classes": None,
            "hidden": (max(4, int(cfg.get("mlp_hidden", 16)))
                       if arch == "mlp" else None),
            "output_dim": 1,
            "readout_target_kind": "regression",
        },
    }


def _branch_shape(items):
    arr = items[0][0]
    return tuple(np.asarray(arr).shape)


def _fit_aux_classification_readouts(Z, y, aux, class_names, ro_cfg,
                                     device, seed):
    """Action-only and (Y, X) joint readouts on identical splits.

    ``aux`` is a feature matrix (e.g. one-hot action) allowed as an input for
    identity-control comparisons only; it is never the identity target label.
    Encoders are already frozen and never see aux features or labels.
    """
    sides = ("train", "val", "test")
    aux_mat = {s: np.asarray(aux[s], dtype=np.float64) for s in sides}
    for s in sides:
        if aux_mat[s].ndim != 2 or aux_mat[s].shape[0] != len(y[s]):
            raise ValueError(f"aux feature shape mismatch on {s}: "
                             f"{aux_mat[s].shape} vs n={len(y[s])}")
    dims = {aux_mat[s].shape[1] for s in sides}
    if len(dims) != 1:
        raise ValueError(f"aux feature dims differ across sides: {dims}")
    def _norm(lin_res, collect):
        probs = lin_res["probs_test"]
        ytr = y["train"]
        counts = np.bincount(ytr, minlength=len(class_names)).astype(float)
        prior = counts / max(counts.sum(), 1.0)
        prior_pred = int(np.argmax(prior))
        met = classification_metrics_full(
            y["test"], probs, class_names, prior=prior,
            prior_pred=prior_pred)
        if collect:
            collect["model_state_dict"] = lin_res["model_state_dict"]
            collect["model_config"] = lin_res["model_config"]
            collect["probs_test"] = lin_res["probs_test"]
            collect["pred_test"] = lin_res["pred_test"]
        return {
            "metrics": lin_res["metrics"],
            "metrics_test_normalized": met,
            "metrics_val": {
                "ce": lin_res["metrics"]["val"].get("ce"),
                "accuracy": lin_res["metrics"]["val"].get("accuracy"),
                "macro_f1_present_classes":
                    lin_res["metrics"]["val"].get(
                        "macro_f1_present_classes"),
            },
            "summary": lin_res["summary"],
            "U_Q_action_or_model_loss_only": (
                None if met.get("no_input_prior_ce") is None or
                met.get("ce") is None else float(
                    met["no_input_prior_ce"] - met["ce"])),
        }
    zxy = {s: np.concatenate([np.asarray(Z[s], dtype=np.float64),
                              aux_mat[s]], axis=1)
           for s in sides}
    out = {}
    artifacts = {}
    for name, feat in (("action_only", aux_mat), ("joint_XY", zxy)):
        lin = _fit_readout_classification(
            feat["train"], y["train"], feat["val"], y["val"],
            feat["test"], y["test"], class_names, config=ro_cfg,
            device=device, seed=seed, arch="linear")
        lin_art = {}
        lin_summary = _norm(lin, lin_art)
        mlp = None
        mlp_art = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_classification(
                feat["train"], y["train"], feat["val"], y["val"],
                feat["test"], y["test"], class_names, config=ro_cfg,
                device=device, seed=seed, arch="mlp")
            mlp_art = {}
            mlp_summary = _norm(mlp, mlp_art)
        else:
            mlp_summary = None
        out[name] = {"linear": lin_summary, "mlp": mlp_summary}
        artifacts[name] = {"linear": lin_art, "mlp": mlp_art}
    out["aux_feature_dim"] = int(next(iter(dims)))
    out["branch_embedding_dim"] = int(np.asarray(Z["train"]).shape[1])
    out["joint_embedding_dim"] = int(
        np.asarray(Z["train"]).shape[1] + next(iter(dims)))
    out["capacity_training_control"] = {
        "same_splits_instances": True,
        "same_encoder_frozen": True,
        "same_readout_architecture_steps_lr_weight_decay_seed": True,
        "action_only_input_dim": int(next(iter(dims))),
        "joint_XY_input_dim": int(
            np.asarray(Z["train"]).shape[1] + next(iter(dims))),
        "branch_only_embedding_dim": int(np.asarray(Z["train"]).shape[1]),
        "note": "action_only and (Y,X) add input dimension relative to X-only; "
                "capacity difference recorded, not hidden",
    }
    out["labels_isolated_from_encoders"] = True
    return out, artifacts


def _fit_aux_regression_readouts(Z, y, aux, ro_cfg, device, seed):
    sides = ("train", "val", "test")
    aux_mat = {s: np.asarray(aux[s], dtype=np.float64) for s in sides}
    zxy = {s: np.concatenate([np.asarray(Z[s], dtype=np.float64),
                              aux_mat[s]], axis=1)
           for s in sides}
    out = {}
    artifacts = {}
    for name, feat in (("action_only", aux_mat), ("joint_XY", zxy)):
        lin = _fit_readout_regression(
            feat["train"], y["train"], feat["val"], y["val"],
            feat["test"], y["test"], config=ro_cfg, device=device,
            seed=seed, arch="linear")
        mlp = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_regression(
                feat["train"], y["train"], feat["val"], y["val"],
                feat["test"], y["test"], config=ro_cfg,
                device=device, seed=seed, arch="mlp")
        def _strip(d):
            return {
                "metrics": {k: v for k, v in d["metrics"].items()},
                "no_input_benchmark": {
                    k: v for k, v in d["no_input_benchmark"].items()},
                "best_step": d.get("best_step"),
                "best_val_loss": d.get("best_val_loss"),
                "standardization": d.get("standardization"),
            }
        def _art(d):
            return {
                "model_state_dict": d["model_state_dict"],
                "model_config": d["model_config"],
                "train_pred": np.asarray(d["train_pred"]).tolist(),
                "val_pred": np.asarray(d["val_pred"]).tolist(),
                "test_pred": np.asarray(d["test_pred"]).tolist(),
            }
        out[name] = {
            "linear": _strip(lin),
            "mlp": (_strip(mlp) if mlp is not None else None),
        }
        artifacts[name] = {
            "linear": _art(lin),
            "mlp": (_art(mlp) if mlp is not None else None),
        }
    out["aux_feature_dim"] = int(aux_mat["train"].shape[1])
    out["branch_embedding_dim"] = int(np.asarray(Z["train"]).shape[1])
    out["joint_embedding_dim"] = int(
        np.asarray(Z["train"]).shape[1] + aux_mat["train"].shape[1])
    out["labels_isolated_from_encoders"] = True
    return out, artifacts


def _representation_public_fields(encoder, template_info):
    s = encoder.summary()
    return {
        "representation_version": s.get("representation_version"),
        "encoder_template": s.get("encoder_template"),
        "input_shape": s.get("input_shape"),
        "target_shape": s.get("target_shape"),
        "latent_shape": s.get("latent_shape"),
        "feature_width": s.get("feature_width"),
        "time_axis": s.get("time_axis"),
        "analysis_view": s.get("analysis_view"),
        "model_visible_inputs": s.get("model_visible_inputs"),
        "numerical_preprocess_reference": s.get(
            "numerical_preprocess_reference"),
        "config_hash": s.get("config_hash"),
        "optimizer": s.get("optimizer"),
        "learning_rate": s.get("learning_rate"),
        "weight_decay": s.get("weight_decay"),
        "batch_size": s.get("batch_size"),
        "max_epochs": s.get("max_epochs"),
        "actual_epochs": s.get("actual_epochs"),
        "actual_updates": s.get("actual_updates"),
        "best_epoch": s.get("best_epoch"),
        "selection_metric": s.get("selection_metric"),
        "self_reconstruction_train": s.get("self_reconstruction_train"),
        "self_reconstruction_val": s.get("self_reconstruction_val"),
        "self_reconstruction_test": s.get("self_reconstruction_test"),
        "representation_variance": s.get("representation_variance"),
        "effective_rank": s.get("effective_rank"),
        "fidelity_status": s.get("fidelity_status"),
        "fidelity_reason": s.get("fidelity_reason"),
    }


def _build_template_info(branch_id, input_shape, branch_spec=None,
                         encoder_config=None):
    from domainbed import tactile_sequence_component_encoders as ENC
    spec = dict(branch_spec or {})
    if "template_info" in spec:
        ti = dict(spec["template_info"])
        ti.setdefault("component_id", spec.get("component_id", branch_id))
        ti["input_shape"] = [int(x) for x in input_shape]
        return ti
    if spec.get("template"):
        tpl = str(spec["template"])
        if tpl == "LowDimEncoder":
            spec2 = {"kind": spec.get("kind", "continuous"),
                     "output_config": "low_dim"}
            policy = "static_or_lowdim_no_temporal_expansion"
        elif tpl == "StaticFieldEncoder":
            spec2 = {"kind": spec.get("kind", "continuous"),
                     "output_config": "static_field"}
            policy = "static_or_lowdim_no_temporal_expansion"
        elif tpl in ("SpatioTemporalEncoder", "TimeCurveEncoder"):
            spec2 = {"kind": spec.get("kind", "continuous"),
                     "output_config": "spatiotemporal_field"
                     if tpl == "SpatioTemporalEncoder" else "time_curve"}
            policy = "continuous_fft_resample"
        else:
            raise ValueError(f"unknown encoder template {tpl!r}")
        return ENC.infer_component_encoder_template(
            spec.get("component_id", branch_id), spec2, policy, input_shape)
    out_cfg = spec.get("output_config")
    kind = spec.get("kind", "continuous")
    if out_cfg in ("static_field", "low_dim"):
        policy = "static_or_lowdim_no_temporal_expansion"
        spec2 = {"kind": kind, "output_config": out_cfg}
    elif len(input_shape) == 4:
        policy = "continuous_fft_resample"
        spec2 = {"kind": kind, "output_config": "spatiotemporal_field"}
    elif len(input_shape) >= 2:
        policy = "continuous_fft_resample"
        spec2 = {"kind": kind, "output_config": "time_curve"}
    else:
        policy = "static_or_lowdim_no_temporal_expansion"
        spec2 = {"kind": kind, "output_config": "low_dim"}
    return ENC.infer_component_encoder_template(
        spec.get("component_id", branch_id), spec2, policy, input_shape)


def prepare_branch_items(items_by_id, ids, expected_shape=None):
    """Prepare (arrays, masks, valid_flags, exclusion_reasons) for ids."""
    arrays, masks, evaluable = [], [], {}
    reasons = {}
    shape = expected_shape
    for iid in ids:
        if iid not in items_by_id:
            evaluable[iid] = False
            reasons[iid] = "missing_branch_item"
            continue
        item = items_by_id[iid]
        if item is None:
            evaluable[iid] = False
            reasons[iid] = "missing_branch_item"
            continue
        if isinstance(item, OPS.ObjectResult):
            if item.value is None:
                evaluable[iid] = False
                reasons[iid] = item.reason or f"status:{item.status}"
                continue
            arr = np.asarray(item.value, dtype=np.float64)
            mask = (np.asarray(item.valid, dtype=bool)
                    if item.valid is not None else np.isfinite(arr))
        elif isinstance(item, dict):
            if item.get("array", item.get("value")) is None:
                evaluable[iid] = False
                reasons[iid] = item.get("reason", "missing_array")
                continue
            arr = np.asarray(item.get("array", item.get("value")),
                             dtype=np.float64)
            if item.get("valid") is not None:
                mask = np.asarray(item["valid"], dtype=bool)
            elif item.get("mask") is not None:
                mask = np.asarray(item["mask"], dtype=bool)
            else:
                mask = np.isfinite(arr)
        else:
            arr = np.asarray(item, dtype=np.float64)
            mask = np.isfinite(arr)
        if arr.shape != mask.shape:
            evaluable[iid] = False
            reasons[iid] = "array_mask_shape_mismatch"
            continue
        if not mask.any():
            evaluable[iid] = False
            reasons[iid] = "no_valid_elements"
            continue
        if shape is None:
            shape = tuple(arr.shape)
        if tuple(arr.shape) != tuple(shape):
            evaluable[iid] = False
            reasons[iid] = f"inconsistent_shape:{arr.shape}!={shape}"
            continue
        arrays.append(arr)
        masks.append(mask)
        evaluable[iid] = True
    # sanitize invalid entries for tensor input only (masked out of loss);
    # record explicit note; never claim they are observed zeros.
    clean_arrays = []
    for arr, m in zip(arrays, masks):
        a = np.where(m, arr, 0.0).astype(np.float64)
        if not np.isfinite(a).all():
            a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
        clean_arrays.append(a)
    return {
        "arrays": clean_arrays,
        "masks": masks,
        "evaluable": evaluable,
        "reasons": reasons,
        "shape": shape,
        "invalid_tensor_fill": "zero_for_tensor_input_only; masked out of "
                               "encoder standardization and reconstruction "
                               "loss; invalid entries never counted as "
                               "valid observations",
    }


def evaluate_branch_on_protocol(protocol, branch_items_by_id, *,
                                target_kind="classification",
                                labels_by_id=None, class_names=None,
                                common_ids_by_side=None,
                                branch_spec=None, encoder_config=None,
                                readout_config=None, device="cpu", seed=0,
                                branch_name="branch",
                                return_objects=False,
                                aux_features_by_id=None):
    """Fit frozen self-reconstruction encoder + linear/MLP readout on a
    protocol and evaluate.  Encoder never receives labels."""
    from domainbed import tactile_sequence_component_encoders as ENC
    enc_cfg = dict(encoder_config or {})
    ro_cfg = dict(readout_config or {})
    sides = ("train", "val", "test")
    protocol_ids_by_side = {
        side: [str(x) for x in
               protocol.get("splits", {}).get(side, {}).get(
                   "instance_ids", [])]
        for side in sides}
    protocol_sets = {side: set(protocol_ids_by_side[side])
                     for side in sides}
    ids_by_side = {}
    if common_ids_by_side is not None:
        if not isinstance(common_ids_by_side, dict):
            raise ValueError(
                "common_ids_by_side must be a dict keyed by train/val/test")
        unknown_keys = set(common_ids_by_side.keys()) - set(sides)
        if unknown_keys:
            raise ValueError(
                f"common_ids_by_side has unknown split keys: "
                f"{sorted(unknown_keys)}")
        for side in sides:
            if side not in common_ids_by_side:
                ids_by_side[side] = list(protocol_ids_by_side[side])
                continue
            raw_ids = common_ids_by_side[side]
            if isinstance(raw_ids, (str, bytes)):
                raise ValueError(
                    f"common_ids_by_side[{side!r}] must be an iterable of "
                    f"instance ids, not a string")
            ids = [str(x) for x in raw_ids]
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"common_ids_by_side[{side!r}] contains duplicate ids")
            outside = sorted(set(ids) - protocol_sets[side])
            if outside:
                raise ValueError(
                    f"common_ids_by_side[{side!r}] contains ids not in the "
                    f"protocol {side} split: {outside[:5]}")
            ids_by_side[side] = ids
    else:
        for side in sides:
            ids_by_side[side] = list(protocol_ids_by_side[side])
    # Strict split integrity: never allow external/common index lists to
    # move an instance across protocol splits or inject out-of-split ids.
    for i, a in enumerate(sides):
        for b in sides[i + 1:]:
            inter = set(ids_by_side[a]) & set(ids_by_side[b])
            if inter:
                raise ValueError(
                    f"common/evaluation split overlap between {a} and {b}: "
                    f"{sorted(inter)[:5]}")
    for side in sides:
        if set(ids_by_side[side]) & (set().union(
                *(protocol_sets[o] for o in sides if o != side))):
            raise ValueError(
                f"common/evaluation {side} split contains ids from another "
                f"protocol split")
    if protocol.get("status") != "sufficient" and \
            protocol.get("status") != "implemented":
        # Protocol-level insufficient support -> explicitly non-evaluable
        if protocol.get("status") == "insufficient_data":
            return {
                "branch": branch_name, "status": "insufficient_data",
                "reason": ";".join(protocol.get("insufficient_reasons",
                                                ["protocol_insufficient"])),
                "instance_ids": ids_by_side,
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "metrics": {}, "loss_R_Q": None, "U_Q": None,
                "evaluated": False,
                "protocol": protocol.get("protocol"),
                "target": protocol.get("target"),
                "target_kind": target_kind,
                "coverage": {"protocol_status": protocol.get("status")},
                "exclusion_reasons": {},
                "labels_used_for_encoder_fit": False,
            }
    if len(ids_by_side["train"]) == 0 or len(ids_by_side["val"]) == 0 or \
            len(ids_by_side["test"]) == 0:
        return {
            "branch": branch_name, "status": "insufficient_data",
            "reason": "empty_train_val_or_test_common_support",
            "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "metrics": {}, "loss_R_Q": None, "U_Q": None,
            "evaluated": False,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "coverage": {"n_train": len(ids_by_side["train"]),
                         "n_val": len(ids_by_side["val"]),
                         "n_test": len(ids_by_side["test"])},
            "exclusion_reasons": {side: {"empty_common_support": 1}
                                  for side in sides
                                  if len(ids_by_side[side]) == 0},
            "labels_used_for_encoder_fit": False,
        }
    prep = {}
    exclusion = {}
    for side in sides:
        p = prepare_branch_items(branch_items_by_id, ids_by_side[side])
        if not all(p["evaluable"].get(i, False) for i in ids_by_side[side]):
            bad = {i: p["reasons"].get(i, "not_evaluable")
                   for i in ids_by_side[side]
                   if not p["evaluable"].get(i, False)}
            return {
                "branch": branch_name, "status": "insufficient_data",
                "reason": "some_common_support_items_missing_or_invalid",
                "instance_ids": ids_by_side,
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "metrics": {}, "loss_R_Q": None, "U_Q": None,
                "evaluated": False,
                "protocol": protocol.get("protocol"),
                "target": protocol.get("target"),
                "target_kind": target_kind,
                "coverage": {"n_train": len(ids_by_side["train"]),
                             "n_val": len(ids_by_side["val"]),
                             "n_test": len(ids_by_side["test"])},
                "exclusion_reasons": {side: bad for side in sides},
                "labels_used_for_encoder_fit": False,
            }
        prep[side] = p
    try:
        template_info = _build_template_info(
            branch_name, prep["train"]["shape"], branch_spec,
            encoder_config=enc_cfg)
    except Exception as e:
        return {
            "branch": branch_name, "status": "encoder_template_error",
            "reason": str(e), "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "metrics": {}, "loss_R_Q": None, "U_Q": None,
            "evaluated": False,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "coverage": {}, "exclusion_reasons": {},
            "labels_used_for_encoder_fit": False,
        }
    # Fit encoder on protocol train/val only (self-reconstruction; no labels)
    encoder = ENC.fit_component_encoder(
        prep["train"]["arrays"], prep["train"]["masks"],
        prep["val"]["arrays"], prep["val"]["masks"],
        template_info, config=enc_cfg, seed=seed, device=device)
    # Source-train element-mean baseline is shared by train/val/test S.
    baseline = encoder.train_baseline
    Z = {}
    recon = {}
    for side in sides:
        Z[side] = encoder.encode_batch(prep[side]["arrays"])
        recon[side] = encoder.reconstruction_metrics(
            prep[side]["arrays"], prep[side]["masks"], baseline=baseline)
    encoder.self_reconstruction = {side: recon[side] for side in sides}
    if ENC.is_per_timestep_128_v1(enc_cfg):
        diags = {}
        for side in sides:
            diags[side] = encoder.representation_diagnostics(
                prep[side]["arrays"], split=side)
        encoder.diagnostics = diags
    ff = ENC.classify_fidelity(
        encoder.self_reconstruction, encoder.diagnostics,
        identity_retain=bool(encoder.identity_retain))
    encoder.fidelity_status = ff["fidelity_status"]
    encoder.fidelity_reason = ff["fidelity_reason"]
    rep_fields = _representation_public_fields(encoder, template_info)
    # target labels
    if labels_by_id is None:
        labels_by_id = protocol.get("label_by_instance_id", {})
    if target_kind == "classification":
        if class_names is None:
            class_names = protocol.get("classes")
        if class_names is None:
            raise ValueError("class_names required for classification")
        class_names = [str(c) for c in class_names]
        y = {}
        for side in sides:
            yy = []
            for iid in ids_by_side[side]:
                if iid not in labels_by_id:
                    return {
                        "branch": branch_name, "status": "missing_labels",
                        "reason": f"missing label for {iid}",
                        "instance_ids": ids_by_side,
                        "n_train": len(ids_by_side["train"]),
                        "n_val": len(ids_by_side["val"]),
                        "n_test": len(ids_by_side["test"]),
                        "metrics": {}, "loss_R_Q": None, "U_Q": None,
                        "evaluated": False,
                        "protocol": protocol.get("protocol"),
                        "target": protocol.get("target"),
                        "target_kind": target_kind,
                        "coverage": {}, "exclusion_reasons": {},
                        "labels_used_for_encoder_fit": False}
                yy.append(int(labels_by_id[iid]))
            y[side] = np.asarray(yy, dtype=np.int64)
        if y["train"].min() < 0 or y["train"].max() >= len(class_names):
            return {
                "branch": branch_name, "status": "invalid_label_index",
                "reason": "train labels outside class_names", "evaluated": False,
                "instance_ids": ids_by_side,
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "metrics": {}, "loss_R_Q": None, "U_Q": None,
                "protocol": protocol.get("protocol"),
                "target": protocol.get("target"),
                "target_kind": target_kind,
                "coverage": {}, "exclusion_reasons": {},
                "labels_used_for_encoder_fit": False}
        # primary linear readout
        lin = _fit_readout_classification(
            Z["train"], y["train"], Z["val"], y["val"], Z["test"],
            y["test"], class_names, config=ro_cfg, device=device, seed=seed,
            arch="linear")
        mlp = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_classification(
                Z["train"], y["train"], Z["val"], y["val"], Z["test"],
                y["test"], class_names, config=ro_cfg, device=device,
                seed=seed, arch="mlp")
        # normalize metrics with our own function plus EV metrics
        probs = lin["probs_test"]
        ytr = y["train"]
        counts = np.bincount(ytr, minlength=len(class_names)).astype(float)
        prior = counts / max(counts.sum(), 1.0)
        prior_pred = int(np.argmax(prior))
        met_test = classification_metrics_full(
            y["test"], probs, class_names, prior=prior,
            prior_pred=prior_pred)
        met_val = {
            "ce": lin["metrics"]["val"].get("ce"),
            "accuracy": lin["metrics"]["val"].get("accuracy"),
            "macro_f1_present_classes":
                lin["metrics"]["val"].get("macro_f1_present_classes"),
            "class_coverage_fraction":
                lin["metrics"]["val"].get("class_coverage_fraction")}
        met_train = {
            "ce": lin["metrics"]["train"].get("ce"),
            "accuracy": lin["metrics"]["train"].get("accuracy"),
            "macro_f1_present_classes":
                lin["metrics"]["train"].get("macro_f1_present_classes"),
            "class_coverage_fraction":
                lin["metrics"]["train"].get("class_coverage_fraction")}
        # U_Q = no-input baseline loss - branch loss
        baseline_loss = met_test.get("no_input_prior_ce")
        branch_loss = met_test.get("ce")
        U_Q = (None if baseline_loss is None or branch_loss is None
               else float(baseline_loss - branch_loss))
        aux_controls = None
        aux_art = None
        if aux_features_by_id is not None:
            aux_side = {}
            for side in sides:
                rows = []
                for iid in ids_by_side[side]:
                    if iid not in aux_features_by_id:
                        raise ValueError(
                            f"aux_features_by_id missing id {iid} on {side}")
                    rows.append(np.asarray(
                        aux_features_by_id[iid], dtype=np.float64).reshape(
                        -1))
                aux_side[side] = (np.stack(rows, axis=0) if rows else
                                  np.zeros((0, 0), dtype=np.float64))
            aux_controls, aux_art = _fit_aux_classification_readouts(
                Z, y, aux_side, class_names, ro_cfg, device, seed)
        out = {
            "branch": branch_name,
            "status": "evaluated",
            "reason": None,
            "evaluated": True,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "class_names": class_names,
            "labels": {side: y[side].tolist() for side in sides},
            "template_info": template_info,
            "encoder": encoder.summary(),
            "encoder_reconstruction": recon,
            **rep_fields,
            "encoder_fit_labels_used": False,
            "encoder_fit_labels_used_flag": False,
            "labels_used_for_encoder_fit": False,
            "labels_used_for_encoder_selection": False,
            "test_labels_used_for_fit_or_selection": False,
            "train_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["train"]]),
            "val_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["val"]]),
            "test_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["test"]]),
            "readout": {
                "primary_arch": "linear",
                "linear": {
                    "metrics": lin["metrics"],
                    "metrics_test_normalized": met_test,
                    "prior": lin["prior"],
                    "summary": lin["summary"],
                },
                "mlp": ({"metrics": mlp["metrics"],
                         "summary": mlp["summary"]} if mlp else None),
            },
            "metrics": {
                "test": met_test,
                "val": met_val,
                "train": met_train,
                "linear_test": met_test,
                "mlp_test_ce": (mlp["metrics_test"].get("ce")
                                if mlp else None),
                "mlp_test_accuracy": (mlp["metrics_test"].get(
                    "accuracy") if mlp else None),
            },
            "loss_R_Q": branch_loss,
            "no_input_baseline_loss": baseline_loss,
            "U_Q": U_Q,
            "aux_action_controls": aux_controls,
            "coverage": {
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "n_classes_present_test": met_test.get(
                    "n_classes_present"),
                "class_coverage_fraction": met_test.get(
                    "class_coverage_fraction"),
                "macro_f1_present_classes": met_test.get(
                    "macro_f1_present_classes"),
                "present_reference_classes": met_test.get(
                    "present_reference_classes"),
                "protocol_status": protocol.get("status"),
            },
            "exclusion_reasons": {},
            "branch_invalid_tensor_fill": {
                side: prep[side]["invalid_tensor_fill"] for side in sides},
        }
        if return_objects:
            enc_state = (None if encoder.model is None else {
                k: v.detach().cpu().clone()
                for k, v in encoder.model.state_dict().items()})
            out["_artifacts"] = {
                "encoder": {
                    "state_dict": enc_state,
                    "template_info": template_info,
                    "config": dict(encoder.config),
                    "latent_dim": int(encoder.latent_dim),
                    "n_parameters": int(encoder.n_parameters),
                    "input_mean": float(encoder.input_mean),
                    "input_std": float(encoder.input_std),
                    "is_binary": bool(encoder.is_binary),
                    "identity_retain": bool(encoder.identity_retain),
                    "best_epoch": encoder.best_epoch,
                    "best_val_loss": encoder.best_val_loss,
                    "selection": "source_val_reconstruction_loss_only",
                    "labels_used_for_encoder_fit": False,
                    **rep_fields,
                    "encoder_summary": encoder.summary(),
                },
                "readout_linear": {
                    "state_dict": lin["model_state_dict"],
                    "config": lin["model_config"],
                    "summary": lin["summary"],
                },
                "readout_mlp": ({
                    "state_dict": mlp["model_state_dict"],
                    "config": mlp["model_config"],
                    "summary": mlp["summary"],
                } if mlp is not None else None),
                "predictions": {
                    side: {
                        "instance_ids": list(ids_by_side[side]),
                        "y_true": y[side].tolist(),
                        "linear_probs": lin["probs_" + side],
                        "linear_pred": lin["pred_" + side],
                        "mlp_probs": (mlp["probs_" + side]
                                      if mlp is not None else None),
                        "mlp_pred": (mlp["pred_" + side]
                                     if mlp is not None else None),
                    } for side in sides},
                "embeddings": {
                    side: np.asarray(Z[side], dtype=np.float32)
                    for side in sides},
                "embeddings_meta": {
                    "representation_version": getattr(
                        encoder, "representation_version", None),
                    "analysis_view": getattr(encoder, "analysis_view", None),
                    "latent_shape": getattr(encoder, "latent_shape", None),
                    "feature_width": getattr(encoder, "feature_width", None),
                    "feature_dim_flat": int(
                        np.asarray(Z["train"]).shape[1])
                    if np.asarray(Z["train"]).ndim == 2 else None,
                },
                "aux": aux_art,
            }
        return out
    elif target_kind == "regression":
        y = {}
        for side in sides:
            yy = []
            for iid in ids_by_side[side]:
                if iid not in labels_by_id:
                    return {
                        "branch": branch_name, "status": "missing_labels",
                        "reason": f"missing target for {iid}",
                        "evaluated": False,
                        "instance_ids": ids_by_side,
                        "n_train": len(ids_by_side["train"]),
                        "n_val": len(ids_by_side["val"]),
                        "n_test": len(ids_by_side["test"]),
                        "metrics": {}, "loss_R_Q": None, "U_Q": None,
                        "protocol": protocol.get("protocol"),
                        "target": protocol.get("target"),
                        "target_kind": target_kind,
                        "coverage": {}, "exclusion_reasons": {},
                        "labels_used_for_encoder_fit": False}
                yy.append(float(labels_by_id[iid]))
            y[side] = np.asarray(yy, dtype=np.float64)
        lin = _fit_readout_regression(
            Z["train"], y["train"], Z["val"], y["val"], Z["test"], y["test"],
            config=ro_cfg, device=device, seed=seed, arch="linear")
        mlp = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_regression(
                Z["train"], y["train"], Z["val"], y["val"], Z["test"],
                y["test"], config=ro_cfg, device=device, seed=seed,
                arch="mlp")
        base = lin["no_input_benchmark"]["test_metrics"]
        branch_mse = lin["metrics"]["outer_test"]["mse"]
        baseline_mse = base.get("mse")
        U_Q = (None if baseline_mse is None or branch_mse is None
               else float(baseline_mse - branch_mse))
        aux_controls = None
        aux_art = None
        if aux_features_by_id is not None:
            aux_side = {}
            for side in sides:
                rows = []
                for iid in ids_by_side[side]:
                    if iid not in aux_features_by_id:
                        raise ValueError(
                            f"aux_features_by_id missing id {iid} on {side}")
                    rows.append(np.asarray(
                        aux_features_by_id[iid], dtype=np.float64).reshape(
                        -1))
                aux_side[side] = (np.stack(rows, axis=0) if rows else
                                  np.zeros((0, 0), dtype=np.float64))
            aux_controls, aux_art = _fit_aux_regression_readouts(
                Z, y, aux_side, ro_cfg, device, seed)
        def _public(d):
            if d is None:
                return None
            return {k: v for k, v in d.items()
                    if k not in ("model_state_dict", "model_config")}
        out = {
            "branch": branch_name,
            "status": "evaluated",
            "reason": None,
            "evaluated": True,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "template_info": template_info,
            "encoder": encoder.summary(),
            "encoder_reconstruction": recon,
            **rep_fields,
            "encoder_fit_labels_used": False,
            "labels_used_for_encoder_fit": False,
            "test_labels_used_for_fit_or_selection": False,
            "train_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["train"]]),
            "val_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["val"]]),
            "test_indices_hash": _sha256_json(
                [str(x) for x in ids_by_side["test"]]),
            "readout": {
                "primary_arch": "linear",
                "linear": _public(lin),
                "mlp": _public(mlp),
            },
            "metrics": {
                "test": lin["metrics"]["outer_test"],
                "val": lin["metrics"]["val"],
                "train": lin["metrics"]["train"],
                "mlp_test": (mlp["metrics"]["outer_test"] if mlp else None),
                "no_input_baseline_test": base,
            },
            "loss_R_Q": branch_mse,
            "no_input_baseline_loss": baseline_mse,
            "U_Q": U_Q,
            "aux_action_controls": aux_controls,
            "coverage": {
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "protocol_status": protocol.get("status"),
            },
            "exclusion_reasons": {},
            "branch_invalid_tensor_fill": {
                side: prep[side]["invalid_tensor_fill"] for side in sides},
        }
        if return_objects:
            enc_state = (None if encoder.model is None else {
                k: v.detach().cpu().clone()
                for k, v in encoder.model.state_dict().items()})
            out["_artifacts"] = {
                "encoder": {
                    "state_dict": enc_state,
                    "template_info": template_info,
                    "config": dict(encoder.config),
                    "latent_dim": int(encoder.latent_dim),
                    "n_parameters": int(encoder.n_parameters),
                    "input_mean": float(encoder.input_mean),
                    "input_std": float(encoder.input_std),
                    "is_binary": bool(encoder.is_binary),
                    "identity_retain": bool(encoder.identity_retain),
                    "best_epoch": encoder.best_epoch,
                    "best_val_loss": encoder.best_val_loss,
                    "selection": "source_val_reconstruction_loss_only",
                    "labels_used_for_encoder_fit": False,
                    **rep_fields,
                    "encoder_summary": encoder.summary(),
                },
                "readout_linear": {
                    "state_dict": lin["model_state_dict"],
                    "config": lin["model_config"],
                    "summary": lin["summary"],
                },
                "readout_mlp": ({
                    "state_dict": mlp["model_state_dict"],
                    "config": mlp["model_config"],
                    "summary": mlp["summary"],
                } if mlp is not None else None),
                "predictions": {
                    side: {
                        "instance_ids": list(ids_by_side[side]),
                        "y_true": y[side].tolist(),
                        "linear_probs": None,
                        "linear_pred": np.asarray(
                            lin[side + "_pred"]).tolist(),
                        "mlp_probs": None,
                        "mlp_pred": (np.asarray(
                            mlp[side + "_pred"]).tolist()
                            if mlp is not None else None),
                    } for side in sides},
                "embeddings": {
                    side: np.asarray(Z[side], dtype=np.float32)
                    for side in sides},
                "embeddings_meta": {
                    "representation_version": getattr(
                        encoder, "representation_version", None),
                    "analysis_view": getattr(encoder, "analysis_view", None),
                    "latent_shape": getattr(encoder, "latent_shape", None),
                    "feature_width": getattr(encoder, "feature_width", None),
                    "feature_dim_flat": int(
                        np.asarray(Z["train"]).shape[1])
                    if np.asarray(Z["train"]).ndim == 2 else None,
                },
                "aux": aux_art,
            }
        return out
    else:
        raise ValueError(f"unsupported target_kind {target_kind!r}")


def evaluate_joint_concat_branch(protocol, theta_res, r_res, *,
                                 common_ids_by_side,
                                 target_kind="classification",
                                 labels_by_id=None, class_names=None,
                                 readout_config=None, device="cpu", seed=0,
                                 branch_name="joint",
                                 aux_features_by_id=None,
                                 require_version=None,
                                 return_objects=False):
    """Stage-2 joint main reference: concat(Z_theta, Z_R), no joint encoder.

    Both branch feature views must be ``ordered_flatten`` features from the
    same representation version and aligned by common instance ID; the joint
    readout takes the concatenated feature row directly.
    """
    require_version = (require_version or
                       ENC.REPRESENTATION_VERSION_PER_TIMESTEP_128_V1)
    ro_cfg = dict(readout_config or {})
    sides = ("train", "val", "test")
    for name, res in (("theta", theta_res), ("R", r_res)):
        if res is None or not res.get("evaluated"):
            return {
                "branch": branch_name, "status": "joint_concat_parent_branch_"
                "not_evaluated", "reason": f"{name}_branch_not_evaluated",
                "evaluated": False, "instance_ids": common_ids_by_side,
                "n_train": len(common_ids_by_side.get("train", [])),
                "n_val": len(common_ids_by_side.get("val", [])),
                "n_test": len(common_ids_by_side.get("test", [])),
                "metrics": {}, "loss_R_Q": None, "U_Q": None,
                "labels_used_for_encoder_fit": False,
                "joint_reference": "concat(Z_theta,Z_R)",
                "joint_encoder_trained": False,
            }
        chk = ENC.validate_representation_record(
            {
                "representation_version": res.get("representation_version"),
                "analysis_view": res.get("analysis_view"),
                "encoder_template": res.get("encoder_template"),
                "input_shape": res.get("input_shape"),
                "latent_shape": res.get("latent_shape"),
                "feature_width": res.get("feature_width"),
                "target_shape": res.get("target_shape"),
                "model_visible_inputs": res.get("model_visible_inputs"),
                "numerical_preprocess_reference": res.get(
                    "numerical_preprocess_reference"),
            },
            expected_version=require_version,
            expected_analysis_view="ordered_flatten")
        if not chk["valid"]:
            raise ValueError(
                f"joint concat branch {name} version isolation failed: "
                f"{chk['errors']}")
    def _aligned(res):
        art = res.get("_artifacts") or {}
        emb = art.get("embeddings") or {}
        ids_art = {}
        for side in sides:
            ids_art[side] = [str(x) for x in
                             ((res.get("instance_ids") or {}).get(side) or [])]
        out = {}
        for side in sides:
            target_ids = [str(x) for x in common_ids_by_side.get(side, [])]
            if side not in emb:
                raise ValueError(f"joint concat: missing {side} embeddings")
            e = np.asarray(emb[side], dtype=np.float32)
            if e.ndim != 2:
                raise ValueError(
                    f"joint concat: embeddings must be ordered_flatten 2D, "
                    f"got {e.shape}")
            if ids_art[side] != target_ids:
                if len(ids_art[side]) != len(target_ids) or \
                        set(ids_art[side]) != set(target_ids):
                    raise ValueError(
                        f"joint concat: {side} instance ids differ from "
                        f"common support")
                pos = {iid: j for j, iid in enumerate(ids_art[side])}
                e = e[[pos[i] for i in target_ids]]
            out[side] = e
            ids_art[side] = target_ids
        return out, ids_art
    zt, ids_by_side = _aligned(theta_res)
    zr, ids_r = _aligned(r_res)
    if any(ids_r[s] != ids_by_side[s] for s in sides):
        raise ValueError("joint concat: theta/R instance id alignment failed")
    Z = {side: np.concatenate([zt[side], zr[side]], axis=1)
         for side in sides}
    theta_dim = int(zt["train"].shape[1])
    r_dim = int(zr["train"].shape[1])
    joint_dim = int(Z["train"].shape[1])
    if labels_by_id is None:
        labels_by_id = protocol.get("label_by_instance_id", {})
    def _ids_hash(ids):
        return _sha256_json([str(x) for x in ids])
    ids_hashes = {s: _ids_hash(ids_by_side[s]) for s in sides}
    joint_meta = {
        "joint_reference": "concat(Z_theta,Z_R)",
        "joint_encoder_trained": False,
        "joint_feature_view": "ordered_flatten_concatenation",
        "theta_embedding_dim": theta_dim,
        "R_embedding_dim": r_dim,
        "joint_embedding_dim": joint_dim,
        "representation_version": require_version,
        "analysis_view": "ordered_flatten",
        "instance_ids": ids_by_side,
    }
    if target_kind == "classification":
        if class_names is None:
            class_names = protocol.get("classes")
        class_names = [str(c) for c in class_names]
        y = {}
        for side in sides:
            yy = []
            for iid in ids_by_side[side]:
                if iid not in labels_by_id:
                    return {
                        "branch": branch_name, "status": "missing_labels",
                        "reason": f"missing label for {iid}",
                        "evaluated": False, "instance_ids": ids_by_side,
                        "metrics": {}, "loss_R_Q": None, "U_Q": None,
                        "labels_used_for_encoder_fit": False, **joint_meta}
                yy.append(int(labels_by_id[iid]))
            y[side] = np.asarray(yy, dtype=np.int64)
        lin = _fit_readout_classification(
            Z["train"], y["train"], Z["val"], y["val"], Z["test"],
            y["test"], class_names, config=ro_cfg, device=device, seed=seed,
            arch="linear")
        mlp = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_classification(
                Z["train"], y["train"], Z["val"], y["val"], Z["test"],
                y["test"], class_names, config=ro_cfg, device=device,
                seed=seed, arch="mlp")
        probs = lin["probs_test"]
        ytr = y["train"]
        counts = np.bincount(ytr, minlength=len(class_names)).astype(float)
        prior = counts / max(counts.sum(), 1.0)
        prior_pred = int(np.argmax(prior))
        met_test = classification_metrics_full(
            y["test"], probs, class_names, prior=prior,
            prior_pred=prior_pred)
        met_val = {
            "ce": lin["metrics"]["val"].get("ce"),
            "accuracy": lin["metrics"]["val"].get("accuracy"),
            "macro_f1_present_classes": lin["metrics"]["val"].get(
                "macro_f1_present_classes"),
            "class_coverage_fraction": lin["metrics"]["val"].get(
                "class_coverage_fraction")}
        met_train = {
            "ce": lin["metrics"]["train"].get("ce"),
            "accuracy": lin["metrics"]["train"].get("accuracy"),
            "macro_f1_present_classes": lin["metrics"]["train"].get(
                "macro_f1_present_classes"),
            "class_coverage_fraction": lin["metrics"]["train"].get(
                "class_coverage_fraction")}
        baseline_loss = met_test.get("no_input_prior_ce")
        branch_loss = met_test.get("ce")
        U_Q = (None if baseline_loss is None or branch_loss is None
               else float(baseline_loss - branch_loss))
        out = {
            "branch": branch_name,
            "status": "evaluated",
            "reason": None,
            "evaluated": True,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "class_names": class_names,
            "labels": {s: y[s].tolist() for s in sides},
            "readout": {
                "primary_arch": "linear",
                "linear": {
                    "metrics": lin["metrics"],
                    "metrics_test_normalized": met_test,
                    "prior": lin["prior"],
                    "summary": lin["summary"],
                },
                "mlp": ({"metrics": mlp["metrics"],
                         "summary": mlp["summary"]} if mlp else None),
            },
            "metrics": {
                "test": met_test, "val": met_val, "train": met_train,
                "linear_test": met_test,
                "mlp_test_ce": (mlp["metrics_test"].get("ce")
                                if mlp else None),
                "mlp_test_accuracy": (mlp["metrics_test"].get("accuracy")
                                      if mlp else None),
            },
            "loss_R_Q": branch_loss,
            "no_input_baseline_loss": baseline_loss,
            "U_Q": U_Q,
            "coverage": {
                "n_train": len(ids_by_side["train"]),
                "n_val": len(ids_by_side["val"]),
                "n_test": len(ids_by_side["test"]),
                "n_classes_present_test": met_test.get(
                    "n_classes_present"),
                "class_coverage_fraction": met_test.get(
                    "class_coverage_fraction"),
                "protocol_status": protocol.get("status"),
            },
            "exclusion_reasons": {},
            "labels_used_for_encoder_fit": False,
            "labels_used_for_encoder_selection": False,
            "test_labels_used_for_fit_or_selection": False,
            "config_hash": _sha256_json({
                "encoder_config_hash_theta": theta_res.get("config_hash"),
                "encoder_config_hash_R": r_res.get("config_hash"),
                "readout_config": ro_cfg}),
            "train_indices_hash": ids_hashes["train"],
            "val_indices_hash": ids_hashes["val"],
            "test_indices_hash": ids_hashes["test"],
            **joint_meta,
        }
        if return_objects:
            out["_artifacts"] = {
                "embeddings": {s: Z[s] for s in sides},
                "embeddings_meta": {
                    "representation_version": require_version,
                    "analysis_view": "ordered_flatten",
                    "latent_shape": None,
                    "feature_width": joint_dim,
                    "feature_dim_flat": joint_dim,
                    "joint_reference": "concat(Z_theta,Z_R)",
                },
                "predictions": {
                    s: {
                        "instance_ids": list(ids_by_side[s]),
                        "y_true": y[s].tolist(),
                        "linear_probs": lin["probs_" + s],
                        "linear_pred": lin["pred_" + s],
                        "mlp_probs": (mlp["probs_" + s]
                                      if mlp is not None else None),
                        "mlp_pred": (mlp["pred_" + s]
                                     if mlp is not None else None),
                    } for s in sides},
                "readout_linear": {
                    "state_dict": lin["model_state_dict"],
                    "config": lin["model_config"],
                    "summary": lin["summary"],
                },
                "readout_mlp": ({
                    "state_dict": mlp["model_state_dict"],
                    "config": mlp["model_config"],
                    "summary": mlp["summary"],
                } if mlp is not None else None),
                "encoder": {
                    "state_dict": None,
                    "template_info": {"template": "ConcatFeaturesReference",
                                      "input_shape": [joint_dim]},
                    "config": {"representation_version": require_version,
                               "analysis_view": "ordered_flatten"},
                    "latent_dim": joint_dim,
                    "n_parameters": int(
                        (lin["summary"] or {}).get("n_parameters") or 0),
                    "input_mean": 0.0, "input_std": 1.0,
                    "is_binary": False, "identity_retain": True,
                    "best_epoch": None, "best_val_loss": None,
                    "selection": "joint_concat_uses_frozen_branch_encoders",
                    "labels_used_for_encoder_fit": False,
                    "representation_version": require_version,
                    "encoder_template": "ConcatFeaturesReference",
                    "input_shape": [joint_dim],
                    "latent_shape": [joint_dim],
                    "feature_width": joint_dim,
                    "time_axis": False,
                    "analysis_view": "ordered_flatten",
                    "target_shape": [joint_dim],
                    "model_visible_inputs": {
                        "input_tensor": "concat(Z_theta_ordered_flatten,"
                                        "Z_R_ordered_flatten)",
                        "labels_visible": False,
                        "joint_encoder_trained": False,
                    },
                    "numerical_preprocess_reference": {
                        "mode": "none_concat_of_frozen_branch_features"},
                    "config_hash": _sha256_json(ro_cfg),
                    "optimizer": None, "learning_rate": None,
                    "weight_decay": None, "batch_size": None,
                    "max_epochs": 0,
                    "actual_epochs": 0, "actual_updates": 0,
                    "best_epoch": None,
                    "selection_metric": "frozen_concat_no_joint_encoder",
                    "fidelity_status": "not_applicable_frozen_concat",
                    "fidelity_reason": (
                        "joint readout reference concatenates frozen theta/R "
                        "features; fidelity is recorded on theta/R branches"),
                    "encoder_summary": {},
                },
                "aux": None,
            }
        return out
    elif target_kind == "regression":
        y = {}
        for side in sides:
            yy = []
            for iid in ids_by_side[side]:
                if iid not in labels_by_id:
                    return {
                        "branch": branch_name, "status": "missing_labels",
                        "reason": f"missing target for {iid}",
                        "evaluated": False, "instance_ids": ids_by_side,
                        "metrics": {}, "loss_R_Q": None, "U_Q": None,
                        "labels_used_for_encoder_fit": False, **joint_meta}
                yy.append(float(labels_by_id[iid]))
            y[side] = np.asarray(yy, dtype=np.float64)
        lin = _fit_readout_regression(
            Z["train"], y["train"], Z["val"], y["val"], Z["test"],
            y["test"], config=ro_cfg, device=device, seed=seed, arch="linear")
        mlp = None
        if ro_cfg.get("nonlinear_readout", True):
            mlp = _fit_readout_regression(
                Z["train"], y["train"], Z["val"], y["val"], Z["test"],
                y["test"], config=ro_cfg, device=device, seed=seed,
                arch="mlp")
        base = lin["no_input_benchmark"]["test_metrics"]
        branch_mse = lin["metrics"]["outer_test"]["mse"]
        baseline_mse = base.get("mse")
        U_Q = (None if baseline_mse is None or branch_mse is None
               else float(baseline_mse - branch_mse))
        def _public(d):
            if d is None:
                return None
            return {k: dict(v) if isinstance(v, dict) else v
                    for k, v in d.items()
                    if k not in ("model_state_dict", "model_config")}
        out = {
            "branch": branch_name, "status": "evaluated",
            "reason": None, "evaluated": True,
            "protocol": protocol.get("protocol"),
            "target": protocol.get("target"),
            "target_kind": target_kind,
            "instance_ids": ids_by_side,
            "n_train": len(ids_by_side["train"]),
            "n_val": len(ids_by_side["val"]),
            "n_test": len(ids_by_side["test"]),
            "readout": {"primary_arch": "linear",
                        "linear": _public(lin), "mlp": _public(mlp)},
            "metrics": {
                "test": lin["metrics"]["outer_test"],
                "val": lin["metrics"]["val"],
                "train": lin["metrics"]["train"],
                "mlp_test": (mlp["metrics"]["outer_test"] if mlp else None),
                "no_input_baseline_test": base,
            },
            "loss_R_Q": branch_mse,
            "no_input_baseline_loss": baseline_mse,
            "U_Q": U_Q,
            "coverage": {"n_train": len(ids_by_side["train"]),
                         "n_val": len(ids_by_side["val"]),
                         "n_test": len(ids_by_side["test"]),
                         "protocol_status": protocol.get("status")},
            "exclusion_reasons": {},
            "labels_used_for_encoder_fit": False,
            "test_labels_used_for_fit_or_selection": False,
            "config_hash": _sha256_json({
                "encoder_config_hash_theta": theta_res.get("config_hash"),
                "encoder_config_hash_R": r_res.get("config_hash"),
                "readout_config": ro_cfg}),
            "train_indices_hash": ids_hashes["train"],
            "val_indices_hash": ids_hashes["val"],
            "test_indices_hash": ids_hashes["test"],
            **joint_meta,
        }
        if return_objects:
            out["_artifacts"] = {
                "embeddings": {s: Z[s] for s in sides},
                "embeddings_meta": {
                    "representation_version": require_version,
                    "analysis_view": "ordered_flatten",
                    "feature_width": joint_dim,
                    "feature_dim_flat": joint_dim,
                    "joint_reference": "concat(Z_theta,Z_R)",
                },
                "predictions": {
                    s: {"instance_ids": list(ids_by_side[s]),
                        "linear_pred": np.asarray(
                            lin[s + "_pred"]).tolist(),
                        "mlp_pred": (np.asarray(mlp[s + "_pred"]).tolist()
                                     if mlp is not None else None)}
                    for s in sides},
            }
        return out
    raise ValueError(f"unsupported target_kind {target_kind!r}")


def native_recovery_summary_from_pairing(pairing_result):
    """Extract native recovery error/tolerance summary for evaluation outputs."""
    if pairing_result is None:
        return None
    rec = dict(getattr(pairing_result, "recovery", {}) or {})
    rec.update({
        "pairing_id": getattr(pairing_result, "pairing_id", None),
        "pairing_status": getattr(pairing_result, "status", None),
        "pairing_executed": getattr(pairing_result, "executed", None),
        "standardization_epsilon": (
            (getattr(pairing_result, "standardization", {}) or {}).get(
                "epsilon")),
    })
    return rec


def evaluate_pairing_protocol(protocol, branch_items_by_branch, *,
                              target_kind="classification",
                              labels_by_id=None, class_names=None,
                              common_support=None,
                              branch_specs=None, encoder_config=None,
                              readout_config=None, device="cpu", seed=0,
                              native_recovery=None,
                              subterm_branch_names=None,
                              return_objects=False,
                              aux_features_by_id=None):
    """Evaluate X, theta, R, joint and optional factor subterms on one protocol.

    ``branch_items_by_branch`` maps branch name -> {instance_id: array or
    {"array","valid"}}; expected primary keys X, theta, R, joint (and optional
    factor subterms such as theta_mean / theta_std if present).  Common
    support is intersected across all primary branches before retraining all
    branches on the same train/val/test instances.
    """
    branch_specs = dict(branch_specs or {})
    primary = ["X", "theta", "R", "joint"]
    present_primary = [b for b in primary if b in branch_items_by_branch]
    if len(present_primary) != 4:
        missing = [b for b in primary if b not in branch_items_by_branch]
        return {
            "status": "insufficient_data",
            "reason": f"missing_primary_branches:{missing}",
            "evaluated": False,
            "branches": {},
        }
    evaluability = {}
    for b in primary:
        items = branch_items_by_branch[b]
        ids = set()
        reasons = {}
        for iid, item in items.items():
            rsn = None
            if isinstance(item, OPS.ObjectResult):
                ok = item.value is not None and (
                    item.valid is None or bool(np.asarray(item.valid).any()))
                rsn = item.reason or f"status:{item.status}"
            elif isinstance(item, dict):
                arr = item.get("array", item.get("value"))
                if arr is None:
                    ok = False
                    rsn = item.get("reason", "missing_array")
                else:
                    a = np.asarray(arr)
                    vm = item.get("valid", item.get("mask"))
                    m = (np.asarray(vm, dtype=bool) if vm is not None
                         else np.isfinite(a))
                    ok = bool(m.any())
                    rsn = item.get("reason", "no_valid_elements")
            elif item is None:
                ok = False
                rsn = "missing_branch_item"
            else:
                a = np.asarray(item)
                ok = bool(np.isfinite(a).any())
                rsn = "no_valid_elements"
            if ok:
                ids.add(str(iid))
            else:
                reasons[str(iid)] = rsn or "not_evaluable"
        if reasons:
            evaluability[b] = {str(iid): (str(iid) in ids, reasons.get(
                str(iid))) for iid in items}
        else:
            evaluability[b] = ids
    if common_support is None:
        common_support = build_common_support(
            protocol, evaluability, branches=primary)
    common_ids = common_support.get("common_instance_ids") or {
        side: common_support.get("sides", {}).get(side, {}).get(
            "instance_ids", [])
        for side in ("train", "val", "test")}
    # Ensure subterm branches share the same common support; intersection
    # with subterms is handled by passing common ids (a missing item marks
    # that branch insufficient and reported).
    all_branches = list(primary)
    if subterm_branch_names:
        for b in subterm_branch_names:
            if b in branch_items_by_branch and b not in all_branches:
                all_branches.append(b)
    results = {}
    for b in all_branches:
        results[b] = evaluate_branch_on_protocol(
            protocol, branch_items_by_branch[b],
            target_kind=target_kind, labels_by_id=labels_by_id,
            class_names=class_names,
            common_ids_by_side=common_ids,
            branch_spec=branch_specs.get(b), encoder_config=encoder_config,
            readout_config=readout_config, device=device, seed=seed,
            branch_name=b, return_objects=return_objects,
            aux_features_by_id=aux_features_by_id)
    losses = {b: results[b].get("loss_R_Q") for b in all_branches}
    def _delta(a, b, reverse=False):
        va, vb = losses.get(a), losses.get(b)
        if va is None or vb is None:
            return None
        return float(va - vb) if not reverse else float(vb - va)
    R_X = losses.get("X")
    R_th = losses.get("theta")
    R_R = losses.get("R")
    R_joint = losses.get("joint")
    delta_R_vs_X = _delta("X", "R")
    delta_theta_given_R = (
        None if R_R is None or R_joint is None
        else float(R_R - R_joint))
    delta_R_given_theta = (
        None if R_th is None or R_joint is None
        else float(R_th - R_joint))
    delta_best = (
        None if R_th is None or R_R is None or R_joint is None
        else float(min(R_th, R_R) - R_joint))
    joint_over_X = _delta("X", "joint")
    deltas = {
        "Delta_Q_R_vs_X": delta_R_vs_X,
        "Delta_Q(R;X)": delta_R_vs_X,
        "Delta_Q_theta_given_R": delta_theta_given_R,
        "Delta_Q(theta|R)": delta_theta_given_R,
        "Delta_Q_R_given_theta": delta_R_given_theta,
        "Delta_Q(R|theta)": delta_R_given_theta,
        "Delta_Q_best": delta_best,
        "Delta_Q_best_formula": "min{R_Q(theta),R_Q(R)}-R_Q(theta,R)",
        "joint_increment_over_best_single": delta_best,
        "joint_increment_over_X": joint_over_X,
    }
    # subterm deltas / readings
    subterms = {}
    for b in all_branches:
        if b in primary:
            continue
        subterms[b] = results[b]
    out = {
        "status": ("evaluated"
                   if all(results[b].get("evaluated") for b in primary)
                   else "partially_evaluated_or_insufficient"),
        "evaluated": bool(all(results[b].get("evaluated")
                              for b in primary)),
        "protocol": protocol.get("protocol"),
        "target": protocol.get("target"),
        "target_kind": target_kind,
        "common_support": {
            "status": common_support.get("status"),
            "rationale": common_support.get("reasons"),
            "common_counts": common_support.get("common_counts"),
            "original_counts": common_support.get("original_counts"),
            "exclusion_reason_counts": common_support.get(
                "exclusion_reason_counts"),
            "per_branch_excluded_ids": common_support.get(
                "per_branch_excluded_ids"),
        },
        "branches": results,
        "losses_R_Q": losses,
        "deltas": deltas,
        "U_Q": {b: results[b].get("U_Q") for b in all_branches},
        "factor_subterms": subterms,
        "native_recovery": native_recovery,
        "coverage": {
            b: results[b].get("coverage") for b in all_branches},
        "exclusion_reasons": {
            b: results[b].get("exclusion_reasons") for b in all_branches},
        "labels_isolated_from_encoders": all(
            results[b].get("labels_used_for_encoder_fit") is False
            for b in all_branches),
    }
    return out
