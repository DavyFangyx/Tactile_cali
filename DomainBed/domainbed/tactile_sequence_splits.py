"""Instance-level splits for the complete-sequence HAR protocol.

Outer protocol: leave-one-subject-out (LOSO).  Source-domain train/val
splits are grouped by complete instance/session/trial (``split_group``),
never by 0.5 s window.  Split specs use a new schema and hash that are
explicitly incompatible with legacy window split files.

Self-collected data additionally supports grouped session folds
(leave-session-fold CV) as an optional extra split specification.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, OrderedDict

import numpy as np

from domainbed import tactile_sequence_specs as SPECS

SPLIT_SCHEMA = "tactile_full_sequence_instance_split/v2"
SPLIT_VERSION = 3
LEGACY_SPLIT_INCOMPATIBLE = True


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    return o


def _stable_hash(obj):
    blob = json.dumps(_jsonable(obj), sort_keys=True, ensure_ascii=False,
                      default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _subject_key(s):
    s = str(s)
    digits = "".join(ch for ch in s if ch.isdigit())
    return (0, int(digits)) if digits else (1, s)


def compute_split_hash(spec: dict) -> str:
    core = {k: v for k, v in spec.items() if k != "split_hash"}
    return _stable_hash(core)


def finalize_sequence_split_spec(spec: dict) -> dict:
    out = dict(spec)
    folds = []
    for f in out.get("folds", []):
        ff = {k: v for k, v in f.items() if k != "fold_hash"}
        ff["fold_hash"] = _stable_hash(ff)
        folds.append(ff)
    out["folds"] = folds
    out["split_hash"] = compute_split_hash(out)
    return out


def _class_coverage(records, indices, classes):
    counts = {str(c): 0 for c in classes}
    for i in indices:
        if 0 <= int(i) < len(records):
            cn = str(records[int(i)].get("class_name"))
            if cn in counts:
                counts[cn] += 1
    present = [c for c in classes if counts.get(str(c), 0) > 0]
    missing = [c for c in classes if counts.get(str(c), 0) == 0]
    return {
        "n_instances": int(len(indices)),
        "per_class_counts": counts,
        "present_classes": present,
        "missing_classes": missing,
        "n_present_classes": len(present),
        "n_missing_classes": len(missing),
    }


def _group_records(records, indices, group_key="split_group"):
    groups = OrderedDict()
    for i in indices:
        r = records[int(i)]
        g = str(r.get(group_key, r.get("instance_id")))
        groups.setdefault(g, []).append(int(i))
    return groups


def _select_train_val_groups(records, source_indices, classes, val_fraction,
                             seed, group_key="split_group"):
    """Deterministic class-stratified grouping preserving whole split groups."""
    source_indices = [int(i) for i in source_indices]
    groups = _group_records(records, source_indices, group_key)
    group_class = {}
    for g, idxs in groups.items():
        cls = {str(records[i].get("class_name")) for i in idxs}
        if len(cls) != 1:
            raise ValueError(
                f"split_group {g!r} spans multiple classes {sorted(cls)}; "
                f"an instance group cannot cross sides")
        c = next(iter(cls))
        if c not in classes:
            raise ValueError(f"split_group {g!r} has unknown class {c!r}")
        group_class[g] = c
    val_groups, train_groups = set(), set()
    if val_fraction <= 0:
        train_groups = set(groups.keys())
    else:
        for cls in classes:
            cls_groups = [g for g in groups if group_class[g] == str(cls)]
            # deterministic pseudo-random order by hash(seed, group id)
            cls_groups.sort(key=lambda g: _stable_hash(
                [int(seed), str(cls), str(g)]))
            n = len(cls_groups)
            if n == 0:
                continue
            if n == 1:
                n_val = 0
            else:
                n_val = int(round(n * float(val_fraction)))
                n_val = max(1, min(n - 1, n_val))
            for k, g in enumerate(cls_groups):
                if k < n_val:
                    val_groups.add(g)
                else:
                    train_groups.add(g)
    train_indices, val_indices = [], []
    for g, idxs in groups.items():
        if g in val_groups:
            val_indices.extend(idxs)
        elif g in train_groups:
            train_indices.extend(idxs)
        else:
            # shouldn't happen; keep in train deterministically
            train_indices.extend(idxs)
    return sorted(train_indices), sorted(val_indices), {
        "group_key": group_key,
        "n_groups_total": len(groups),
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "stratified_by": "class_name",
        "selection_seed": int(seed),
        "selection_policy": "deterministic class-stratified grouped split; "
                            "whole instance/session/trial groups only",
    }


def _resolve_task_card_info(dataset, task_card, task_card_path,
                             project_root):
    if task_card is not None:
        card = dict(task_card)
        card_hash = SPECS.task_card_hash_of(card)
        if task_card_path is None and project_root is not None:
            cand = SPECS.task_card_path(dataset, project_root)
            if os.path.exists(cand):
                task_card_path = os.path.abspath(cand)
        return card, card_hash, task_card_path
    if task_card_path is None and project_root is not None:
        cand = SPECS.task_card_path(dataset, project_root)
        if os.path.exists(cand):
            task_card_path = os.path.abspath(cand)
    if task_card_path is not None and os.path.exists(task_card_path):
        with open(task_card_path, encoding="utf-8") as f:
            card = json.load(f)
        card_hash = SPECS.task_card_hash_of(card)
        return card, card_hash, os.path.abspath(task_card_path)
    card = SPECS.build_task_card(dataset, project_root or ".")
    return card, SPECS.task_card_hash_of(card), None


def build_sequence_split_spec(dataset: str, records, *,
                              task_card: dict | None = None,
                              task_card_path: str | None = None,
                              project_root: str | None = None,
                              task_version: str = SPECS.TASK_VERSION,
                              seed: int = 0,
                              val_fraction: float = 0.2,
                              protocol: str = "leave_one_subject_out",
                              group_key: str = "split_group") -> dict:
    """Build a new instance-level LOSO (or self session-fold) split spec.

    ``records`` must be in the same order as the cache/meta rows; global
    indices index directly into that order.  Whole ``split_group`` values
    (instance/session/trial) are kept on one side.  For each LOSO fold the
    held-out subject is excluded from source train/val entirely; source
    train/val are grouped splits of complete instances.
    """
    records = list(records)
    if not records:
        raise ValueError(f"{dataset}: no records for split spec")
    classes = []
    for r in records:
        cn = str(r.get("class_name"))
        if cn and cn not in classes:
            classes.append(cn)
    if not classes:
        raise ValueError(f"{dataset}: records missing class_name")
    card, card_hash, resolved_card_path = _resolve_task_card_info(
        dataset, task_card, task_card_path, project_root)
    ids = [str(r.get("instance_id", f"idx{i}")) for i, r in enumerate(records)]
    if len(ids) != len(set(ids)):
        # duplicate instance_id is not allowed in the main spec
        dups = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"{dataset}: duplicate instance_id {dups[:5]}")
    subjects = sorted({str(r.get("subject")) for r in records},
                      key=_subject_key)
    model_visible = SPECS.model_visible_information_block()
    instances_meta = []
    for i, r in enumerate(records):
        reg = SPECS.registration_fields_from_record(r, dataset)
        instances_meta.append({
            "global_index": int(i),
            "instance_id": str(r.get("instance_id")),
            "split_group": str(reg.get("split_group",
                                       r.get("split_group",
                                             r.get("instance_id")))),
            "subject": str(r.get("subject")),
            "label": int(r.get("label", r.get("class_index", -1))),
            "class_name": str(r.get("class_name")),
            "class_key": str(r.get("class_key")),
            "registration_schema": reg.get("registration_schema"),
            "recording_id": reg.get("recording_id"),
            "wear_condition": reg.get("wear_condition"),
            "session": reg.get("session"),
            "trial": reg.get("trial"),
            "wear_condition_separately_recorded": reg.get(
                "wear_condition_separately_recorded"),
            "wear_condition_convention": reg.get("wear_condition_convention"),
            "wear_condition_basis": reg.get("wear_condition_basis"),
            "recording_id_basis": reg.get("recording_id_basis"),
            "session_basis": reg.get("session_basis"),
            "trial_basis": reg.get("trial_basis"),
            "model_visible_duration": bool(
                model_visible["model_visible_duration"]["visible"]),
            "model_visible_time_coords": bool(
                model_visible["model_visible_time_coords"]["visible"]),
        })
    if protocol not in ("leave_one_subject_out", "session_fold"):
        raise ValueError(f"Unsupported protocol {protocol!r}")
    if protocol == "session_fold" and dataset != "TactileSelfAction":
        raise ValueError("session_fold protocol is defined as an optional "
                         "extra split for self-collected data only")
    folds = []
    if protocol == "leave_one_subject_out":
        for env_idx, held_subject in enumerate(subjects):
            test_indices = [int(i) for i, r in enumerate(records)
                            if str(r.get("subject")) == held_subject]
            source_indices = [int(i) for i, r in enumerate(records)
                              if str(r.get("subject")) != held_subject]
            train_idx, val_idx, ginfo = _select_train_val_groups(
                records, source_indices, classes, val_fraction, seed,
                group_key=group_key)
            cov_train = _class_coverage(records, train_idx, classes)
            cov_val = _class_coverage(records, val_idx, classes)
            cov_test = _class_coverage(records, test_indices, classes)
            warnings = []
            if cov_val["missing_classes"]:
                warnings.append(
                    "val_missing_classes: " +
                    ",".join(cov_val["missing_classes"]))
            if cov_train["missing_classes"]:
                warnings.append(
                    "train_missing_classes: " +
                    ",".join(cov_train["missing_classes"]))
            if cov_test["missing_classes"]:
                warnings.append(
                    "held_out_test_missing_classes: " +
                    ",".join(cov_test["missing_classes"]))
            if cov_val["n_instances"] == 0:
                warnings.append("empty_validation_set")
            held_ids = [str(records[i]["instance_id"]) for i in test_indices]
            fold = {
                "fold": int(env_idx),
                "test_env": int(env_idx),
                "protocol": protocol,
                "dataset": dataset,
                "held_out_identity": {
                    "type": "subject",
                    "subject": str(held_subject),
                    "instance_ids": held_ids,
                    "n_instances": int(len(test_indices)),
                    "present_classes": cov_test["present_classes"],
                    "missing_classes": cov_test["missing_classes"],
                },
                "train_indices": train_idx,
                "val_indices": val_idx,
                "test_indices": test_indices,
                "train_instance_ids": [str(records[i]["instance_id"])
                                       for i in train_idx],
                "val_instance_ids": [str(records[i]["instance_id"])
                                     for i in val_idx],
                "test_instance_ids": held_ids,
                "train_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in train_idx}),
                "val_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in val_idx}),
                "test_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in test_indices}),
                "class_coverage": {
                    "train": cov_train, "val": cov_val, "test": cov_test},
                "missing_classes": {
                    "train": cov_train["missing_classes"],
                    "val": cov_val["missing_classes"],
                    "test": cov_test["missing_classes"]},
                "grouping_info": ginfo,
                "warnings": warnings,
            }
            folds.append(fold)
    else:
        # Self-collected optional grouped session folds: assignments are
        # made over complete sorted sessions so each session stays in exactly
        # one fold; here we additionally split source into train/val by
        # complete session groups.
        n_folds = 5
        order = sorted(
            range(len(records)),
            key=lambda i: (str(records[i].get("class_name")),
                           _subject_key(records[i].get("subject")),
                           str(records[i].get("instance_id"))))
        fold_of = {}
        for k, i in enumerate(order):
            fold_of[i] = k % n_folds
        for fold_i in range(n_folds):
            test_indices = [i for i in range(len(records))
                            if fold_of[i] == fold_i]
            source_indices = [i for i in range(len(records))
                              if fold_of[i] != fold_i]
            train_idx, val_idx, ginfo = _select_train_val_groups(
                records, source_indices, classes, val_fraction, seed,
                group_key=group_key)
            cov_train = _class_coverage(records, train_idx, classes)
            cov_val = _class_coverage(records, val_idx, classes)
            cov_test = _class_coverage(records, test_indices, classes)
            warnings = []
            for split_name, cov in (("train", cov_train), ("val", cov_val),
                                    ("test", cov_test)):
                if cov["missing_classes"]:
                    warnings.append(
                        f"{split_name}_missing_classes: " +
                        ",".join(cov["missing_classes"]))
            fold = {
                "fold": int(fold_i),
                "test_env": int(fold_i),
                "protocol": protocol,
                "dataset": dataset,
                "held_out_identity": {
                    "type": "session_fold",
                    "fold": int(fold_i),
                    "n_folds": n_folds,
                    "instance_ids": [str(records[i]["instance_id"])
                                     for i in test_indices],
                    "n_instances": int(len(test_indices)),
                    "present_classes": cov_test["present_classes"],
                    "missing_classes": cov_test["missing_classes"],
                },
                "train_indices": train_idx,
                "val_indices": val_idx,
                "test_indices": test_indices,
                "train_instance_ids": [str(records[i]["instance_id"])
                                       for i in train_idx],
                "val_instance_ids": [str(records[i]["instance_id"])
                                     for i in val_idx],
                "test_instance_ids": [str(records[i]["instance_id"])
                                      for i in test_indices],
                "train_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in train_idx}),
                "val_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in val_idx}),
                "test_split_groups": sorted({
                    str(records[i].get("split_group",
                                       records[i]["instance_id"]))
                    for i in test_indices}),
                "class_coverage": {
                    "train": cov_train, "val": cov_val, "test": cov_test},
                "missing_classes": {
                    "train": cov_train["missing_classes"],
                    "val": cov_val["missing_classes"],
                    "test": cov_test["missing_classes"]},
                "grouping_info": ginfo,
                "warnings": warnings,
            }
            folds.append(fold)
    spec = {
        "schema": SPLIT_SCHEMA,
        "version": SPLIT_VERSION,
        "task_id": card.get("task_id"),
        "task_version": str(task_version),
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "required_instance_registration_fields": list(
            SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        "instance_registration": SPECS.instance_registration_block(dataset),
        **model_visible,
        "task_card_path": resolved_card_path,
        "task_card_sha256": card_hash,
        "dataset": str(dataset),
        "protocol": protocol,
        "unit_of_observation": "complete_instance",
        "split_group": "complete_instance_group",
        "split_group_key": group_key,
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "n_instances": int(len(records)),
        "subjects": subjects,
        "env_names": subjects,
        "classes": classes,
        "instances": instances_meta,
        "folds": folds,
        "old_window_split_compatible": False,
        "legacy_split_schema_compatible": False,
        "legacy_mapping_compatible": False,
        "note": "new instance-level complete-sequence split; indices are "
                "global instance indices into the new sequence cache order, "
                "not window indices; legacy 0.5 s split/mapping/hash are "
                "incompatible",
    }
    spec = finalize_sequence_split_spec(spec)
    return _jsonable(spec)


def _collect_groups_from_spec(spec):
    inst = {int(x["global_index"]): str(
        x.get("split_group", x.get("instance_id")))
        for x in spec.get("instances", [])}
    return inst


def validate_sequence_split_spec(spec: dict, records=None,
                                 verify_hash: bool = True) -> dict:
    """Validate new split schema, hash, row identity and leak-freedom."""
    errors = []
    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["spec is not a dict"]}
    schema = spec.get("schema")
    if schema != SPLIT_SCHEMA:
        errors.append(
            f"split schema {schema!r} != {SPLIT_SCHEMA!r}; legacy window "
            f"split schema is not compatible")
    if int(spec.get("version", -1)) != SPLIT_VERSION:
        errors.append(f"split version {spec.get('version')} != "
                      f"{SPLIT_VERSION}")
    for req in ("task_id", "task_version", "task_card_sha256", "dataset",
                "protocol", "split_group", "instances", "folds",
                "registration_schema",
                "required_instance_registration_fields",
                "instance_registration", "model_visible_duration",
                "model_visible_time_coords",
                "old_window_split_compatible"):
        if req not in spec:
            errors.append(f"missing required split field: {req}")
    if spec.get("registration_schema") != SPECS.REGISTRATION_SCHEMA:
        errors.append(
            f"split registration_schema mismatch: "
            f"{spec.get('registration_schema')!r}")
    for mv in ("model_visible_duration", "model_visible_time_coords"):
        b = spec.get(mv)
        if not isinstance(b, dict) or not isinstance(b.get("visible"), bool) \
                or not str(b.get("description", "")).strip() \
                or not str(b.get("source", "")).strip():
            errors.append(f"split {mv} must include boolean visible, "
                          f"description and source")
    if spec.get("old_window_split_compatible") is not False:
        errors.append("old_window_split_compatible must be False")
    if verify_hash:
        if "split_hash" not in spec:
            errors.append("missing split_hash")
        else:
            got = compute_split_hash(spec)
            if got != spec["split_hash"]:
                errors.append(
                    f"split_hash mismatch: stored={spec['split_hash']} "
                    f"recomputed={got}")
        for fi, f in enumerate(spec.get("folds", [])):
            if "fold_hash" not in f:
                errors.append(f"fold {fi} missing fold_hash")
            else:
                ff = {k: v for k, v in f.items() if k != "fold_hash"}
                if _stable_hash(ff) != f["fold_hash"]:
                    errors.append(f"fold {fi} fold_hash mismatch")
    n_inst = int(spec.get("n_instances", len(spec.get("instances", []))))
    if len(spec.get("instances", [])) != n_inst:
        errors.append("instances length != n_instances")
    raw_global_indices = [int(x.get("global_index", -1))
                          for x in spec.get("instances", [])]
    if len(raw_global_indices) != len(set(raw_global_indices)):
        errors.append("instances global_index contains duplicates")
    if set(raw_global_indices) != set(range(n_inst)):
        missing = sorted(set(range(n_inst)) - set(raw_global_indices))
        extra = sorted(set(raw_global_indices) - set(range(n_inst)))
        errors.append(
            f"instances global_index not complete 0..n_instances-1 "
            f"(missing={missing[:5]}, extra={extra[:5]})")
    inst_map = _collect_groups_from_spec(spec)
    inst_id_map = {int(x["global_index"]): str(x["instance_id"])
                   for x in spec.get("instances", [])}
    subj_map = {int(x["global_index"]): str(x.get("subject"))
                for x in spec.get("instances", [])}
    if records is not None:
        if len(records) != len(spec.get("instances", [])):
            errors.append(
                f"records length {len(records)} != spec instances "
                f"{len(spec.get('instances', []))}")
        else:
            for x in spec.get("instances", []):
                gi = int(x["global_index"])
                if not (0 <= gi < len(records)):
                    errors.append(f"global_index {gi} out of range for "
                                  f"records length {len(records)}")
                    continue
                r = records[gi]
                if str(r.get("instance_id")) != str(x.get("instance_id")):
                    errors.append(
                        f"row {gi} field instance_id mismatch: "
                        f"{r.get('instance_id')} vs {x.get('instance_id')}")
                if str(r.get("split_group", r.get("instance_id"))) != \
                        str(x.get("split_group")):
                    errors.append(f"row {gi} field split_group mismatch")
                if str(r.get("subject")) != str(x.get("subject")):
                    errors.append(f"row {gi} field subject mismatch")
                reg_r = SPECS.registration_fields_from_record(
                    r, spec.get("dataset"))
                for field in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                    if field == "split_group":
                        rv = str(reg_r.get(
                            field, r.get(field, r.get("instance_id"))))
                    else:
                        rv = str(r.get(field, reg_r.get(field)))
                    if rv != str(x.get(field)):
                        errors.append(
                            f"row {gi} field {field} mismatch: "
                            f"record={rv!r} vs split={x.get(field)!r}")
                if "label" in r or "class_index" in r:
                    rl = int(r.get("label", r.get("class_index")))
                    if rl != int(x.get("label")):
                        errors.append(
                            f"row {gi} field label mismatch: cache/record="
                            f"{rl} vs split={x.get('label')}")
                if r.get("class_name") is not None:
                    if str(r.get("class_name")) != str(x.get("class_name")):
                        errors.append(
                            f"row {gi} field class_name mismatch: "
                            f"{r.get('class_name')} vs {x.get('class_name')}")
    fold_summaries = []
    for fi, f in enumerate(spec.get("folds", [])):
        for key in ("train_indices", "val_indices", "test_indices",
                    "held_out_identity"):
            if key not in f:
                errors.append(f"fold {fi} missing {key}")
        sets = {side: set(int(i) for i in f.get(side + "_indices", []))
                for side in ("train", "val", "test")}
        all_idx = [int(i) for k in ("train_indices", "val_indices",
                                    "test_indices") for i in f.get(k, [])]
        if len(all_idx) != len(set(all_idx)):
            errors.append(f"fold {fi}: duplicate indices across/within sides")
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and sets[a] & sets[b]:
                    errors.append(f"fold {fi}: {a}/{b} index leakage")
        # split_group leakage (same instance/derived group crosses sides)
        group_sets = {}
        for a in ("train", "val", "test"):
            gs = set()
            for i in sets[a]:
                if i in inst_map:
                    gs.add(inst_map[i])
                elif records is not None and 0 <= i < len(records):
                    gs.add(str(records[i].get(
                        "split_group", records[i].get("instance_id"))))
            group_sets[a] = gs
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and group_sets[a] & group_sets[b]:
                    errors.append(
                        f"fold {fi}: {a}/{b} split_group leakage "
                        f"{sorted(group_sets[a] & group_sets[b])[:3]}")
        held = f.get("held_out_identity") or {}
        if spec.get("protocol") == "leave_one_subject_out":
            hs = held.get("subject")
            if hs is None:
                errors.append(f"fold {fi}: held_out_identity missing subject")
            else:
                for side in ("test",):
                    for i in sets[side]:
                        if i in subj_map and subj_map[i] != str(hs):
                            errors.append(
                                f"fold {fi}: test index {i} subject "
                                f"{subj_map[i]} != held-out {hs}")
                for side in ("train", "val"):
                    for i in sets[side]:
                        if i in subj_map and subj_map[i] == str(hs):
                            errors.append(
                                f"fold {fi}: held-out subject {hs} leaked "
                                f"into {side} index {i}")
            if held.get("instance_ids") is not None:
                ids_expected = [inst_id_map.get(i) for i in
                                sorted(sets["test"])]
                if sorted(held["instance_ids"]) != sorted(
                        [x for x in ids_expected if x is not None]):
                    errors.append(f"fold {fi}: held_out instance_ids mismatch")
        for key in ("class_coverage", "missing_classes", "warnings"):
            if key not in f:
                errors.append(f"fold {fi} missing {key}")
        # coverage recomputation from spec instances labels
        if records is not None and 0 <= fi < len(spec["folds"]):
            class_names = list(spec.get("classes", []))
            for side in ("train", "val", "test"):
                cov_counts = {c: 0 for c in class_names}
                for i in sets[side]:
                    if 0 <= i < len(records):
                        cn = str(records[i].get("class_name"))
                        if cn in cov_counts:
                            cov_counts[cn] += 1
                rec_cov = f.get("class_coverage", {}).get(side, {})
                if rec_cov and rec_cov.get("per_class_counts") != cov_counts:
                    errors.append(f"fold {fi}: {side} class coverage mismatch")
        fold_summaries.append({
            "fold": int(f.get("fold", fi)),
            "held_out_subject": held.get("subject"),
            "held_out_type": held.get("type"),
            "n_train": int(len(sets["train"])),
            "n_val": int(len(sets["val"])),
            "n_test": int(len(sets["test"])),
            "test_missing_classes": f.get("missing_classes", {}).get("test",
                                                                     []),
            "warnings": list(f.get("warnings", [])),
        })
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "schema": schema,
        "split_hash": spec.get("split_hash"),
        "n_instances": n_inst,
        "folds": fold_summaries,
    }


def _raise_binding_errors(errors):
    if errors:
        shown = errors[:80]
        suffix = (f" ... ({len(errors) - len(shown)} more errors)"
                  if len(errors) > len(shown) else "")
        raise ValueError(
            "strict split-cache binding validation failed: " +
            " | ".join(shown) + suffix)


def validate_split_against_cache(spec: dict, cache) -> dict:
    """Strictly bind a new sequence split spec to actual cache rows.

    The split is rejected with ``ValueError`` (naming the fold/row/field)
    whenever the spec is not tied to the exact rows of ``cache``.  Checks:

    * dataset, task_id, task_version and task_card_sha256 agree with the
      cache manifest (and the saved task card JSON hash when present);
    * split schema/version/hash/fold_hash are valid;
    * ``n_instances`` equals the actual number of cache rows and
      ``meta.npz`` array lengths;
    * ``instances`` global indices are complete/unique and each row's
      ``instance_id, subject, label/y, class_name, split_group`` equals the
      actual cache ``meta`` arrays row by row;
    * every fold's train/val/test indices are in range, duplicate-free and
      pairwise disjoint; ``train/val/test_instance_ids`` match the actual
      cache rows in the same order;
    * split groups (from actual cache metadata) never cross sides;
    * held-out identity is enforced from actual cache metadata: LOSO test
      rows all carry ``held_out_identity.subject``, train/val never contain
      that subject, and the subject's rows are exactly the test rows;
      session_fold held identity/lists and disjoint groups are checked;
    * recomputed per-side class coverage matches any recorded coverage.
    """
    from collections import Counter as _Counter

    errors = []
    if not isinstance(spec, dict):
        raise ValueError("strict split-cache binding validation failed: "
                         "spec is not a dict")
    # 1) schema / split hash / fold hash integrity first
    spec_val = validate_sequence_split_spec(spec, records=None,
                                            verify_hash=True)
    if not spec_val["valid"]:
        errors.extend(f"split spec: {e}" for e in spec_val["errors"])
    # 2) cache manifest / actual metadata binding
    manifest = getattr(cache, "manifest", None)
    meta = getattr(cache, "meta", None)
    if not isinstance(manifest, dict):
        errors.append("cache manifest unavailable")
        _raise_binding_errors(errors)
    if not isinstance(meta, dict):
        errors.append("cache meta arrays unavailable")
        _raise_binding_errors(errors)
    cache_dataset = getattr(cache, "dataset", manifest.get("dataset"))
    spec_dataset = spec.get("dataset")
    if str(spec_dataset) != str(cache_dataset) or \
            str(manifest.get("dataset")) != str(cache_dataset):
        errors.append(
            f"dataset mismatch: spec={spec_dataset!r} "
            f"cache={cache_dataset!r} manifest={manifest.get('dataset')!r}")
    for field in ("task_id", "task_version", "task_card_sha256"):
        spec_v = spec.get(field)
        cache_manifest_v = manifest.get(field)
        if spec_v is None or cache_manifest_v is None or \
                str(spec_v) != str(cache_manifest_v):
            errors.append(
                f"manifest field {field} mismatch: split={spec_v!r} "
                f"cache_manifest={cache_manifest_v!r}")
    if str(spec.get("registration_schema")) != str(
            manifest.get("registration_schema")) or \
            str(manifest.get("registration_schema")) != \
            SPECS.REGISTRATION_SCHEMA:
        errors.append(
            f"registration_schema mismatch: split="
            f"{spec.get('registration_schema')!r} cache_manifest="
            f"{manifest.get('registration_schema')!r}")
    for mv in ("model_visible_duration", "model_visible_time_coords"):
        sb = spec.get(mv) if isinstance(spec.get(mv), dict) else {}
        cb = manifest.get(mv) if isinstance(manifest.get(mv), dict) else {}
        if sb.get("visible") is not cb.get("visible") or \
                not isinstance(cb.get("visible"), bool):
            errors.append(
                f"{mv} split/cache manifest mismatch: "
                f"split={sb.get('visible')!r} manifest={cb.get('visible')!r}")
    # cache object task_version consistency
    cache_tv = getattr(cache, "task_version", None)
    if cache_tv is None or str(cache_tv) != str(spec.get("task_version")):
        errors.append(
            f"cache.task_version mismatch: cache={cache_tv!r} "
            f"split={spec.get('task_version')!r}")
    # saved task card file hash, if available
    card_path = manifest.get("task_card_path")
    if card_path and os.path.exists(str(card_path)):
        try:
            loaded_card = SPECS.load_task_card(str(card_path))
            recomputed = SPECS.compute_json_hash({
                k: v for k, v in loaded_card.items()
                if k not in ("task_card_hash", "task_card_validation")})
            card_hash = loaded_card.get("task_card_hash") or recomputed
            if str(card_hash) != str(spec.get("task_card_sha256")) or \
                    str(recomputed) != str(card_hash):
                errors.append(
                    f"task_card_sha256 mismatch vs saved task card "
                    f"{card_path}: split={spec.get('task_card_sha256')!r} "
                    f"card_hash={card_hash!r} recomputed={recomputed!r}")
        except Exception as exc:
            errors.append(f"failed to verify task card {card_path}: {exc}")
    # 3) n_instances and actual cache arrays
    try:
        n_cache = int(len(cache))
    except Exception:
        n_cache = int(getattr(getattr(cache, "X", None), "shape", [0])[0])
    try:
        n_spec = int(spec.get("n_instances"))
    except Exception:
        n_spec = -1
    try:
        n_manifest = int(manifest.get("n_instances"))
    except Exception:
        n_manifest = -1
    if n_spec != n_cache or n_manifest != n_cache:
        errors.append(
            f"n_instances mismatch: split={n_spec} cache_rows={n_cache} "
            f"manifest={n_manifest}")
    required_meta = ("instance_id", "subject", "y", "class_name",
                     "recording_id", "wear_condition", "session", "trial")
    missing_meta = [k for k in required_meta if k not in meta]
    if missing_meta:
        errors.append(f"cache meta.npz missing required arrays {missing_meta}")
        _raise_binding_errors(errors)
    for k in ("instance_id", "subject", "y", "class_name", "label",
              "split_group", "class_key", "recording_id", "wear_condition",
              "session", "trial"):
        if k in meta:
            try:
                if int(len(meta[k])) != n_cache:
                    errors.append(
                        f"cache meta array {k} length {len(meta[k])} != "
                        f"cache rows {n_cache}")
            except TypeError:
                errors.append(f"cache meta array {k} is not 1-D")
    bad_meta_len = [k for k in ("instance_id", "subject", "y", "class_name",
                                "label", "split_group", "class_key",
                                "recording_id", "wear_condition", "session",
                                "trial")
                    if k in meta and len(meta[k]) != n_cache]
    if bad_meta_len:
        _raise_binding_errors(errors)
    classes_manifest = [str(c) for c in manifest.get("classes", [])]
    classes_spec = [str(c) for c in spec.get("classes", [])]
    if classes_spec and not set(classes_spec).issubset(set(classes_manifest)):
        errors.append(
            f"classes mismatch: spec has classes not in cache manifest: "
            f"{sorted(set(classes_spec) - set(classes_manifest))}")
    # check y/label/class_name internal consistency of actual cache
    actual_ids = [str(x) for x in meta["instance_id"]]
    actual_subjects = [str(x) for x in meta["subject"]]
    actual_class_names = [str(x) for x in meta["class_name"]]
    actual_y = [int(x) for x in meta["y"]]
    actual_split_groups = ([str(x) for x in meta["split_group"]]
                           if "split_group" in meta else actual_ids)
    actual_registration = {
        f: [str(x) for x in meta[f]]
        for f in ("recording_id", "wear_condition", "session", "trial")
    }
    for i in range(min(n_cache, len(actual_ids), len(actual_y),
                       len(actual_class_names), len(actual_subjects))):
        if classes_spec and actual_class_names[i] not in classes_spec:
            errors.append(
                f"cache row {i}: class_name={actual_class_names[i]!r} not "
                f"in split classes {classes_spec}")
        if "label" in meta and int(meta["label"][i]) != actual_y[i]:
            errors.append(
                f"cache row {i}: meta label={int(meta['label'][i])} != "
                f"y={actual_y[i]}")
        if classes_manifest:
            if not (0 <= actual_y[i] < len(classes_manifest)):
                errors.append(
                    f"cache row {i}: y={actual_y[i]} out of range for "
                    f"classes length {len(classes_manifest)}")
            elif classes_manifest[actual_y[i]] != actual_class_names[i]:
                errors.append(
                    f"cache row {i}: y={actual_y[i]} maps to "
                    f"{classes_manifest[actual_y[i]]!r} but class_name="
                    f"{actual_class_names[i]!r}")
    # 4) spec.instances row-by-row against actual cache meta arrays
    instances = list(spec.get("instances", []))
    if len(instances) != n_cache:
        errors.append(
            f"split instances length {len(instances)} != cache rows {n_cache}")
    inst_by_gi = {}
    for pos, x in enumerate(instances):
        try:
            gi = int(x.get("global_index"))
        except Exception:
            errors.append(f"instances row {pos}: invalid global_index "
                          f"{x.get('global_index')!r}")
            continue
        if gi in inst_by_gi:
            errors.append(f"instances row {pos}: duplicate global_index {gi}")
            continue
        inst_by_gi[gi] = x
    expected_gis = set(range(n_cache))
    if set(inst_by_gi) != expected_gis:
        missing = sorted(expected_gis - set(inst_by_gi))
        extra = sorted(set(inst_by_gi) - expected_gis)
        errors.append(
            f"instances global_index coverage mismatch: missing={missing[:5]} "
            f"extra={extra[:5]}")
    n_checked = min(n_cache, len(actual_ids), len(actual_subjects),
                    len(actual_class_names), len(actual_y))
    for gi in range(n_checked):
        if gi not in inst_by_gi:
            continue
        x = inst_by_gi[gi]
        checks = (
            ("instance_id", str(x.get("instance_id")), actual_ids[gi]),
            ("subject", str(x.get("subject")), actual_subjects[gi]),
            ("class_name", str(x.get("class_name")),
             actual_class_names[gi]),
        )
        for field, spec_v, actual_v in checks:
            if spec_v != actual_v:
                errors.append(
                    f"instances row global_index={gi}: field {field} "
                    f"mismatch: split={spec_v!r} cache_actual={actual_v!r}")
        try:
            spec_label = int(x.get("label"))
        except Exception:
            spec_label = None
        if spec_label is None or spec_label != actual_y[gi]:
            errors.append(
                f"instances row global_index={gi}: field label/y mismatch: "
                f"split_label={x.get('label')!r} cache_y={actual_y[gi]!r}")
        if str(x.get("split_group")) != actual_split_groups[gi]:
            errors.append(
                f"instances row global_index={gi}: field split_group "
                f"mismatch: split={x.get('split_group')!r} "
                f"cache_actual={actual_split_groups[gi]!r}")
        if str(x.get("registration_schema")) != \
                SPECS.REGISTRATION_SCHEMA:
            errors.append(
                f"instances row global_index={gi}: registration_schema "
                f"mismatch: split={x.get('registration_schema')!r} "
                f"expected={SPECS.REGISTRATION_SCHEMA!r}")
        for field, actual_arr in actual_registration.items():
            if str(x.get(field)) != actual_arr[gi]:
                errors.append(
                    f"instances row global_index={gi}: field {field} "
                    f"mismatch: split={x.get(field)!r} "
                    f"cache_actual={actual_arr[gi]!r}")
        for field in ("model_visible_duration", "model_visible_time_coords"):
            expected_bool = bool(
                (manifest.get(field) or {}).get("visible", False))
            if not isinstance(x.get(field), bool) or \
                    bool(x.get(field)) != expected_bool:
                errors.append(
                    f"instances row global_index={gi}: field {field} "
                    f"mismatch: split={x.get(field)!r} "
                    f"expected={expected_bool!r}")
    # 5) fold-by-fold binding
    protocol = str(spec.get("protocol"))
    fold_summaries = []
    seen_folds = set()
    for fi, f in enumerate(spec.get("folds", [])):
        if not isinstance(f, dict):
            errors.append(f"fold {fi}: not a dict")
            continue
        fold_id = f.get("fold", fi)
        if fold_id in seen_folds:
            errors.append(f"fold {fi}: duplicate fold id {fold_id}")
        seen_folds.add(fold_id)
        if "dataset" in f and str(f.get("dataset")) != str(cache_dataset):
            errors.append(
                f"fold {fi}: dataset field {f.get('dataset')!r} != "
                f"{cache_dataset!r}")
        if "protocol" in f and str(f.get("protocol")) != protocol:
            errors.append(
                f"fold {fi}: protocol field {f.get('protocol')!r} != "
                f"{protocol!r}")
        side_indices = {}
        all_indices = []
        for side in ("train", "val", "test"):
            raw = f.get(side + "_indices")
            if raw is None:
                errors.append(f"fold {fi}: missing {side}_indices")
                raw = []
            try:
                idxs = [int(i) for i in raw]
            except Exception:
                errors.append(f"fold {fi}: {side}_indices not all integers")
                idxs = []
            side_indices[side] = idxs
            all_indices.extend(idxs)
            for pos, i in enumerate(idxs):
                if not (0 <= i < n_cache):
                    errors.append(
                        f"fold {fi}: {side}_indices[{pos}]={i} out of range "
                        f"[0, {n_cache})")
            c = _Counter(idxs)
            dups = sorted(i for i, n in c.items() if n > 1)
            if dups:
                errors.append(
                    f"fold {fi}: duplicate rows in {side}_indices: "
                    f"{dups[:5]}")
        if len(all_indices) != len(set(all_indices)):
            errors.append(
                f"fold {fi}: duplicate index across/within train/val/test")
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b:
                    inter = (set(side_indices[a]) &
                             set(side_indices[b]))
                    if inter:
                        errors.append(
                            f"fold {fi}: {a}/{b} index leakage rows "
                            f"{sorted(inter)[:5]}")
        valid_union = {i for i in all_indices if 0 <= i < n_cache}
        if valid_union != set(range(n_cache)):
            miss = sorted(set(range(n_cache)) - valid_union)
            errors.append(
                f"fold {fi}: train/val/test do not cover all cache rows; "
                f"missing={miss[:5]}")
        # instance id lists order-sensitive against actual cache meta
        for side in ("train", "val", "test"):
            key = side + "_instance_ids"
            if key not in f:
                errors.append(f"fold {fi}: missing {key}")
                continue
            listed = [str(x) for x in f.get(key) or []]
            idxs = side_indices[side]
            expected = [actual_ids[i] if 0 <= i < n_cache else None
                        for i in idxs]
            if len(listed) != len(idxs):
                errors.append(
                    f"fold {fi}: {key} length {len(listed)} != "
                    f"{len(idxs)}")
            for pos, (lv, ev) in enumerate(zip(listed, expected)):
                if lv != ev:
                    errors.append(
                        f"fold {fi}: {key}[{pos}] mismatch: split={lv!r} "
                        f"cache_actual={ev!r}")
                    break
        # split_group leakage using ACTUAL cache metadata
        group_sets = {
            side: {actual_split_groups[i] for i in side_indices[side]
                   if 0 <= i < n_cache}
            for side in ("train", "val", "test")
        }
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and group_sets[a] & group_sets[b]:
                    errors.append(
                        f"fold {fi}: actual split_group leakage {a}/{b} "
                        f"{sorted(group_sets[a] & group_sets[b])[:3]}")
        held = f.get("held_out_identity") or {}
        if not isinstance(held, dict):
            errors.append(f"fold {fi}: held_out_identity not a dict")
            held = {}
        test_ids = [actual_ids[i] for i in side_indices["test"]
                    if 0 <= i < n_cache]
        if held.get("instance_ids") is not None:
            held_ids = [str(x) for x in held.get("instance_ids") or []]
            if sorted(held_ids) != sorted(test_ids):
                errors.append(
                    f"fold {fi}: held_out_identity.instance_ids mismatch vs "
                    f"test rows: held={held_ids[:5]} test={test_ids[:5]}")
        if held.get("n_instances") is not None:
            if int(held.get("n_instances")) != len(side_indices["test"]):
                errors.append(
                    f"fold {fi}: held_out_identity.n_instances="
                    f"{held.get('n_instances')} != n_test="
                    f"{len(side_indices['test'])}")
        if protocol == "leave_one_subject_out":
            hs = held.get("subject")
            if hs is None:
                errors.append(
                    f"fold {fi}: held_out_identity missing subject for LOSO")
            else:
                hs = str(hs)
                if held.get("type") is not None and \
                        str(held.get("type")) != "subject":
                    errors.append(
                        f"fold {fi}: held_out_identity.type="
                        f"{held.get('type')!r} != 'subject'")
                for side in ("test",):
                    for i in side_indices[side]:
                        if 0 <= i < n_cache and \
                                actual_subjects[i] != hs:
                            errors.append(
                                f"fold {fi}: {side} row global_index={i} "
                                f"subject={actual_subjects[i]!r} != held-out "
                                f"subject {hs!r}")
                for side in ("train", "val"):
                    for i in side_indices[side]:
                        if 0 <= i < n_cache and \
                                actual_subjects[i] == hs:
                            errors.append(
                                f"fold {fi}: held-out subject {hs!r} leaked "
                                f"into {side} at row global_index={i}")
                expected_test = sorted(
                    i for i in range(n_cache)
                    if actual_subjects[i] == hs)
                if sorted(side_indices["test"]) != expected_test:
                    errors.append(
                        f"fold {fi}: test rows are not exactly all rows of "
                        f"held-out subject {hs!r}: test="
                        f"{sorted(side_indices['test'])[:5]} "
                        f"expected={expected_test[:5]}")
        elif protocol == "session_fold":
            if held.get("type") is not None and \
                    str(held.get("type")) != "session_fold":
                errors.append(
                    f"fold {fi}: session_fold held_out_identity.type="
                    f"{held.get('type')!r}")
            if held.get("fold") is not None and \
                    str(held.get("fold")) != str(fold_id):
                errors.append(
                    f"fold {fi}: held_out_identity.fold={held.get('fold')} "
                    f"!= fold id {fold_id}")
            if not group_sets["test"]:
                errors.append(f"fold {fi}: session_fold test has no groups")
            for a in ("train", "val"):
                if group_sets[a] & group_sets["test"]:
                    errors.append(
                        f"fold {fi}: session_fold test group leaked into {a}")
        # coverage cross-check from actual cache class_name
        cov = f.get("class_coverage")
        if isinstance(cov, dict):
            for side in ("train", "val", "test"):
                rec_cov = cov.get(side)
                if not isinstance(rec_cov, dict):
                    continue
                expected_counts = {
                    str(c): int(sum(
                        1 for i in side_indices[side]
                        if 0 <= i < n_cache and
                        actual_class_names[i] == str(c)))
                    for c in classes_spec}
                got_counts = rec_cov.get("per_class_counts")
                if got_counts is not None:
                    got_norm = {str(k): int(v) for k, v in
                                got_counts.items()}
                    if got_norm != expected_counts:
                        errors.append(
                            f"fold {fi}: {side} class coverage mismatch: "
                            f"recorded={got_norm} cache_actual="
                            f"{expected_counts}")
                missing_rec = rec_cov.get("missing_classes")
                if missing_rec is not None:
                    exp_missing = [c for c, n in expected_counts.items()
                                   if n == 0]
                    if sorted(str(x) for x in missing_rec) != \
                            sorted(exp_missing):
                        errors.append(
                            f"fold {fi}: {side} missing_classes mismatch")
        fold_summaries.append({
            "fold": int(fold_id) if isinstance(fold_id, (int, np.integer))
            else fold_id,
            "held_out_identity": held.get("subject",
                                          held.get("type")),
            "n_train": len(side_indices["train"]),
            "n_val": len(side_indices["val"]),
            "n_test": len(side_indices["test"]),
            "fold_hash": f.get("fold_hash"),
        })
    _raise_binding_errors(errors)
    return {
        "valid": True,
        "dataset": str(cache_dataset),
        "task_id": str(spec.get("task_id")),
        "task_version": str(spec.get("task_version")),
        "task_card_sha256": str(spec.get("task_card_sha256")),
        "split_schema": spec.get("schema"),
        "split_hash": spec.get("split_hash"),
        "cache_manifest_sha256": manifest.get("manifest_sha256"),
        "cache_target_T": getattr(cache, "target_T", None),
        "n_instances": int(n_cache),
        "n_folds": len(fold_summaries),
        "folds": fold_summaries,
        "row_level_binding_verified": True,
        "held_out_identity_verified": True,
        "instance_id_order_verified": True,
        "registration_fields_verified": True,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "model_visible_duration_visible": bool(
            (manifest.get("model_visible_duration") or {}).get(
                "visible", False)),
        "model_visible_time_coords_visible": bool(
            (manifest.get("model_visible_time_coords") or {}).get(
                "visible", False)),
    }


def load_bound_sequence_split(path: str, cache, verify: bool = True) -> dict:
    """Load a split spec and strictly verify it is bound to ``cache``."""
    spec = load_sequence_split_spec(path, verify=verify)
    validate_split_against_cache(spec, cache)
    return spec


def save_sequence_split_spec(path: str, spec: dict) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out = finalize_sequence_split_spec(spec)
    validation = validate_sequence_split_spec(out)
    if not validation["valid"]:
        raise ValueError(f"Invalid split spec: {validation['errors']}")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(out), f, ensure_ascii=False, indent=2)
    return out


def load_sequence_split_spec(path: str, verify: bool = True,
                             records=None, cache=None) -> dict:
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if spec.get("schema") != SPLIT_SCHEMA:
        raise ValueError(
            f"{path}: schema {spec.get('schema')!r} is not "
            f"{SPLIT_SCHEMA!r}; legacy 0.5 s window split files are "
            f"incompatible with the complete-sequence protocol")
    if verify:
        got = compute_split_hash(spec)
        if got != spec.get("split_hash"):
            raise ValueError(f"{path}: split_hash mismatch: stored="
                             f"{spec.get('split_hash')} recomputed={got}")
        validation = validate_sequence_split_spec(spec, records=records,
                                                  verify_hash=True)
        if not validation["valid"]:
            raise ValueError(f"{path}: invalid split spec: "
                             f"{validation['errors']}")
    if cache is not None:
        # Always enforce the strict cache-row binding even if verify=False
        # was passed for hash checking; callers must not bypass it.
        validate_split_against_cache(spec, cache)
    return spec


def split_summary_rows(spec: dict) -> list:
    rows = []
    for f in spec.get("folds", []):
        held = f.get("held_out_identity") or {}
        rows.append({
            "dataset": spec.get("dataset"),
            "task_version": spec.get("task_version"),
            "fold": f.get("fold"),
            "held_out_type": held.get("type"),
            "held_out_identity": (held.get("subject")
                                  if held.get("subject") is not None
                                  else f"session_fold_{held.get('fold')}"),
            "n_train": len(f.get("train_indices", [])),
            "n_val": len(f.get("val_indices", [])),
            "n_test": len(f.get("test_indices", [])),
            "train_missing_classes": ",".join(
                f.get("missing_classes", {}).get("train", [])),
            "val_missing_classes": ",".join(
                f.get("missing_classes", {}).get("val", [])),
            "test_missing_classes": ",".join(
                f.get("missing_classes", {}).get("test", [])),
            "warnings": " ; ".join(f.get("warnings", [])),
            "fold_hash": f.get("fold_hash"),
            "split_hash": spec.get("split_hash"),
        })
    return rows


def write_split_summary_csv(path: str, specs) -> None:
    rows = []
    for spec in specs:
        rows.extend(split_summary_rows(spec))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
