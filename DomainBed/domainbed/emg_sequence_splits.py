"""Instance-level complete-trial splits for EMG full-sequence HAR.

Outer protocol: leave-one-subject-out (LOSO) over healthy subjects S1-S24
(24 folds primary) and over complete-four-class S1-S17 (17 folds sensitivity);
S25 patient is excluded.  Source-domain train/val are deterministic
class-stratified grouped splits of complete trial instances (split_group =
instance_id).  All physical objects, treatments, encoders, probes, PCA,
clustering and binning inherit the same outer fold; test subject trials are
never used for fitting, early stopping, hyperparameter or adaptation-parameter
selection.

Schema field names follow the tactile complete-sequence instance split
(``tactile_sequence_splits.py``) with EMG-specific schema identifiers and
instance registration conventions.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import OrderedDict

import numpy as np

from domainbed import emg_sequence_specs as SPECS

SPLIT_SCHEMA = SPECS.SPLIT_SCHEMA
SPLIT_VERSION = SPECS.SPLIT_VERSION


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _stable_hash(obj) -> str:
    blob = json.dumps(_jsonable(obj), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def compute_split_hash(spec: dict) -> str:
    payload = {k: v for k, v in spec.items()
               if k not in ("split_hash",)}
    return _stable_hash(payload)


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


def _subject_key(s):
    try:
        return (0, int(str(s).lstrip("S")))
    except (TypeError, ValueError):
        return (1, str(s))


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
            train_indices.extend(idxs)
    return sorted(train_indices), sorted(val_indices), {
        "group_key": group_key,
        "n_groups_total": len(groups),
        "n_train_groups": len(train_groups),
        "n_val_groups": len(val_groups),
        "stratified_by": "class_name",
        "selection_seed": int(seed),
        "selection_policy": (
            "deterministic class-stratified grouped split; whole complete "
            "trial/instance groups only"),
    }


def build_emg_split_spec(records, *, scope: str = "s1_s24",
                         task_card: dict | None = None,
                         task_card_path: str | None = None,
                         task_card_sha256: str | None = None,
                         seed: int = 0,
                         val_fraction: float = 0.2,
                         group_key: str = "split_group",
                         cache_dir: str | None = None,
                         cache_manifest_sha256: str | None = None,
                         instance_metadata_file: str | None = None,
                         allow_partial_scope: bool = False) -> dict:
    """Build instance-level LOSO split spec over cache record order."""
    records = list(records)
    if not records:
        raise ValueError("no records for split spec")
    classes = []
    for r in records:
        cn = str(r.get("class_name"))
        if cn and cn not in classes:
            classes.append(cn)
    # Preserve registry class order regardless of row order.
    classes = [c for c in SPECS.ACTION_CONDITIONS if c in classes] + \
              [c for c in classes if c not in SPECS.ACTION_CONDITIONS]
    if scope not in ("s1_s24", "s1_s17"):
        raise ValueError(f"unknown scope {scope!r}")
    scope_subjects = (list(SPECS.HEALTHY_MAIN_SUBJECTS)
                      if scope == "s1_s24"
                      else list(SPECS.COMPLETE_FOUR_CLASS_SUBJECTS))
    scope_set = {f"S{s}" for s in scope_subjects}
    ids = [str(r["instance_id"]) for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate instance_id in records")
    # Validate label mapping consistency.
    for i, r in enumerate(records):
        cond = str(r.get("condition"))
        if cond not in SPECS.ACTION_CONDITIONS:
            raise ValueError(f"row {i}: non-action condition {cond!r}")
        if int(r.get("label", r.get("label_id", -1))) != \
                int(SPECS.LABEL_MAP[cond]):
            raise ValueError(f"row {i}: label mismatch for {cond}")
        if int(r.get("tactile_label_id", -1)) != \
                int(SPECS.TACTILE_LABEL_ID_BY_EMG_NAME[cond]):
            raise ValueError(f"row {i}: tactile_label_id mismatch")
        if str(r.get("subject")) not in scope_set and \
                str(r.get("subject")) not in {f"S{s}" for s in
                                              SPECS.HEALTHY_MAIN_SUBJECTS}:
            raise ValueError(f"row {i}: unexpected subject {r.get('subject')}")
    subjects = sorted({str(r.get("subject")) for r in records
                       if str(r.get("subject")) in scope_set},
                      key=_subject_key)
    if not allow_partial_scope:
        if scope == "s1_s24" and len(subjects) != 24:
            raise ValueError(f"s1_s24 scope expected 24 subjects, got "
                             f"{len(subjects)}")
        if scope == "s1_s17" and len(subjects) != 17:
            raise ValueError(f"s1_s17 scope expected 17 subjects, got "
                             f"{len(subjects)}")

    reg_block = SPECS.instance_registration_block(SPECS.DATASET)
    model_visible = SPECS.model_visible_information_block()
    instances_meta = []
    for i, r in enumerate(records):
        reg = SPECS.registration_fields_from_record(r)
        instances_meta.append({
            "global_index": int(i),
            "instance_id": str(r.get("instance_id")),
            "split_group": str(reg.get("split_group",
                                       r.get("split_group",
                                             r.get("instance_id")))),
            "subject": str(r.get("subject")),
            "condition": str(r.get("condition")),
            "label": int(r.get("label", r.get("label_id", -1))),
            "label_name": str(r.get("label_name",
                                    r.get("class_name"))),
            "tactile_label_id": int(r.get("tactile_label_id", -1)),
            "class_name": str(r.get("class_name")),
            "class_key": str(r.get("class_key")),
            "in_scope": bool(str(r.get("subject")) in scope_set),
            "registration_schema": reg.get("registration_schema"),
            "recording_id": reg.get("recording_id"),
            "wear_condition": reg.get("wear_condition"),
            "session": reg.get("session"),
            "trial": reg.get("trial"),
            "wear_condition_separately_recorded":
                reg.get("wear_condition_separately_recorded"),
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

    scope_indices = [i for i, r in enumerate(records)
                     if str(r.get("subject")) in scope_set]
    excluded_from_scope_indices = [i for i, r in enumerate(records)
                                   if str(r.get("subject")) not in scope_set]
    folds = []
    for env_idx, held_subject in enumerate(subjects):
        test_indices = [int(i) for i in scope_indices
                        if str(records[i].get("subject")) == held_subject]
        source_indices = [int(i) for i in scope_indices
                          if str(records[i].get("subject")) != held_subject]
        train_idx, val_idx, ginfo = _select_train_val_groups(
            records, source_indices, classes, val_fraction, seed,
            group_key=group_key)
        cov_train = _class_coverage(records, train_idx, classes)
        cov_val = _class_coverage(records, val_idx, classes)
        cov_test = _class_coverage(records, test_indices, classes)
        warnings = []
        for side, cov in (("train", cov_train), ("val", cov_val),
                          ("test", cov_test)):
            if cov["missing_classes"]:
                warnings.append(
                    f"{side}_missing_classes: " +
                    ",".join(cov["missing_classes"]))
        if cov_val["n_instances"] == 0:
            warnings.append("empty_validation_set")
        held_ids = [str(records[i]["instance_id"]) for i in test_indices]
        fold = {
            "fold": int(env_idx),
            "test_env": int(env_idx),
            "protocol": "leave_one_subject_out",
            "dataset": SPECS.DATASET,
            "scope": scope,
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
            "class_coverage": {"train": cov_train, "val": cov_val,
                               "test": cov_test},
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
        "task_id": SPECS.TASK_ID,
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "registration_schema": SPECS.REGISTRATION_SCHEMA,
        "required_instance_registration_fields": list(
            SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS),
        "instance_registration": reg_block,
        **model_visible,
        "task_card_path": task_card_path,
        "task_card_sha256": task_card_sha256 or (
            SPECS.task_card_hash_of(task_card) if task_card else None),
        "dataset": SPECS.DATASET,
        "protocol": "leave_one_subject_out",
        "scope": scope,
        "scope_subjects": subjects,
        "excluded_from_scope_subjects": sorted(
            {str(r.get("subject")) for r in records
             if str(r.get("subject")) not in scope_set}, key=_subject_key),
        "excluded_from_scope_indices": excluded_from_scope_indices,
        "unit_of_observation": "complete_instance",
        "split_group": "complete_instance_group",
        "split_group_key": group_key,
        "identity_readout_scope": "source_val",
        "source_val_definition": (
            "source-domain deterministic class-stratified grouped split "
            "(val_fraction=%.3f) of complete trials; used for encoder "
            "reconstruction checkpoint selection and source-val identity/"
            "action/attribute readout analysis; outer test subject never in "
            "source train/val" % float(val_fraction)),
        "seed": int(seed),
        "val_fraction": float(val_fraction),
        "n_instances": int(len(records)),
        "n_scope_instances": int(len(scope_indices)),
        "subjects": subjects,
        "env_names": subjects,
        "classes": classes,
        "instances": instances_meta,
        "folds": folds,
        "old_window_split_compatible": False,
        "legacy_split_schema_compatible": False,
        "legacy_mapping_compatible": False,
        "split_hash": None,
        "cache_dir": cache_dir,
        "cache_manifest_sha256": cache_manifest_sha256,
        "instance_metadata_file": instance_metadata_file,
        "note": (
            "instance-level complete-trial LOSO split; global indices index "
            "the EMG complete-sequence component cache row order (92 healthy "
            "action trials); legacy 0.5 s window splits/hashes are "
            "incompatible; S25 excluded and recorded in task card"),
    }
    spec = _jsonable(finalize_sequence_split_spec(spec))
    return spec


def validate_emg_split_spec(spec: dict, records=None,
                            verify_hash: bool = True) -> dict:
    errors = []
    if not isinstance(spec, dict):
        return {"valid": False, "errors": ["spec is not dict"]}
    if spec.get("schema") != SPLIT_SCHEMA:
        errors.append(f"schema mismatch {spec.get('schema')!r}")
    if int(spec.get("version", -1)) != SPLIT_VERSION:
        errors.append("version mismatch")
    for req in ("task_id", "task_version", "task_card_sha256", "dataset",
                "protocol", "split_group", "instances", "folds",
                "registration_schema",
                "required_instance_registration_fields",
                "instance_registration",
                "model_visible_duration", "model_visible_time_coords",
                "old_window_split_compatible", "scope", "identity_readout_scope"):
        if req not in spec or spec.get(req) is None:
            errors.append(f"missing required split field: {req}")
    if spec.get("old_window_split_compatible") is not False:
        errors.append("old_window_split_compatible must be False")
    if spec.get("identity_readout_scope") != "source_val":
        errors.append("identity_readout_scope must be source_val")
    if verify_hash:
        if "split_hash" not in spec:
            errors.append("missing split_hash")
        else:
            got = compute_split_hash(spec)
            if got != spec["split_hash"]:
                errors.append(
                    f"split_hash mismatch stored={spec['split_hash']} "
                    f"recomputed={got}")
        for fi, f in enumerate(spec.get("folds", [])):
            if "fold_hash" not in f:
                errors.append(f"fold {fi} missing fold_hash")
            elif _stable_hash({k: v for k, v in f.items()
                               if k != "fold_hash"}) != f["fold_hash"]:
                errors.append(f"fold {fi} fold_hash mismatch")
    n_inst = int(spec.get("n_instances", -1))
    if len(spec.get("instances", [])) != n_inst:
        errors.append("instances length != n_instances")
    inst_by_idx = {int(x["global_index"]): x
                   for x in spec.get("instances", [])}
    if set(inst_by_idx) != set(range(n_inst)):
        errors.append("instances global_index not complete 0..n-1")
    if records is not None:
        if len(records) != n_inst:
            errors.append(f"records len {len(records)} != n_instances {n_inst}")
        else:
            for x in spec.get("instances", []):
                gi = int(x["global_index"])
                r = records[gi]
                if str(r.get("instance_id")) != str(x.get("instance_id")):
                    errors.append(f"row {gi} instance_id mismatch")
                if str(r.get("split_group", r.get("instance_id"))) != \
                        str(x.get("split_group")):
                    errors.append(f"row {gi} split_group mismatch")
                if str(r.get("subject")) != str(x.get("subject")):
                    errors.append(f"row {gi} subject mismatch")
                reg = SPECS.registration_fields_from_record(r)
                for field in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                    rv = str(reg.get(field, r.get(field,
                                                  r.get("instance_id"))))
                    if rv != str(x.get(field)):
                        errors.append(f"row {gi} field {field} mismatch")
                if "label" in r and int(r["label"]) != int(x["label"]):
                    errors.append(f"row {gi} label mismatch")
                if r.get("class_name") is not None and \
                        str(r.get("class_name")) != str(x.get("class_name")):
                    errors.append(f"row {gi} class_name mismatch")
                if int(r.get("tactile_label_id", -1)) != \
                        int(x.get("tactile_label_id", -1)):
                    errors.append(f"row {gi} tactile_label_id mismatch")
    scope_subjects = set(spec.get("scope_subjects", []))
    fold_summaries = []
    for fi, f in enumerate(spec.get("folds", [])):
        for key in ("train_indices", "val_indices", "test_indices",
                    "held_out_identity", "fold_hash"):
            if key not in f:
                errors.append(f"fold {fi} missing {key}")
        sets = {side: set(int(i) for i in f.get(side + "_indices", []))
                for side in ("train", "val", "test")}
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and sets[a] & sets[b]:
                    errors.append(f"fold {fi}: {a}/{b} index leakage")
        all_i = [int(i) for k in ("train_indices", "val_indices",
                                  "test_indices")
                 for i in f.get(k, [])]
        if len(all_i) != len(set(all_i)):
            errors.append(f"fold {fi}: duplicate indices")
        # split_group leakage
        gsets = {}
        for a in ("train", "val", "test"):
            gs = set()
            for i in sets[a]:
                if i in inst_by_idx:
                    gs.add(str(inst_by_idx[i]["split_group"]))
                elif records is not None and 0 <= i < len(records):
                    gs.add(str(records[i].get(
                        "split_group", records[i].get("instance_id"))))
            gsets[a] = gs
        for a in ("train", "val", "test"):
            for b in ("train", "val", "test"):
                if a < b and gsets[a] & gsets[b]:
                    errors.append(f"fold {fi}: {a}/{b} split_group leakage")
        held = f.get("held_out_identity") or {}
        hs = held.get("subject")
        if spec.get("protocol") == "leave_one_subject_out":
            if hs is None:
                errors.append(f"fold {fi}: missing held_out subject")
            else:
                if str(hs) not in scope_subjects:
                    errors.append(f"fold {fi}: held_out subject {hs} not in "
                                  f"scope subjects")
                # check every test row subject == hs and train/val not hs
                for side in ("test",):
                    for i in sets[side]:
                        if i in inst_by_idx and \
                                str(inst_by_idx[i]["subject"]) != str(hs):
                            errors.append(
                                f"fold {fi}: test index {i} subject != {hs}")
                for side in ("train", "val"):
                    for i in sets[side]:
                        if i in inst_by_idx and \
                                str(inst_by_idx[i]["subject"]) == str(hs):
                            errors.append(
                                f"fold {fi}: held-out subject {hs} leaked "
                                f"into {side}")
                # every in-scope row of held-out subject must be test
                expected_test = sorted(
                    i for i, x in inst_by_idx.items()
                    if str(x.get("subject")) == str(hs)
                    and str(x.get("subject")) in scope_subjects)
                if sorted(sets["test"]) != expected_test:
                    errors.append(
                        f"fold {fi}: test indices do not equal all in-scope "
                        f"rows of held-out subject {hs}")
                # no out-of-scope rows in any side
                for side in ("train", "val", "test"):
                    for i in sets[side]:
                        if i in inst_by_idx and \
                                str(inst_by_idx[i]["subject"]) not in \
                                scope_subjects:
                            errors.append(
                                f"fold {fi}: out-of-scope subject row {i} "
                                f"in {side}")
                if held.get("instance_ids") is not None:
                    exp_ids = [inst_by_idx[i]["instance_id"]
                               for i in sorted(sets["test"])
                               if i in inst_by_idx]
                    if sorted(held["instance_ids"]) != sorted(exp_ids):
                        errors.append(f"fold {fi}: held_out instance_ids "
                                      f"mismatch")
        for key in ("class_coverage", "missing_classes", "warnings"):
            if key not in f:
                errors.append(f"fold {fi} missing {key}")
        if records is not None:
            class_names = list(spec.get("classes", []))
            for side in ("train", "val", "test"):
                cnt = {c: 0 for c in class_names}
                for i in sets[side]:
                    if 0 <= i < len(records):
                        cn = str(records[i].get("class_name"))
                        if cn in cnt:
                            cnt[cn] += 1
                rec_cov = f.get("class_coverage", {}).get(side, {})
                if rec_cov and rec_cov.get("per_class_counts") != cnt:
                    errors.append(f"fold {fi}: {side} class coverage mismatch")
        fold_summaries.append({
            "fold": int(f.get("fold", fi)),
            "held_out_subject": hs,
            "n_train": int(len(sets["train"])),
            "n_val": int(len(sets["val"])),
            "n_test": int(len(sets["test"])),
            "test_missing_classes":
                f.get("missing_classes", {}).get("test", []),
            "warnings": list(f.get("warnings", [])),
        })
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "schema": spec.get("schema"),
        "split_hash": spec.get("split_hash"),
        "n_instances": n_inst,
        "scope": spec.get("scope"),
        "n_folds": len(spec.get("folds", [])),
        "folds": fold_summaries,
    }


def validate_split_against_cache(spec: dict, cache, verify_hash=True) -> dict:
    errors = []
    sv = validate_emg_split_spec(spec, records=cache.instances,
                                 verify_hash=verify_hash)
    errors.extend(sv["errors"])
    if cache.manifest.get("task_card_sha256") != spec.get("task_card_sha256"):
        errors.append("task_card_sha256 cache/split mismatch")
    if int(cache.manifest.get("n_instances", -1)) != \
            int(spec.get("n_instances", -2)):
        errors.append("cache n_instances mismatch")
    if cache.manifest.get("task_version") != spec.get("task_version"):
        errors.append("task_version mismatch")
    if spec.get("cache_manifest_sha256") and \
            spec["cache_manifest_sha256"] != cache.manifest.get(
                "manifest_sha256"):
        errors.append("cache manifest sha256 mismatch")
    # meta.npz row-level checks
    ids = [str(x) for x in np.asarray(cache.meta["instance_id"]).tolist()]
    for side_key, meta_key in (("instance_id", "instance_id"),
                               ("subject", "subject"),
                               ("class_name", "class_name"),
                               ("split_group", "split_group")):
        if meta_key not in cache.meta:
            errors.append(f"cache meta missing {meta_key}")
            continue
        vals = [str(x) for x in np.asarray(cache.meta[meta_key]).tolist()]
        if len(vals) != len(spec.get("instances", [])):
            errors.append(f"cache meta length mismatch for {meta_key}")
        else:
            for i, x in enumerate(spec.get("instances", [])):
                if int(x["global_index"]) == i and vals[i] != str(x[side_key]):
                    errors.append(f"cache meta {meta_key} row {i} mismatch")
    if "y" in cache.meta:
        y = [int(v) for v in np.asarray(cache.meta["y"]).tolist()]
        for i, x in enumerate(spec.get("instances", [])):
            if y[i] != int(x["label"]):
                errors.append(f"cache meta y row {i} mismatch")
    for fold in spec.get("folds", []):
        for side in ("train", "val", "test"):
            for i in fold.get(f"{side}_indices", []):
                if not (0 <= int(i) < len(ids)):
                    errors.append(f"fold {fold['fold']} {side} index {i} "
                                  f"out of range")
    if errors:
        raise ValueError("EMG split-cache binding validation failed: " +
                         " | ".join(errors[:80]))
    return {
        "valid": True,
        "dataset": spec.get("dataset"),
        "scope": spec.get("scope"),
        "task_version": spec.get("task_version"),
        "task_card_sha256": spec.get("task_card_sha256"),
        "split_hash": spec.get("split_hash"),
        "cache_manifest_sha256": cache.manifest.get("manifest_sha256"),
        "row_level_binding_verified": True,
        "n_folds": len(spec.get("folds", [])),
    }


def load_emg_split(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_emg_split_spec(path: str, spec: dict) -> dict:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(spec), f, ensure_ascii=False, indent=2)
    return spec


def split_summary_rows(spec: dict) -> list[dict]:
    rows = []
    for f in spec.get("folds", []):
        final = f.get("missing_classes", {}).get("test", [])
        rows.append({
            "dataset": spec.get("dataset"),
            "scope": spec.get("scope"),
            "split_hash": spec.get("split_hash"),
            "fold": int(f["fold"]),
            "held_out_subject":
                (f.get("held_out_identity") or {}).get("subject"),
            "n_train": len(f.get("train_indices", [])),
            "n_val": len(f.get("val_indices", [])),
            "n_test": len(f.get("test_indices", [])),
            "n_train_classes_present": len(
                f["class_coverage"]["train"]["present_classes"]),
            "n_val_classes_present": len(
                f["class_coverage"]["val"]["present_classes"]),
            "n_test_classes_present": len(
                f["class_coverage"]["test"]["present_classes"]),
            "test_missing_classes": ",".join(final),
            "warnings": "|".join(f.get("warnings", [])),
        })
    return rows


def write_split_summary_csv(path: str, specs) -> None:
    rows = []
    for spec in (specs.values() if isinstance(specs, dict) else specs):
        rows.extend(split_summary_rows(spec))
    if not rows:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
