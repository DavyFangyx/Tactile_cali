"""Common-subset before/after evaluation for component experiments.

Implements the second-stage paired protocol on identical supports:

* For each component before (N0) and a treatment after, first compute the
  common evaluable/trainable instance set per split side (train/val/test):
  both branches must have evaluable treatment status (``applied``,
  ``identity``, ``degenerate``), available length adaptation and usable
  encoder input (finite on valid support, non-empty valid support).  Missing
  references / not-applicable / invalid / adaptation-unavailable instances are
  excluded from the common subset and recorded with reason counts.
* Both branch encoders are fitted on exactly the same common source-train
  instance list with the same template, budget and seed; encoder checkpoint
  selection uses the same common source-val reconstruction loss.  Encoders are
  frozen before readouts; linear (main) and optional small MLP readouts are
  fitted on the common source-train split, selected on common source-val CE,
  and evaluated on common source-val and common outer-test instances.  Test
  labels are never used for encoder fitting, checkpoint selection or readout
  fitting/selection.
* Identity treatments (N0 and any treatment whose output status is identity
  with numerically identical arrays on the common support) reuse the before
  encoder/readout result and record the numeric consistency check.
* If the common train, val or test subset is empty, the combo is explicitly
  marked ``insufficient_data`` with skip reasons and no finite metrics.
"""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter, OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_treatments as TT

DEFAULT_READOUT_CONFIG = {
    "type": "linear_probe_on_frozen_component_embedding_equal_instance_ce",
    "steps": 300,
    "lr": 0.05,
    "weight_decay": 1e-2,
    "eval_every": 25,
    "seed": 0,
    "selection": "common_source_val_ce",
    "encoder_frozen": True,
    "nonlinear_readout": True,
    "mlp_hidden": 16,
    "mlp_steps": 300,
    "mlp_lr": 0.05,
    "labels_used_for_test": False,
    "no_input_prior_source": "common_source_train_labels",
}

SIDES = ("train", "val", "test")


def merge_readout_config(config: dict | None = None) -> dict:
    out = copy.deepcopy(DEFAULT_READOUT_CONFIG)
    if config:
        for k, v in dict(config).items():
            out[k] = v
    return out


def _sha256_ids(ids) -> str:
    blob = json.dumps([str(x) for x in ids], ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _entry_order_key(entry):
    gi = entry.get("global_index")
    try:
        gi = int(gi)
    except (TypeError, ValueError):
        gi = 10 ** 18
    return (gi, str(entry.get("instance_id")))


def entry_evaluability(entry: dict | None):
    """Return (usable, reasons) for one branch entry."""
    if entry is None:
        return False, ["missing_entry"]
    reasons = []
    status = entry.get("treatment_status")
    if status not in TT.EVALUABLE_TREATMENT_STATUSES:
        reasons.append(f"treatment_status:{status}")
    if not bool(entry.get("adapted_available", False)):
        reasons.append(
            "adapted_unavailable:" + str(
                entry.get("adaptation_status") or "unknown"))
    if "encoder_data_usable" in entry and \
            not bool(entry.get("encoder_data_usable")):
        reasons.append("encoder_data_unusable:" + str(
            entry.get("encoder_reason") or entry.get("feature_reason") or
            "unknown"))
    if entry.get("encoder_array") is None:
        reasons.append("encoder_array_missing:" + str(
            entry.get("encoder_reason") or entry.get("feature_reason") or
            "missing"))
    return len(reasons) == 0, reasons


def _summarize_side(side, before_side, after_side, common_ids,
                    before_usable_ids, after_usable_ids,
                    before_reasons_by_id, after_reasons_by_id,
                    expected_n=None):
    n_before = len(before_side)
    n_after = len(after_side)
    n_common = len(common_ids)
    b_usable = len(before_usable_ids)
    a_usable = len(after_usable_ids)
    b_usable_set = set(before_usable_ids)
    a_usable_set = set(after_usable_ids)
    common_set = set(common_ids)
    before_only = sorted(b_usable_set - a_usable_set)
    after_only = sorted(a_usable_set - b_usable_set)
    before_excl = Counter()
    for e in before_side:
        if e["instance_id"] not in b_usable_set:
            for r in before_reasons_by_id.get(e["instance_id"], []):
                before_excl[r] += 1
    after_excl = Counter()
    for e in after_side:
        if e["instance_id"] not in a_usable_set:
            for r in after_reasons_by_id.get(e["instance_id"], []):
                after_excl[r] += 1
    common_excl = Counter()
    for r, c in before_excl.items():
        common_excl[f"before_unusable:{r}"] += c
    for r, c in after_excl.items():
        common_excl[f"after_unusable:{r}"] += c
    if before_only:
        common_excl["before_only_usable_after_unusable"] += len(before_only)
    if after_only:
        common_excl["after_only_usable_before_unusable"] += len(after_only)
    return {
        "side": side,
        "n_before_entries": int(n_before),
        "n_after_entries": int(n_after),
        "n_expected_side": (int(expected_n) if expected_n is not None
                            else None),
        "n_before_usable": int(b_usable),
        "n_after_usable": int(a_usable),
        "n_common": int(n_common),
        "n_before_only_usable": int(len(before_only)),
        "n_after_only_usable": int(len(after_only)),
        "common_coverage_of_side_entries": (
            float(n_common / n_before) if n_before else None),
        "common_coverage_of_expected_split": (
            float(n_common / int(expected_n))
            if expected_n not in (None, 0) else None),
        "common_coverage_of_before_usable": (
            float(n_common / b_usable) if b_usable else None),
        "common_coverage_of_after_usable": (
            float(n_common / a_usable) if a_usable else None),
        "common_ids_hash": _sha256_ids(common_ids),
        "before_usable_ids_hash": _sha256_ids(before_usable_ids),
        "after_usable_ids_hash": _sha256_ids(after_usable_ids),
        "before_equals_after_common_support": True,
        "before_exclusion_reason_counts": dict(before_excl),
        "after_exclusion_reason_counts": dict(after_excl),
        "common_exclusion_reason_counts": dict(common_excl),
    }


def common_subsets(before_entries, after_entries, sides=SIDES,
                   expected_side_counts: dict | None = None):
    """Compute common usable/evaluable instance subsets for before/after.

    Returns per-side common ids, maps and JSON-safe summary (counts, coverage,
    exclusion reason counts, indices hashes).  Order is canonical by
    ``(global_index, instance_id)`` and identical for both branches.
    """
    out = {"sides": OrderedDict(), "common_ids_by_side": OrderedDict()}
    expected_side_counts = dict(expected_side_counts or {})
    for side in sides:
        before_side = sorted(
            [e for e in before_entries
             if str(e.get("split_side")) == str(side)],
            key=_entry_order_key)
        after_side = sorted(
            [e for e in after_entries
             if str(e.get("split_side")) == str(side)],
            key=_entry_order_key)
        before_map = {str(e["instance_id"]): e for e in before_side}
        after_map = {str(e["instance_id"]): e for e in after_side}
        before_reasons_by_id = {}
        before_usable_ids = []
        for e in before_side:
            ok, reasons = entry_evaluability(e)
            before_reasons_by_id[str(e["instance_id"])] = reasons
            if ok:
                before_usable_ids.append(str(e["instance_id"]))
        after_reasons_by_id = {}
        after_usable_ids = []
        for e in after_side:
            ok, reasons = entry_evaluability(e)
            after_reasons_by_id[str(e["instance_id"])] = reasons
            if ok:
                after_usable_ids.append(str(e["instance_id"]))
        after_usable_set = set(after_usable_ids)
        # Preserve canonical before-entry order (which equals canonical order
        # when both sides use global_index ordering).
        common_ids = []
        seen = set()
        for e in before_side:
            iid = str(e["instance_id"])
            if iid in after_usable_set and iid not in seen:
                common_ids.append(iid)
                seen.add(iid)
        # If an instance is present only in after side (should not happen for
        # paired entries), do not include it.
        common_ids = sorted(
            common_ids,
            key=lambda iid: _entry_order_key(before_map[iid]))
        before_usable_sorted = sorted(
            before_usable_ids,
            key=lambda iid: _entry_order_key(before_map[iid]))
        after_usable_sorted = sorted(
            after_usable_ids,
            key=lambda iid: _entry_order_key(after_map[iid]))
        summary = _summarize_side(
            side, before_side, after_side, common_ids,
            before_usable_sorted, after_usable_sorted,
            before_reasons_by_id, after_reasons_by_id,
            expected_n=expected_side_counts.get(side))
        summary["n_before_equals_after_entries"] = (
            len(before_side) == len(after_side))
        out["sides"][side] = {
            "before_side": before_side,
            "after_side": after_side,
            "before_map": before_map,
            "after_map": after_map,
            "before_usable_ids": before_usable_sorted,
            "after_usable_ids": after_usable_sorted,
            "common_ids": common_ids,
            "summary": summary,
        }
        out["common_ids_by_side"][side] = list(common_ids)
    # common across all sides (useful for paired processing stats)
    all_ids = []
    for side in sides:
        for iid in out["common_ids_by_side"][side]:
            if iid not in all_ids:
                all_ids.append(iid)
    out["all_common_ids"] = all_ids
    out["all_common_ids_hash"] = _sha256_ids(all_ids)
    out["summary"] = OrderedDict(
        (side, out["sides"][side]["summary"]) for side in sides)
    out["summary"]["all_common_n"] = len(all_ids)
    out["summary"]["all_common_ids_hash"] = out["all_common_ids_hash"]
    return out


# ---------------------------------------------------------------------------
# Readout (frozen encoder embedding -> linear / optional MLP probe)
# ---------------------------------------------------------------------------
def _softmax_np(logits):
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return (e / np.maximum(e.sum(axis=1, keepdims=True), 1e-300)).astype(
        np.float32)


def classification_full_metrics(y_true, probs, class_names, prior=None,
                                prior_pred=None):
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    n = int(len(y))
    if n == 0:
        return {
            "n_instances": 0, "ce": None, "accuracy": None,
            "macro_f1_present_classes": None,
            "macro_f1_all_classes_defined": None,
            "n_classes_total": len(class_names), "n_classes_present": 0,
            "class_coverage_fraction": None,
            "missing_reference_classes": "",
            "present_reference_classes": "",
            "no_input_prior_ce": None,
            "no_input_prior_accuracy": None,
            "no_input_prior_macro_f1_present_classes": None,
            "no_input_prior_missing_reference_classes": "",
            "no_input_prior_class_coverage_fraction": None,
        }
    pred = p.argmax(axis=1).astype(np.int64)
    m = BL.classification_metrics(y, pred, class_names)
    true_p = p[np.arange(n), y]
    ce = float(np.mean(-np.log(np.clip(true_p, 1e-12, 1.0))))
    cov = m["class_coverage"]
    out = {
        "n_instances": n,
        "ce": ce,
        "accuracy": float(m["accuracy"]),
        "macro_f1_present_classes": m["macro_f1_present_classes"],
        "macro_f1_all_classes_defined": m["macro_f1_all_classes_defined"],
        "n_classes_total": int(cov["n_classes_total"]),
        "n_classes_present": int(cov["n_classes_present_in_reference"]),
        "class_coverage_fraction": float(cov["class_coverage_fraction"]),
        "missing_reference_classes": ",".join(
            cov["missing_reference_classes"]),
        "present_reference_classes": ",".join(
            [str(c) for c in class_names
             if str(c) not in set(cov["missing_reference_classes"])]),
    }
    if prior is not None:
        prior = np.asarray(prior, dtype=np.float64)
        if prior_pred is None:
            prior_pred = int(np.argmax(prior))
        prior_row = np.clip(prior, 0.0, 1.0)
        prior_row = prior_row / max(float(prior_row.sum()), 1e-12)
        p_true_prior = np.clip(prior_row[y], 1e-12, 1.0)
        prior_ce = float(np.mean(-np.log(p_true_prior)))
        pp = np.full(n, int(prior_pred), dtype=np.int64)
        pm = BL.classification_metrics(y, pp, class_names)
        pcov = pm["class_coverage"]
        out.update({
            "no_input_prior_ce": prior_ce,
            "no_input_prior_accuracy": float(pm["accuracy"]),
            "no_input_prior_macro_f1_present_classes":
                pm["macro_f1_present_classes"],
            "no_input_prior_missing_reference_classes": ",".join(
                pcov["missing_reference_classes"]),
            "no_input_prior_class_coverage_fraction": float(
                pcov["class_coverage_fraction"]),
            "no_input_prior_n_classes_present": int(
                pcov["n_classes_present_in_reference"]),
            "no_input_prior_source": "common_source_train_labels",
        })
    return out


def _train_probe(model, z_tr, y_tr, z_va, y_va, steps, lr, weight_decay,
                 eval_every, device):
    ztr = torch.as_tensor(z_tr, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(y_tr, dtype=torch.long, device=device)
    zva = torch.as_tensor(z_va, dtype=torch.float32, device=device)
    yva = torch.as_tensor(y_va, dtype=torch.long, device=device)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(lr),
                           weight_decay=float(weight_decay))
    steps = max(1, int(steps))
    eval_every = max(1, int(eval_every))

    def _eval_val():
        model.eval()
        with torch.no_grad():
            logits = model(zva)
            ce = float(F.cross_entropy(logits, yva, reduction="mean").item())
            pred = logits.argmax(dim=1)
            acc = float((pred == yva).float().mean().item())
        model.train()
        return ce, acc

    best_ce = None
    best_state = None
    best_step = 0
    best_val_acc = None
    ce_hist = []
    ce_init, acc_init = _eval_val()
    ce_hist.append({"step": 0, "val_ce": ce_init, "val_accuracy": acc_init})
    if np.isfinite(ce_init):
        best_ce, best_val_acc, best_step = ce_init, acc_init, 0
        best_state = {k: v.detach().cpu().clone()
                      for k, v in model.state_dict().items()}
    for step in range(1, steps + 1):
        model.train()
        opt.zero_grad()
        logits = model(ztr)
        loss = F.cross_entropy(logits, ytr, reduction="mean")
        loss.backward()
        opt.step()
        if step % eval_every == 0 or step == steps:
            ce, acc = _eval_val()
            ce_hist.append({"step": step, "val_ce": ce,
                            "val_accuracy": acc})
            if np.isfinite(ce) and (best_ce is None or
                                     ce < best_ce - 1e-12):
                best_ce = ce
                best_val_acc = acc
                best_step = step
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict({k: v.to(device)
                               for k, v in best_state.items()})
    model.eval()
    return model, {
        "best_step": int(best_step),
        "best_val_ce": best_ce,
        "best_val_accuracy": best_val_acc,
        "val_ce_history": ce_hist,
        "steps": steps,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
    }


def fit_readout(Z_train, y_train, Z_val, y_val, Z_test, y_test,
                class_names, config: dict | None = None,
                device: str = "cpu", seed: int = 0,
                arch: str = "linear") -> dict:
    cfg = merge_readout_config(config)
    torch.manual_seed(int(seed))
    if str(device).startswith("cuda"):
        torch.cuda.manual_seed_all(int(seed))
    ztr = np.asarray(Z_train, dtype=np.float64)
    zva = np.asarray(Z_val, dtype=np.float64)
    zte = np.asarray(Z_test, dtype=np.float64)
    ytr = np.asarray(y_train, dtype=np.int64)
    yva = np.asarray(y_val, dtype=np.int64)
    yte = np.asarray(y_test, dtype=np.int64)
    if ztr.ndim != 2 or ztr.shape[0] == 0:
        raise ValueError("readout training embeddings are empty")
    if len(ytr) != ztr.shape[0] or len(yva) != zva.shape[0] or \
            len(yte) != zte.shape[0]:
        raise ValueError("readout embedding/label length mismatch")
    dim = int(ztr.shape[1])
    mu = ztr.mean(axis=0)
    std = ztr.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    ztr_n = (ztr - mu) / std
    zva_n = (zva - mu) / std
    zte_n = (zte - mu) / std
    n_classes = len(class_names)
    if arch == "linear":
        model = nn.Linear(dim, n_classes)
        steps = int(cfg.get("steps", 300))
        lr = float(cfg.get("lr", 0.05))
        wd = float(cfg.get("weight_decay", 1e-2))
    elif arch == "mlp":
        hidden = max(4, int(cfg.get("mlp_hidden", 16)))
        model = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_classes))
        steps = int(cfg.get("mlp_steps", cfg.get("steps", 300)))
        lr = float(cfg.get("mlp_lr", cfg.get("lr", 0.05)))
        wd = float(cfg.get("weight_decay", 1e-2))
    else:
        raise ValueError(f"unknown readout arch {arch!r}")
    model, probe_info = _train_probe(
        model, ztr_n, ytr, zva_n, yva, steps, lr, wd,
        int(cfg.get("eval_every", 25)), device)
    with torch.no_grad():
        def _logits(z):
            out = model(torch.as_tensor(z, dtype=torch.float32,
                                        device=device))
            return out.detach().cpu().numpy()
        logits_tr = _logits(ztr_n)
        logits_va = _logits(zva_n)
        logits_te = _logits(zte_n)
    probs_tr = _softmax_np(logits_tr)
    probs_va = _softmax_np(logits_va)
    probs_te = _softmax_np(logits_te)
    counts = np.bincount(ytr, minlength=n_classes).astype(np.float64)
    prior = counts / max(float(counts.sum()), 1.0)
    prior_pred = int(np.argmax(prior))
    metrics_tr = classification_full_metrics(
        ytr, probs_tr, class_names, prior=prior, prior_pred=prior_pred)
    metrics_va = classification_full_metrics(
        yva, probs_va, class_names, prior=prior, prior_pred=prior_pred)
    metrics_te = classification_full_metrics(
        yte, probs_te, class_names, prior=prior, prior_pred=prior_pred)
    summary = {
        "arch": arch,
        "config": dict(cfg),
        "embedding_dim": dim,
        "n_parameters": int(sum(p.numel() for p in model.parameters())),
        "embedding_standardization": {
            "fitted_on": "common_source_train_only",
            "mean": [float(x) for x in mu],
            "std": [float(x) for x in std],
        },
        "probe": probe_info,
        "prior": {
            "source": "common_source_train_labels",
            "counts": [int(x) for x in counts.tolist()],
            "probabilities": [float(x) for x in prior.tolist()],
            "majority_class_index": prior_pred,
        },
        "metrics": {
            "train": metrics_tr,
            "val": metrics_va,
            "outer_test": metrics_te,
            "test": metrics_te,
        },
        "frozen_encoder": True,
        "labels_used_for_test": False,
        "test_labels_used_for_fit_or_selection": False,
    }
    model_state_dict = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model_config = {
        "arch": arch,
        "embedding_dim": int(dim),
        "n_classes": int(n_classes),
        "hidden": (max(4, int(cfg.get("mlp_hidden", 16)))
                   if arch == "mlp" else None),
        "output_dim": int(n_classes),
        "readout_target_kind": "classification",
    }
    return {
        "summary": summary,
        "metrics": summary["metrics"],
        "probs_train": probs_tr,
        "probs_val": probs_va,
        "probs_test": probs_te,
        "pred_train": probs_tr.argmax(axis=1).astype(np.int64),
        "pred_val": probs_va.argmax(axis=1).astype(np.int64),
        "pred_test": probs_te.argmax(axis=1).astype(np.int64),
        "prior": prior,
        "prior_pred": prior_pred,
        "probe_info": probe_info,
        "model_state_dict": model_state_dict,
        "model_config": model_config,
    }


# ---------------------------------------------------------------------------
# Paired common-subset before/after experiment
# ---------------------------------------------------------------------------
def _get_template_info(entries, component_id):
    for e in entries:
        ti = e.get("encoder_template_info")
        if isinstance(ti, dict) and ti.get("template"):
            return ti
    for e in entries:
        arr = e.get("encoder_array")
        if arr is None:
            continue
        policy = e.get("adaptation_policy")
        spec = e.get("spec") or {}
        shape = ENC.squeeze_instance_axis(arr).shape
        return ENC.infer_component_encoder_template(
            component_id, spec, policy, shape)
    raise ValueError(
        f"{component_id}: no encoder template information available in "
        f"entries")


def _arrays_match(be, ae, tol=1e-6):
    b = np.asarray(be.get("encoder_array"), dtype=np.float64)
    a = np.asarray(ae.get("encoder_array"), dtype=np.float64)
    if b.shape != a.shape:
        return False, float("inf")
    bm = be.get("encoder_mask")
    am = ae.get("encoder_mask")
    if bm is None and am is None:
        mask = None
    else:
        mask = np.ones(b.shape, dtype=bool)
        if bm is not None:
            mask &= np.asarray(bm, dtype=bool)
        if am is not None:
            mask &= np.asarray(am, dtype=bool)
    diff = np.abs(a - b)
    if mask is not None:
        diff = diff[mask]
    max_diff = float(np.max(diff)) if diff.size else 0.0
    return bool(max_diff <= tol), max_diff


def _paired_raw_stats(before_map, after_map, common_ids):
    rel = []
    norm_ratio = []
    n_checked = 0
    n_skipped_shape = 0
    for iid in common_ids:
        be = before_map.get(iid)
        ae = after_map.get(iid)
        if be is None or ae is None:
            continue
        b = be.get("encoder_array")
        a = ae.get("encoder_array")
        if b is None or a is None:
            continue
        b = np.asarray(b, dtype=np.float64)
        a = np.asarray(a, dtype=np.float64)
        if b.shape != a.shape:
            n_skipped_shape += 1
            continue
        bm = be.get("encoder_mask")
        am = ae.get("encoder_mask")
        if bm is None and am is None:
            mask = None
        else:
            mask = np.ones(b.shape, dtype=bool)
            if bm is not None:
                mask &= np.asarray(bm, dtype=bool)
            if am is not None:
                mask &= np.asarray(am, dtype=bool)
        bv = b[mask] if mask is not None else b.reshape(-1)
        av = a[mask] if mask is not None else a.reshape(-1)
        if bv.size == 0:
            continue
        nb = float(np.linalg.norm(bv))
        na = float(np.linalg.norm(av))
        rel.append(float(np.linalg.norm(av - bv) / max(nb, 1e-8)))
        norm_ratio.append(na / max(nb, 1e-8))
        n_checked += 1
    return {
        "n_common_checked": int(n_checked),
        "n_skipped_shape_mismatch": int(n_skipped_shape),
        "adapted_relative_distance_mean":
            float(np.mean(rel)) if rel else None,
        "adapted_relative_distance_median":
            float(np.median(rel)) if rel else None,
        "adapted_norm_ratio_mean":
            float(np.mean(norm_ratio)) if norm_ratio else None,
    }


def _encode_and_fit_branch(side_info, common_ids_by_side, template_info,
                           encoder_config, seed, device, encoder_cache=None,
                           cache_key=None, component_id=None):
    train_entries = [side_info["train"]["map"][i]
                     for i in common_ids_by_side["train"]]
    val_entries = [side_info["val"]["map"][i]
                   for i in common_ids_by_side["val"]]
    test_entries = [side_info["test"]["map"][i]
                    for i in common_ids_by_side["test"]]
    train_arrays = [e["encoder_array"] for e in train_entries]
    train_masks = [e.get("encoder_mask") for e in train_entries]
    val_arrays = [e["encoder_array"] for e in val_entries]
    val_masks = [e.get("encoder_mask") for e in val_entries]
    test_arrays = [e["encoder_array"] for e in test_entries]
    test_masks = [e.get("encoder_mask") for e in test_entries]
    reused_from_cache = False
    fitted = None
    if encoder_cache is not None and cache_key is not None and \
            cache_key in encoder_cache:
        fitted = encoder_cache[cache_key]
        reused_from_cache = True
    else:
        fitted = ENC.fit_component_encoder(
            train_arrays, train_masks, val_arrays, val_masks,
            template_info, encoder_config, seed=seed, device=device)
        if encoder_cache is not None and cache_key is not None:
            encoder_cache[cache_key] = fitted
    test_metrics = fitted.reconstruction_metrics(test_arrays, test_masks)
    z_train = fitted.encode_batch(train_arrays)
    z_val = fitted.encode_batch(val_arrays)
    z_test = fitted.encode_batch(test_arrays)
    train_labels = np.asarray([int(e["label"]) for e in train_entries],
                              dtype=np.int64)
    val_labels = np.asarray([int(e["label"]) for e in val_entries],
                            dtype=np.int64)
    test_labels = np.asarray([int(e["label"]) for e in test_entries],
                             dtype=np.int64)
    return {
        "fitted": fitted,
        "encoder_reused_from_cache": bool(reused_from_cache),
        "train_arrays": train_arrays, "val_arrays": val_arrays,
        "test_arrays": test_arrays,
        "train_masks": train_masks, "val_masks": val_masks,
        "test_masks": test_masks,
        "train_entries": train_entries, "val_entries": val_entries,
        "test_entries": test_entries,
        "z_train": z_train, "z_val": z_val, "z_test": z_test,
        "labels_train": train_labels, "labels_val": val_labels,
        "labels_test": test_labels,
        "recon_metrics": {
            "train": fitted.train_metrics,
            "val": fitted.val_metrics,
            "test": test_metrics,
        },
    }


def _fit_branch_readouts(branch, class_names, readout_config, device, seed):
    lin = fit_readout(
        branch["z_train"], branch["labels_train"],
        branch["z_val"], branch["labels_val"],
        branch["z_test"], branch["labels_test"],
        class_names, readout_config, device=device, seed=seed,
        arch="linear")
    cfg = merge_readout_config(readout_config)
    mlp = None
    if bool(cfg.get("nonlinear_readout", True)):
        mlp = fit_readout(
            branch["z_train"], branch["labels_train"],
            branch["z_val"], branch["labels_val"],
            branch["z_test"], branch["labels_test"],
            class_names, readout_config, device=device, seed=seed,
            arch="mlp")
    return {"linear": lin, "mlp": mlp}


def _copy_branch_readouts(readouts):
    # Readout results are pure arrays/summaries; shallow copy structure for
    # identity reuse is sufficient (no mutation after construction).
    return {
        "linear": copy.deepcopy(readouts["linear"]),
        "mlp": copy.deepcopy(readouts["mlp"]) if readouts.get("mlp") else None,
    }


def _empty_flat_metrics(note=None):
    """All main numeric metric columns explicitly None for skipped combos."""
    out = {}
    metric_keys = (
        "n_instances", "ce", "accuracy", "macro_f1_present_classes",
        "macro_f1_all_classes_defined", "class_coverage_fraction",
        "missing_reference_classes", "present_reference_classes",
        "n_classes_present", "n_classes_total",
        "no_input_prior_ce", "no_input_prior_accuracy",
        "no_input_prior_macro_f1_present_classes",
        "no_input_prior_missing_reference_classes",
        "no_input_prior_class_coverage_fraction",
        "no_input_prior_n_classes_present", "no_input_prior_source",
    )
    for side in SIDES:
        key_side = "outer_test" if side == "test" else side
        for prefix in ("before_", "after_"):
            for arch in ("linear", "mlp"):
                base = f"{prefix}{arch}_readout_{key_side}_"
                for k in metric_keys:
                    out[base + k] = None
            for k in ("self_recon_relative_l2_error", "self_recon_mse",
                      "self_recon_mae", "self_recon_rmse",
                      "self_recon_bce_with_logits",
                      "self_recon_binary_mismatch_fraction"):
                out[f"{prefix}{k.replace('self_recon_', 'self_recon_' + side + '_')}"] = None
            for k in ("relative_l2_error", "mse", "mae", "rmse",
                      "bce_with_logits", "binary_mismatch_fraction",
                      "valid_fraction", "n_valid_elements",
                      "n_total_elements", "loss_type"):
                out[f"{prefix}self_recon_{side}_{k}"] = None
        base = f"label_readout_{key_side}_"
        for k in metric_keys:
            out[base + k] = None
    for k in metric_keys:
        out[f"outer_test_{k}"] = None
    for k in ("outer_test_accuracy", "outer_test_macro_f1_present_classes",
              "outer_test_ce", "outer_test_class_coverage_fraction",
              "outer_test_missing_reference_classes",
              "outer_test_no_input_prior_ce",
              "outer_test_no_input_prior_accuracy",
              "outer_test_no_input_prior_macro_f1_present_classes",
              "label_readout_val_accuracy",
              "label_readout_val_macro_f1_present_classes",
              "label_readout_train_accuracy",
              "label_readout_train_loss_final",
              "self_recon_train_rel_error", "self_recon_val_rel_error",
              "self_recon_val_centered_rel_error"):
        out[k] = None
    out["metrics_status"] = "unavailable_insufficient_data" if note else \
        "unavailable"
    return out


def _flatten_branch(prefix, branch, readouts, class_names):
    fitted = branch["fitted"]
    s = fitted.summary()
    out = {
        f"{prefix}encoder_template": s["template"],
        f"{prefix}encoder_input_shape": json.dumps(s["input_shape"]),
        f"{prefix}encoder_latent_dim": s["latent_dim"],
        f"{prefix}encoder_n_parameters": s["n_parameters"],
        f"{prefix}encoder_loss_type": s["loss_type"],
        f"{prefix}encoder_is_binary": s["is_binary"],
        f"{prefix}encoder_learned_compression": s["learned_compression"],
        f"{prefix}encoder_lowdim_mode": s["lowdim_mode"],
        f"{prefix}encoder_identity_retain": s["identity_retain"],
        f"{prefix}encoder_temporal_encoder": s["temporal_encoder"],
        f"{prefix}encoder_preserves_temporal_order":
            s["preserves_temporal_order"],
        f"{prefix}encoder_time_length": s["time_length"],
        f"{prefix}encoder_config": json.dumps(s["config"], sort_keys=True),
        f"{prefix}encoder_best_epoch": s["best_epoch"],
        f"{prefix}encoder_best_val_loss": s["best_val_loss"],
        f"{prefix}encoder_fit_seconds": s["fit_seconds"],
        f"{prefix}encoder_reused_from_cache":
            branch["encoder_reused_from_cache"],
        f"{prefix}encoder_fit_on": s["fit_on"],
        f"{prefix}encoder_selection_on": s["selection_on"],
        f"{prefix}encoder_labels_used_for_fit":
            s["labels_used_for_encoder_fit"],
        f"{prefix}encoder_input_normalization_mean":
            s["input_normalization"]["mean"],
        f"{prefix}encoder_input_normalization_std":
            s["input_normalization"]["std"],
        f"{prefix}encoder_input_normalization_mode":
            s["input_normalization"]["mode"],
        f"{prefix}encoder_val_loss_history":
            json.dumps(s["val_loss_history"], ensure_ascii=False),
    }
    for side in SIDES:
        rm = branch["recon_metrics"][side]
        for k in ("relative_l2_error", "mse", "mae", "rmse",
                  "bce_with_logits", "binary_mismatch_fraction",
                  "valid_fraction", "n_valid_elements",
                  "n_total_elements", "loss_type"):
            out[f"{prefix}self_recon_{side}_{k}"] = rm.get(k)
    for arch_name, res in (("linear", readouts.get("linear")),
                           ("mlp", readouts.get("mlp"))):
        if res is None:
            out[f"{prefix}{arch_name}_readout_evaluated"] = False
            continue
        out[f"{prefix}{arch_name}_readout_evaluated"] = True
        summary = res["summary"]
        out[f"{prefix}{arch_name}_readout_best_step"] = \
            summary["probe"]["best_step"]
        out[f"{prefix}{arch_name}_readout_best_val_ce"] = \
            summary["probe"]["best_val_ce"]
        out[f"{prefix}{arch_name}_readout_embedding_dim"] = \
            summary["embedding_dim"]
        for side in SIDES:
            m = summary["metrics"][side]
            key_side = "outer_test" if side == "test" else side
            for k, v in m.items():
                out[f"{prefix}{arch_name}_readout_{key_side}_{k}"] = v
    return out


def run_common_pair_experiment(
        combo_key, before_entries, after_entries, class_names,
        encoder_config=None, readout_config=None, device="cpu", seed=0,
        expected_side_counts=None, before_encoder_cache=None,
        after_encoder_cache=None, compute_nonlinear=None):
    """Fit before/after encoders + readouts on identical common subsets."""
    cid = str(combo_key[0]) if combo_key else "component"
    cfg = ENC.merge_encoder_config(encoder_config)
    rcfg = merge_readout_config(readout_config)
    if compute_nonlinear is not None:
        rcfg["nonlinear_readout"] = bool(compute_nonlinear)
    common = common_subsets(before_entries, after_entries,
                            expected_side_counts=expected_side_counts)
    summary = copy.deepcopy(common["summary"])
    common_ids = common["common_ids_by_side"]
    status_sides = {side: int(summary[side]["n_common"])
                    for side in SIDES}
    empty_sides = [side for side in SIDES if status_sides[side] == 0]
    base_result = {
        "combo_key": tuple(combo_key) if combo_key else None,
        "common_ids": copy.deepcopy(common_ids),
        "common_summary": summary,
        "common_all_ids": list(common["all_common_ids"]),
        "encoder_config": cfg,
        "readout_config": rcfg,
        "seed": int(seed),
        "device": str(device),
        "outer_test_evaluated": not (status_sides["test"] == 0),
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "test_labels_used_for_fit_or_selection": False,
        "encoder_labels_used_for_fit": False,
        "labels_used_for_encoder_fit": False,
        "branch_input_subsets": {
            side: {
                "before": list(common_ids[side]),
                "after": list(common_ids[side]),
                "common": list(common_ids[side]),
                "before_equals_after": True,
                "before_equals_common": True,
                "after_equals_common": True,
            } for side in SIDES
        },
    }
    if empty_sides:
        result = copy.deepcopy(base_result)
        result.update({
            "status": "insufficient_data",
            "skip_reason": ";".join(f"common_{s}_empty" for s in empty_sides),
            "empty_common_sides": list(empty_sides),
            "flat_metrics": _empty_flat_metrics(note="insufficient_data"),
            "branches": None,
            "branch_summaries": None,
            "identity_reused": False,
            "identity_exact_match": None,
            "identity_max_abs_diff": None,
            "raw_processing_stats": None,
            "outer_test_evaluated": False,
        })
        result["flat_metrics"]["metrics_status"] = \
            "insufficient_data:" + result["skip_reason"]
        result["flat_metrics"]["status"] = "insufficient_data"
        return result

    # Assemble per-side maps for both branches.
    side_info = {}
    for side in SIDES:
        side_info[side] = {
            "before": {
                "map": common["sides"][side]["before_map"],
            },
            "after": {
                "map": common["sides"][side]["after_map"],
            },
            "before_side": common["sides"][side]["before_side"],
            "after_side": common["sides"][side]["after_side"],
        }
    template_info = _get_template_info(
        [side_info[side]["before"]["map"][i]
         for side in SIDES for i in common_ids[side]], cid)
    after_template_info = _get_template_info(
        [side_info[side]["after"]["map"][i]
         for side in SIDES for i in common_ids[side]], cid)
    if after_template_info.get("template") != template_info.get("template"):
        # A treatment must preserve the component's structure; if not, record
        # and fail explicitly rather than silently comparing unlike objects.
        result = copy.deepcopy(base_result)
        result.update({
            "status": "insufficient_data",
            "skip_reason": "before_after_encoder_template_mismatch",
            "empty_common_sides": [],
            "flat_metrics": _empty_flat_metrics(note="template_mismatch"),
            "branches": None,
            "branch_summaries": None,
            "identity_reused": False,
            "identity_exact_match": None,
            "identity_max_abs_diff": None,
            "raw_processing_stats": None,
        })
        result["flat_metrics"]["metrics_status"] = \
            "insufficient_data:before_after_encoder_template_mismatch"
        result["flat_metrics"]["status"] = "insufficient_data"
        return result

    # Identity detection across all common instances (all sides).
    all_common = list(common["all_common_ids"])
    all_before_entries = [e for side in SIDES
                          for e in side_info[side]["before_side"]]
    all_after_entries = [e for side in SIDES
                         for e in side_info[side]["after_side"]]
    before_all_map = {str(e["instance_id"]): e
                      for e in all_before_entries}
    after_all_map = {str(e["instance_id"]): e for e in all_after_entries}
    statuses_common = [after_all_map[i].get("treatment_status")
                       for i in all_common]
    all_status_identity = bool(statuses_common) and all(
        s == "identity" for s in statuses_common)
    identity_exact = None
    identity_max_diff = None
    if all_status_identity:
        all_match = True
        mx = 0.0
        for iid in all_common:
            ok, md = _arrays_match(before_all_map[iid],
                                   after_all_map[iid])
            all_match = all_match and ok
            if np.isfinite(md):
                mx = max(mx, md)
        identity_exact = bool(all_match)
        identity_max_diff = float(mx) if np.isfinite(mx) else None
    identity_reused = bool(all_status_identity and identity_exact)
    if str(combo_key[1] if combo_key and len(combo_key) > 1 else "") == \
            "N0":
        # N0 must be identity; if arrays differed that is an internal error.
        if not identity_reused:
            raise ValueError(
                f"{cid}/N0: identity consistency check failed "
                f"(max_abs_diff={identity_max_diff})")

    # Fit before branch (with optional cache).
    before_branch = _encode_and_fit_branch(
        {side: {
            "map": side_info[side]["before"]["map"]
        } for side in SIDES},
        common_ids, template_info, cfg, seed, device,
        encoder_cache=before_encoder_cache,
        cache_key=(
            ("before", cid, template_info.get("template"),
             tuple(common_ids["train"]), tuple(common_ids["val"]),
             ENC.encoder_config_hash(cfg), int(seed), str(device),
             tuple(template_info.get("input_shape", [])))
            if before_encoder_cache is not None else None),
        component_id=cid)
    before_readouts = _fit_branch_readouts(
        before_branch, class_names, rcfg, device, seed)

    if identity_reused:
        after_branch = before_branch
        after_readouts = _copy_branch_readouts(before_readouts)
        after_branch_reused = True
    else:
        after_branch = _encode_and_fit_branch(
            {side: {
                "map": side_info[side]["after"]["map"]
            } for side in SIDES},
            common_ids, after_template_info, cfg, seed, device,
            encoder_cache=after_encoder_cache,
            cache_key=(
                ("after", cid, combo_key[1] if combo_key else None,
                 combo_key[2] if combo_key and len(combo_key) > 2 else None,
                 tuple(common_ids["train"]), tuple(common_ids["val"]),
                 ENC.encoder_config_hash(cfg), int(seed), str(device),
                 tuple(after_template_info.get("input_shape", [])))
                if after_encoder_cache is not None else None),
            component_id=cid)
        after_readouts = _fit_branch_readouts(
            after_branch, class_names, rcfg, device, seed)
        after_branch_reused = False

    flat = {}
    flat.update(_flatten_branch("before_", before_branch,
                                before_readouts, class_names))
    flat.update(_flatten_branch("after_", after_branch,
                                after_readouts, class_names))
    flat["before_encoder_reused_from_cache"] = bool(
        before_branch.get("encoder_reused_from_cache"))
    flat["after_encoder_reused_from_before_identity"] = bool(
        after_branch_reused)
    # Main (linear) readout aliases: after branch = treatment branch.
    lin_after = after_readouts["linear"]["summary"]["metrics"]
    lin_before = before_readouts["linear"]["summary"]["metrics"]
    for side in SIDES:
        key_side = "outer_test" if side == "test" else side
        for k, v in lin_after[side].items():
            flat[f"label_readout_{key_side}_{k}"] = v
        if side == "test":
            for k, v in lin_after[side].items():
                flat[f"outer_test_{k}"] = v
    flat["label_readout_train_accuracy"] = lin_after["train"]["accuracy"]
    flat["label_readout_train_loss_final"] = lin_after["train"]["ce"]
    flat["self_recon_train_rel_error"] = after_branch["recon_metrics"][
        "train"].get("relative_l2_error")
    flat["self_recon_val_rel_error"] = after_branch["recon_metrics"][
        "val"].get("relative_l2_error")
    flat["self_recon_val_centered_rel_error"] = None

    # Paired deltas & agreements on the identical common support.
    def _delta(a, b):
        return (float(a - b) if a is not None and b is not None else None)
    def _agreement(p_before, p_after):
        pb = np.asarray(p_before)
        pa = np.asarray(p_after)
        if pb.size == 0:
            return None
        return float(np.mean(pb == pa))
    lin_before_res = before_readouts["linear"]
    lin_after_res = after_readouts["linear"]
    flat.update({
        "paired_vs_N0_n_common_val": int(summary["val"]["n_common"]),
        "paired_vs_N0_val_accuracy_delta": _delta(
            lin_after["val"]["accuracy"], lin_before["val"]["accuracy"]),
        "paired_vs_N0_val_macro_f1_delta": _delta(
            lin_after["val"]["macro_f1_present_classes"],
            lin_before["val"]["macro_f1_present_classes"]),
        "paired_vs_N0_val_ce_delta": _delta(
            lin_after["val"]["ce"], lin_before["val"]["ce"]),
        "paired_vs_N0_val_prediction_agreement": _agreement(
            lin_before_res["pred_val"], lin_after_res["pred_val"]),
        "paired_vs_N0_val_prediction_change_fraction": (
            None if _agreement(lin_before_res["pred_val"],
                               lin_after_res["pred_val"]) is None
            else 1.0 - _agreement(lin_before_res["pred_val"],
                                  lin_after_res["pred_val"])),
        "paired_vs_N0_outer_test_n_common": int(
            summary["test"]["n_common"]),
        "paired_vs_N0_outer_test_accuracy_delta": _delta(
            lin_after["test"]["accuracy"], lin_before["test"]["accuracy"]),
        "paired_vs_N0_outer_test_macro_f1_delta": _delta(
            lin_after["test"]["macro_f1_present_classes"],
            lin_before["test"]["macro_f1_present_classes"]),
        "paired_vs_N0_outer_test_ce_delta": _delta(
            lin_after["test"]["ce"], lin_before["test"]["ce"]),
        "paired_vs_N0_outer_test_prediction_agreement": _agreement(
            lin_before_res["pred_test"], lin_after_res["pred_test"]),
        "paired_vs_N0_outer_test_prediction_change_fraction": (
            None if _agreement(lin_before_res["pred_test"],
                               lin_after_res["pred_test"]) is None
            else 1.0 - _agreement(lin_before_res["pred_test"],
                                  lin_after_res["pred_test"])),
        "paired_vs_N0_common_support_identical": True,
    })
    raw_stats = _paired_raw_stats(before_all_map, after_all_map,
                                  all_common)
    flat.update({
        "paired_adapted_n_common": raw_stats["n_common_checked"],
        "paired_adapted_skipped_shape_mismatch":
            raw_stats["n_skipped_shape_mismatch"],
        "paired_vs_N0_adapted_relative_distance_mean":
            raw_stats["adapted_relative_distance_mean"],
        "paired_vs_N0_adapted_relative_distance_median":
            raw_stats["adapted_relative_distance_median"],
        "paired_vs_N0_adapted_norm_ratio_mean":
            raw_stats["adapted_norm_ratio_mean"],
    })
    flat["metrics_status"] = "ok"
    flat["status"] = "ok"
    flat["identity_reused"] = bool(identity_reused)
    flat["identity_exact_match"] = identity_exact
    flat["identity_max_abs_diff"] = identity_max_diff
    flat["identity_all_status_identity"] = bool(all_status_identity)
    flat["outer_test_evaluated"] = True
    flat["outer_test_used_for_model_selection"] = False
    flat["outer_test_used_for_encoder_fit"] = False
    flat["test_labels_used_for_fit_or_selection"] = False
    flat["encoder_labels_used_for_fit"] = False

    branch_summaries = {
        "before": {
            "encoder": before_branch["fitted"].summary(),
            "recon_metrics": before_branch["recon_metrics"],
            "readout": {
                arch: (res["summary"] if res is not None else None)
                for arch, res in before_readouts.items()
            },
            "encoder_reused_from_cache":
                bool(before_branch.get("encoder_reused_from_cache")),
        },
        "after": {
            "encoder": after_branch["fitted"].summary(),
            "recon_metrics": after_branch["recon_metrics"],
            "readout": {
                arch: (res["summary"] if res is not None else None)
                for arch, res in after_readouts.items()
            },
            "reused_from_before_identity": bool(after_branch_reused),
        },
    }
    result = copy.deepcopy(base_result)
    result.update({
        "status": "ok",
        "flat_metrics": flat,
        "branches": {
            "before": before_branch,
            "after": after_branch,
            "before_readouts": before_readouts,
            "after_readouts": after_readouts,
        },
        "branch_summaries": branch_summaries,
        "identity_reused": bool(identity_reused),
        "identity_exact_match": identity_exact,
        "identity_max_abs_diff": identity_max_diff,
        "identity_all_status_identity": bool(all_status_identity),
        "raw_processing_stats": raw_stats,
        "outer_test_evaluated": True,
    })
    return result
