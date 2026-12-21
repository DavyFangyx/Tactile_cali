#!/usr/bin/env python3
"""Stage-3 unified-treatment controls on the frozen complete-sequence HAR protocol.

Runs five DomainBed DG algorithms (ERM, DANN, CORAL, IRM, GroupDRO) on the
Stage-3 control schemes (full field raw/treated, component raw/unified, and
the reserved optional per-component pi interface).  Outer LOSO split, task
card/cache hashes and strict row-level split binding are reused unchanged.

Every dataset x fold x scheme x algorithm run saves a reusable checkpoint
(algorithm/fusion/readout state + branch encoder states + treatment/reference/
split/task provenance) and a results JSON with source-val and outer-test
metrics (CE, accuracy, macro-F1, class coverage, no-input prior baseline).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import time
from collections import Counter, OrderedDict

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from domainbed import stage3_controls as S3
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_relative_reference as RR
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS


def _derive_seed(base, *parts):
    blob = "|".join([str(int(base))] + [str(x) for x in parts])
    h = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % (2 ** 31 - 1)


def _parse_cuda_device_and_check(args):
    device_str = str(args.device)
    if device_str.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"requested device {device_str} unavailable: torch.cuda."
                f"is_available() is False")
        idx = (int(device_str.split(":")[1]) if ":" in device_str else 0)
        allowed = {int(x) for x in str(args.allowed_cuda_devices).split(",")
                   if str(x).strip() != ""}
        if idx not in allowed:
            raise ValueError(
                f"CUDA device index {idx} is not in allowed physical GPU "
                f"set {sorted(allowed)}; this task permits only existing "
                f"physical GPUs {sorted(allowed)}")
        if idx >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {idx} >= visible device "
                             f"count {torch.cuda.device_count()}")
        return torch.device(f"cuda:{idx}")
    return torch.device(device_str)


def _set_determinism(seed):
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    settings = {
        "seed": int(seed),
        "torch_manual_seed": True,
        "numpy_seed": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms_requested": True,
        "deterministic_algorithms_warn_only": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
    return settings


def _encoder_config_from_args(args):
    return ENC.merge_encoder_config({
        "latent_dim": int(args.encoder_latent_dim),
        "temporal_hidden": int(args.encoder_temporal_hidden),
        "temporal_hidden2": int(args.encoder_temporal_hidden2),
        "spatial_hidden": int(args.encoder_spatial_hidden),
        "static_hidden": int(args.encoder_static_hidden),
        "decoder_channels": int(args.encoder_decoder_channels),
        "batch_size": int(args.encoder_batch_size),
        "max_epochs": int(args.encoder_max_epochs),
        "max_steps_per_epoch": int(args.encoder_max_steps_per_epoch),
        "lr": float(args.encoder_lr),
        "weight_decay": float(args.encoder_weight_decay),
        "early_stop_patience": int(args.encoder_early_stop_patience),
        "optimizer": "adam",
        "loss_continuous": "mse",
        "loss_binary": "bce_with_logits",
        "lowdim_mode": str(args.lowdim_mode),
        "selection_metric": "source_common_val_reconstruction_loss",
        "labels_used_for_encoder_fit": False,
        "labels_used_for_encoder_selection": False,
    })


def _parse_json_arg(raw, name):
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if os.path.exists(s):
        with open(s, encoding="utf-8") as f:
            return json.load(f)
    try:
        return json.loads(s)
    except Exception as exc:
        raise ValueError(f"Invalid JSON for {name}: {exc}") from exc


def _branch_adaptation_summary(entries, branch_order):
    out = OrderedDict()
    for cid in branch_order:
        tstatus = Counter()
        astatus = Counter()
        policy = Counter()
        templates = Counter()
        applied = Counter()
        fft_true = 0
        usable = 0
        fallback = 0
        for e in entries:
            bm = e["branches"].get(cid)
            if not bm:
                continue
            tstatus[str(bm.get("branch_treatment_status"))] += 1
            astatus[str(bm.get("adaptation_status"))] += 1
            policy[str(bm.get("adaptation_policy"))] += 1
            ti = bm.get("template_info") or {}
            if ti.get("template"):
                templates[str(ti["template"])] += 1
            applied[str(bm.get("applied_treatment"))] += 1
            if bm.get("fft_used"):
                fft_true += 1
            if bm.get("usable"):
                usable += 1
            if bm.get("fallback_to_identity"):
                fallback += 1
        out[cid] = {
            "n_entries": int(len(entries)),
            "n_usable_branch": int(usable),
            "n_fft_true": int(fft_true),
            "n_fallback_to_identity": int(fallback),
            "branch_treatment_status_counts": dict(tstatus),
            "applied_treatment_counts": dict(applied),
            "adaptation_status_counts": dict(astatus),
            "adaptation_policy_counts": dict(policy),
            "template_counts": dict(templates),
        }
    return out


def _reconstruct_frozen_branches(branch_records):
    branches = OrderedDict()
    for rec in branch_records:
        fb = S3.FrozenBranchEncoder(
            rec["template_info"], rec["encoder_config"],
            input_mean=rec["input_mean"], input_std=rec["input_std"],
            latent_dim=rec["latent_dim"])
        fb.load_state_dict(rec["encoder_state_dict"], strict=True)
        fb.eval()
        branches[rec["component_id"]] = fb
    return branches


def _encode_branch_side_embeddings(branch, entries, cid):
    arrays = [e["branch_arrays"][cid]["array"] for e in entries]
    return branch.encode_numpy_arrays(arrays,
                                      batch_size=16)


def _scheme_fingerprint(scheme_cfg, args, encoder_config, target_T):
    return S3._stable_hash({
        "scheme_config": scheme_cfg,
        "encoder_mode": str(args.encoder_mode),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "encoder_config": encoder_config,
        "fusion": {
            "fusion_hidden": int(args.fusion_hidden),
            "feature_dim": int(args.feature_dim),
            "dropout": float(args.fusion_dropout),
        },
        "target_T": int(target_T),
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
    })


def _run_fingerprint(dataset, fold, scheme_cfg, scheme_hash, algorithm, args,
                     encoder_config, target_T, split_hash, fold_hash,
                     task_card_sha256, cache_manifest_sha256,
                     support_hashes, subset_hashes, hparam_overrides,
                     scheme_encoder_meta_hash):
    return S3._stable_hash({
        "dataset": dataset, "fold": int(fold),
        "scheme_id": scheme_cfg["scheme_id"],
        "scheme_config_hash": scheme_hash,
        "algorithm": str(algorithm),
        "encoder_mode": str(args.encoder_mode),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "featurizer_config": scheme_encoder_meta_hash,
        "lr": float(args.lr), "weight_decay": float(args.weight_decay),
        "epochs": int(args.epochs), "patience": int(args.patience),
        "batch_size": int(args.batch_size),
        "steps_per_epoch": args.steps_per_epoch,
        "seed": int(args.seed),
        "hparam_overrides": hparam_overrides or {},
        "target_T": int(target_T),
        "task_version": SPECS.TASK_VERSION,
        "split_hash": split_hash,
        "fold_hash": fold_hash,
        "task_card_sha256": task_card_sha256,
        "cache_manifest_sha256": cache_manifest_sha256,
        "support_hashes": support_hashes,
        "subset_hashes": subset_hashes,
        "algorithms_py_sha256": S3._code_provenance()["algorithms_sha256"],
    })


def _prepare_scheme_inputs(dataset, fold, sid, sc, scheme_cfg_hash,
                           entries_by_side, support_sides, args,
                           encoder_config, device, fold_dir):
    """Fit (frozen) encoders or prepare end-to-end configs and model inputs.

    Returns a dict with per-side model inputs/labels/entries and metadata
    needed for checkpoint saving and results.
    """
    branch_order = list(sc["branches"])
    sides = ("train", "val", "test")
    entries_side = {side: entries_by_side[side] for side in sides}
    n_side = {side: len(entries_side[side]) for side in sides}
    if any(n_side[s] == 0 for s in sides):
        raise ValueError(
            f"{dataset} fold {fold} scheme {sid}: empty family-common support "
            f"{n_side}")
    shared_dir = os.path.join(fold_dir, sid, "shared_inputs")
    os.makedirs(shared_dir, exist_ok=True)
    support_hashes = {
        side: S3._stable_hash([e["instance_id"] for e in entries_side[side]])
        for side in sides
    }
    shared_fp = S3._stable_hash({
        "dataset": dataset, "fold": int(fold), "scheme_id": sid,
        "scheme_config_hash": scheme_cfg_hash,
        "encoder_mode": str(args.encoder_mode),
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "encoder_config": encoder_config,
        "fusion_hidden": int(args.fusion_hidden),
        "feature_dim": int(args.feature_dim),
        "fusion_dropout": float(args.fusion_dropout),
        "seed": int(args.seed),
        "target_T": int(args.target_T),
        "support_hashes": support_hashes,
    })
    shared_meta_path = os.path.join(shared_dir, "shared_meta.json")
    features_path = os.path.join(shared_dir, "features.npz")
    encoder_bundle_path = os.path.join(shared_dir, "encoder_bundle.pt")
    if str(args.encoder_mode) == "frozen" and \
            os.path.exists(shared_meta_path) and \
            os.path.exists(features_path) and \
            os.path.exists(encoder_bundle_path):
        with open(shared_meta_path, encoding="utf-8") as f:
            sm = json.load(f)
        if sm.get("shared_input_fingerprint") == shared_fp:
            bundle = torch.load(encoder_bundle_path, map_location="cpu",
                                weights_only=False)
            npz = np.load(features_path, allow_pickle=True)
            X = {side: np.asarray(npz[f"X_{side}"], dtype=np.float32)
                 for side in sides}
            y = {side: np.asarray(npz[f"y_{side}"], dtype=np.int64)
                 for side in sides}
            subjects = {side: [str(x) for x in npz[f"subject_{side}"].tolist()]
                        for side in sides}
            meta = dict(bundle["meta"])
            meta.update({
                "shared_input_fingerprint": shared_fp,
                "shared_inputs_reused": True,
                "featurizer_config": {
                    "mode": "frozen_fusion",
                    "input_dim": int(X["train"].shape[1]),
                    "fusion_hidden": int(args.fusion_hidden),
                    "feature_dim": int(args.feature_dim),
                    "dropout": float(args.fusion_dropout),
                },
                "input_dim": int(X["train"].shape[1]),
                "X": X, "y": y, "subjects": subjects,
                "branch_order": list(bundle["branch_order"]),
                "branch_records": list(bundle["branches"]),
                "embedding_standardization":
                    bundle["embedding_standardization"],
                "encoder_branch_recon_metrics":
                    bundle.get("encoder_branch_recon_metrics", {}),
                "encoder_fit_summaries":
                    bundle.get("encoder_fit_summaries", {}),
                "encoder_parameters_sum": int(bundle.get(
                    "encoder_parameters_sum", 0)),
                "branch_latent_dims": list(bundle.get(
                    "branch_latent_dims", [])),
                "branch_adaptation_summary": {
                    side: _branch_adaptation_summary(entries_side[side],
                                                     branch_order)
                    for side in sides},
                "encoder_fit_on_family_common_source_train": True,
                "encoder_selected_on_family_common_source_val": True,
                "encoder_labels_excluded": True,
                "adaptation_loss_separate_from_encoder_recon": True,
            })
            return meta
        raise ValueError(
            f"{dataset} fold {fold} scheme {sid}: existing shared_inputs "
            f"fingerprint mismatch; refusing to mix encoder/support configs "
            f"(remove {shared_dir} or use a new out_dir)")

    if str(args.encoder_mode) == "frozen":
        branch_records = []
        branch_objs = OrderedDict()
        fit_summaries = OrderedDict()
        recon_metrics = OrderedDict()
        encoder_params_sum = 0
        branch_latent_dims = []
        raw_emb = {side: [] for side in sides}
        for bi, cid in enumerate(branch_order):
            train_arrays = [e["branch_arrays"][cid]["array"]
                            for e in entries_side["train"]]
            train_masks = [e["branch_arrays"][cid]["mask"]
                           for e in entries_side["train"]]
            val_arrays = [e["branch_arrays"][cid]["array"]
                          for e in entries_side["val"]]
            val_masks = [e["branch_arrays"][cid]["mask"]
                         for e in entries_side["val"]]
            ti_set = {json.dumps(e["branches"][cid]["template_info"],
                                 sort_keys=True, ensure_ascii=False)
                      for e in entries_side["train"]}
            if len(ti_set) != 1:
                raise ValueError(
                    f"{dataset} fold {fold} scheme {sid} branch {cid}: "
                    f"inconsistent template_info across train support")
            template_info = entries_side["train"][0]["branches"][cid][
                "template_info"]
            enc_seed = _derive_seed(args.seed, dataset, fold, cid, "enc")
            fitter = ENC.fit_component_encoder(
                train_arrays, train_masks, val_arrays, val_masks,
                template_info, config=encoder_config, seed=enc_seed,
                device=str(device))
            fb = S3.frozen_branch_from_fitter(fitter)
            fb = fb.to(device)
            branch_objs[cid] = fb
            rec = S3.branch_encoder_checkpoint_record(cid, fb, extra={
                "fit_on": "family_common_source_train_only",
                "selection_on": "family_common_source_val_reconstruction_loss",
                "labels_used_for_encoder_fit": False,
                "identities_used_for_encoder_fit": False,
            })
            # branch_records must be torch-save friendly; fb.state_dict is CPU
            rec["encoder_state_dict"] = {
                k: v.detach().cpu().clone()
                for k, v in fb.state_dict().items()}
            branch_records.append(rec)
            fit_summaries[cid] = {
                "summary": fitter.summary(),
                "train_reconstruction_metrics": fitter.train_metrics,
                "val_reconstruction_metrics": fitter.val_metrics,
                "fit_model_n_parameters": int(fitter.n_parameters),
                "encoder_only_n_parameters": int(S3.count_parameters(
                    fb.module)),
                "encoder_seed": int(enc_seed),
            }
            recon_metrics[cid] = {
                "train": fitter.train_metrics,
                "val": fitter.val_metrics,
                "loss_type": fitter.loss_type,
                "is_binary": bool(fitter.is_binary),
                "template": fitter.template,
                "best_epoch": fitter.best_epoch,
                "best_val_loss": fitter.best_val_loss,
                "fit_seconds": fitter.fit_seconds,
            }
            encoder_params_sum += int(S3.count_parameters(fb.module))
            branch_latent_dims.append(int(fb.latent_dim))
            for side in sides:
                arrays = [e["branch_arrays"][cid]["array"]
                          for e in entries_side[side]]
                z = fb.encode_numpy_arrays(
                    arrays, batch_size=int(args.encoder_batch_size))
                raw_emb[side].append(z)
        Z_raw = {side: np.concatenate(raw_emb[side], axis=1).astype(
            np.float32) if raw_emb[side] else
            np.zeros((0, 0), dtype=np.float32) for side in sides}
        emb_mean, emb_std = S3.compute_embedding_standardization(
            Z_raw["train"])
        X = {side: ((Z_raw[side] - emb_mean) / emb_std).astype(np.float32)
             for side in sides}
        y = {side: np.asarray([int(e["label"]) for e in entries_side[side]],
                              dtype=np.int64) for side in sides}
        subjects = {side: [str(e["subject"]) for e in entries_side[side]]
                    for side in sides}
        featurizer_config = {
            "mode": "frozen_fusion",
            "input_dim": int(X["train"].shape[1]),
            "fusion_hidden": int(args.fusion_hidden),
            "feature_dim": int(args.feature_dim),
            "dropout": float(args.fusion_dropout),
        }
        meta = {
            "shared_input_fingerprint": shared_fp,
            "shared_inputs_reused": False,
            "encoder_mode": "frozen",
            "encoder_config": encoder_config,
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "encoder_branch_recon_metrics": recon_metrics,
            "encoder_fit_summaries": fit_summaries,
            "encoder_parameters_sum": int(encoder_params_sum),
            "branch_order": branch_order,
            "branch_latent_dims": branch_latent_dims,
            "branch_records": branch_records,
            "embedding_standardization": {
                "source": "family_common_source_train_only",
                "mean": [float(x) for x in emb_mean.tolist()],
                "std": [float(x) for x in emb_std.tolist()],
                "n_train_instances": int(len(entries_side["train"])),
            },
            "featurizer_config": featurizer_config,
            "input_dim": int(X["train"].shape[1]),
            "X": X, "y": y, "subjects": subjects,
            "branch_adaptation_summary": {
                side: _branch_adaptation_summary(entries_side[side],
                                                 branch_order)
                for side in sides},
            "encoder_fit_on_family_common_source_train": True,
            "encoder_selected_on_family_common_source_val": True,
            "encoder_labels_excluded": True,
            "adaptation_loss_separate_from_encoder_recon": True,
        }
        # Persist shared bundle for algorithm-level resume / index.
        SD._write_json(shared_meta_path, {
            k: v for k, v in meta.items()
            if k not in ("X", "y", "subjects", "branch_records")
        })
        np.savez(features_path,
                 X_train=X["train"], X_val=X["val"], X_test=X["test"],
                 y_train=y["train"], y_val=y["val"], y_test=y["test"],
                 subject_train=np.asarray(subjects["train"], dtype=object),
                 subject_val=np.asarray(subjects["val"], dtype=object),
                 subject_test=np.asarray(subjects["test"], dtype=object),
                 global_index_train=np.asarray(
                     [int(e["global_index"]) for e in entries_side["train"]],
                     dtype=np.int64),
                 global_index_val=np.asarray(
                     [int(e["global_index"]) for e in entries_side["val"]],
                     dtype=np.int64),
                 global_index_test=np.asarray(
                     [int(e["global_index"]) for e in entries_side["test"]],
                     dtype=np.int64),
                 allow_pickle=True)
        torch.save({
            "schema": "tactile_sequence_stage3_shared_encoder_bundle/v1",
            "shared_input_fingerprint": shared_fp,
            "branch_order": branch_order,
            "branches": branch_records,
            "embedding_standardization": meta["embedding_standardization"],
            "encoder_branch_recon_metrics": recon_metrics,
            "encoder_fit_summaries": fit_summaries,
            "encoder_parameters_sum": int(encoder_params_sum),
            "branch_latent_dims": branch_latent_dims,
            "meta": {k: v for k, v in meta.items()
                     if k not in ("X", "y", "subjects", "branch_records")},
        }, encoder_bundle_path)
        return meta

    # ---------------- end-to-end encoder mode ----------------
    branches_cfg = []
    branch_meta_records = []
    encoder_params_sum = 0
    total_width = 0
    for cid in branch_order:
        ti = entries_side["train"][0]["branches"][cid]["template_info"]
        ti_set = {json.dumps(e["branches"][cid]["template_info"],
                             sort_keys=True, ensure_ascii=False)
                  for e in entries_side["train"]}
        if len(ti_set) != 1:
            raise ValueError(
                f"{dataset} fold {fold} scheme {sid} branch {cid}: "
                f"inconsistent template_info across train support")
        train_arrays = [e["branch_arrays"][cid]["array"]
                        for e in entries_side["train"]]
        train_masks = [e["branch_arrays"][cid]["mask"]
                       for e in entries_side["train"]]
        mean, std = S3.compute_branch_normalization(
            train_arrays, train_masks, ti, encoder_config)
        mod = S3.build_encoder_only(ti, encoder_config)
        n_par = S3.count_parameters(mod)
        encoder_params_sum += int(n_par)
        shape = [int(x) for x in ti["input_shape"]]
        width = int(np.prod(shape)) if shape else 1
        total_width += width
        br_cfg = {
            "component_id": cid,
            "template_info": ti,
            "encoder_config": encoder_config,
            "input_shape": shape,
            "latent_dim": int(mod.n_outputs),
            "is_binary": bool(ti.get("is_binary", False)),
            "identity_retain": bool(
                mod.__class__ is S3.LowDimIdentityEncoderOnly),
            "input_mean": float(mean),
            "input_std": float(std),
            "n_parameters": int(n_par),
        }
        branches_cfg.append(br_cfg)
        branch_meta_records.append({k: v for k, v in br_cfg.items()
                                    if k != "encoder_config"})
    featurizer_config = {
        "mode": "end_to_end",
        "branches": branches_cfg,
        "fusion_hidden": int(args.fusion_hidden),
        "feature_dim": int(args.feature_dim),
        "dropout": float(args.fusion_dropout),
    }
    X = {}
    y = {}
    subjects = {}
    for side in sides:
        n = len(entries_side[side])
        mat = np.empty((n, int(total_width)), dtype=np.float32)
        for i, e in enumerate(entries_side[side]):
            pieces = []
            for cid in branch_order:
                arr = np.asarray(e["branch_arrays"][cid]["array"],
                                 dtype=np.float32)
                pieces.append(arr.reshape(-1))
            mat[i] = np.concatenate(pieces, axis=0)
        X[side] = mat
        y[side] = np.asarray([int(e["label"]) for e in entries_side[side]],
                             dtype=np.int64)
        subjects[side] = [str(e["subject"]) for e in entries_side[side]]
    meta = {
        "shared_input_fingerprint": shared_fp,
        "shared_inputs_reused": False,
        "encoder_mode": "end_to_end",
        "encoder_config": encoder_config,
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "encoder_branch_recon_metrics": None,
        "encoder_fit_summaries": None,
        "encoder_parameters_sum": int(encoder_params_sum),
        "branch_order": branch_order,
        "branch_latent_dims": [int(b["latent_dim"]) for b in branches_cfg],
        "branch_records": branch_meta_records,
        "embedding_standardization": None,
        "featurizer_config": featurizer_config,
        "input_dim": int(total_width),
        "X": X, "y": y, "subjects": subjects,
        "branch_adaptation_summary": {
            side: _branch_adaptation_summary(entries_side[side],
                                             branch_order)
            for side in sides},
        "encoder_fit_on_family_common_source_train": False,
        "encoder_selected_on_family_common_source_val": False,
        "encoder_labels_excluded": True,
        "encoder_mode_note": "branch encoders are trainable jointly with "
                             "fusion and algorithm; input standardization "
                             "stats fitted on family-common source train only",
        "adaptation_loss_separate_from_encoder_recon": True,
    }
    return meta


def _scheme_results_coverage(support_info, sid, original_side_counts,
                             subset_side_counts, sides_indices, support_sides):
    per = support_info["per_scheme"][sid]["sides"]
    out = {}
    mapping = (("train", "train"), ("val", "val"),
               ("outer_test", "test"))
    for out_key, side in mapping:
        sup = per[side]
        n_common = len(support_sides[side])
        n_orig = int(original_side_counts[side])
        n_subset = int(subset_side_counts[side])
        out[out_key] = {
            "n_expected_split": n_orig,
            "n_run_subset_expected": n_subset,
            "n_common": int(n_common),
            "coverage_of_expected_split": (
                float(n_common / n_orig) if n_orig else None),
            "coverage_of_run_subset": (
                float(n_common / n_subset) if n_subset else None),
            "n_excluded_by_scheme_unavailable":
                int(sup["n_excluded_by_scheme_unavailable"]),
            "n_usable_in_scheme_but_excluded_by_family_common":
                int(sup["n_usable_in_scheme_but_excluded_by_family_common"]),
            "n_total_excluded_from_expected_split":
                int(sup["n_total_excluded"]),
            "unavailable_reason_counts":
                dict(sup["unavailable_reason_counts"]),
            "common_instance_ids_hash": support_info["families"][
                support_info["per_scheme"][sid]["family"]]["summary"][side][
                    "common_instance_ids_hash"],
        }
    return out


def process_fold(dataset, fold_id, args, out_root, cache, spec, binding,
                 fold, split_file, configured_schemes, scheme_ids,
                 algorithms, rel_index, encoder_config, device):
    import json as _json
    t_fold = time.time()
    ds = dataset
    hparam_overrides_json = _parse_json_arg(args.hparam_overrides,
                                            "hparam_overrides") or {}
    per_alg_overrides = _parse_json_arg(args.per_algorithm_hparam_overrides,
                                        "per_algorithm_hparam_overrides") or {}
    if not isinstance(per_alg_overrides, dict):
        raise ValueError("per_algorithm_hparam_overrides must be a JSON "
                         "object mapping algorithm -> overrides dict")
    fold_dir = os.path.join(out_root, ds, f"fold_{int(fold_id)}")
    os.makedirs(fold_dir, exist_ok=True)
    original_indices = OrderedDict([
        ("train", [int(i) for i in fold["train_indices"]]),
        ("val", [int(i) for i in fold["val_indices"]]),
        ("test", [int(i) for i in fold["test_indices"]]),
    ])
    original_counts = {k: len(v) for k, v in original_indices.items()}
    if not original_indices["train"] or not original_indices["val"] or \
            not original_indices["test"]:
        raise ValueError(f"{ds} fold {fold_id}: empty original split side")
    if (set(original_indices["train"]) & set(original_indices["val"])) or \
            ((set(original_indices["train"]) | set(original_indices["val"])) &
             set(original_indices["test"])):
        raise ValueError(f"{ds} fold {fold_id}: split leakage detected")
    labels_all = np.asarray(cache.meta["y"], dtype=np.int64)
    subjects_all = np.asarray([str(x) for x in cache.meta["subject"]],
                              dtype=object)
    sides_indices = OrderedDict()
    subset_info = {"applied": bool(args.max_instances_per_split is not None
                                   and int(args.max_instances_per_split) > 0),
                   "max_instances_per_split": args.max_instances_per_split,
                   "original_counts": original_counts}
    for side in ("train", "val", "test"):
        idx = original_indices[side]
        if subset_info["applied"]:
            idx = S3._select_subset_indices(
                idx, labels_all, subjects_all,
                int(args.max_instances_per_split), int(args.seed))
        sides_indices[side] = [int(x) for x in idx]
    subset_info["selected_counts"] = {k: len(v)
                                      for k, v in sides_indices.items()}
    subset_info["selected_hashes"] = {
        side: S3._stable_hash([str(spec["instances"][int(gi)]["instance_id"])
                               for gi in sides_indices[side]])
        for side in sides_indices}
    # source/test isolation
    src_ids = {str(spec["instances"][int(gi)]["instance_id"])
               for side in ("train", "val") for gi in sides_indices[side]}
    test_ids = {str(spec["instances"][int(gi)]["instance_id"])
                for gi in sides_indices["test"]}
    if src_ids & test_ids:
        raise ValueError(f"{ds} fold {fold_id}: source/test instance overlap")
    held = fold.get("held_out_identity") or {}
    held_subject = held.get("subject")
    held_identity = (held_subject if held_subject is not None else
                     f"session_fold_{held.get('fold', fold_id)}")
    train_val_subjects = {str(subjects_all[int(gi)])
                          for side in ("train", "val")
                          for gi in sides_indices[side]}
    if held.get("type") == "subject" and held_subject is not None and \
            str(held_subject) in train_val_subjects:
        raise ValueError(
            f"{ds} fold {fold_id}: held-out subject {held_subject} appears "
            f"in source train/val")
    # Resume fast-path: if every scheme x algorithm result exists with matching
    # fingerprint we skip native processing for this fold.
    # (Fingerprints depend on support hashes, so fall through when any missing.)
    existing_results = {}
    scheme_config_hashes = {
        sc["scheme_id"]: _scheme_fingerprint(sc, args, encoder_config,
                                             args.target_T)
        for sc in configured_schemes}
    all_present = True
    for sid in scheme_ids:
        for alg in algorithms:
            rp = os.path.join(fold_dir, sid, alg, "results.json")
            if not os.path.exists(rp):
                all_present = False
                break
        if not all_present:
            break
    if all_present:
        # Validate immutable provenance fields before trusting skip.
        for sid in scheme_ids:
            for alg in algorithms:
                rp = os.path.join(fold_dir, sid, alg, "results.json")
                with open(rp, encoding="utf-8") as f:
                    r = json.load(f)
                checks = {
                    "dataset": ds, "fold": int(fold_id), "scheme": sid,
                    "algorithm": alg,
                    "task_version": SPECS.TASK_VERSION,
                    "split_hash": spec.get("split_hash"),
                    "fold_hash": fold.get("fold_hash"),
                    "task_card_sha256": spec.get("task_card_sha256"),
                    "cache_manifest_sha256": cache.manifest.get(
                        "manifest_sha256"),
                    "encoder_mode": str(args.encoder_mode),
                }
                for k, v in checks.items():
                    if r.get(k) != v:
                        raise ValueError(
                            f"Refusing to reuse mismatched existing result "
                            f"{rp}: {k} stored={r.get(k)!r} expected={v!r}")
                if r.get("scheme_config_hash") != scheme_config_hashes[sid]:
                    raise ValueError(
                        f"Refusing to reuse mismatched existing result {rp}: "
                        f"scheme/config fingerprint differs")
                tc = r.get("training_config") or {}
                expected_ov = copy.deepcopy(hparam_overrides_json)
                if alg in per_alg_overrides:
                    expected_ov.update(per_alg_overrides[alg])
                # Training itself receives the per-dataset/fold derived model
                # seed, while the run config and fingerprint use the CLI base
                # seed.  Validate both explicitly (with backward compatibility
                # for earlier results that stored only training_config.seed as
                # the derived model seed).
                expected_model_seed = _derive_seed(
                    args.seed, ds, fold_id, "model")
                stored_model_seed = tc.get(
                    "model_seed", r.get("model_init_seed", tc.get("seed")))
                stored_base_seed = tc.get(
                    "base_seed", r.get("seed"))
                if stored_base_seed is not None and                         int(stored_base_seed) != int(args.seed):
                    raise ValueError(
                        f"Refusing to reuse mismatched existing result {rp}: "
                        f"base seed stored={stored_base_seed!r} "
                        f"expected={int(args.seed)!r}")
                if (tc.get("lr") != float(args.lr) or
                        tc.get("weight_decay") != float(args.weight_decay) or
                        tc.get("epochs_requested") != int(args.epochs) or
                        tc.get("early_stopping_patience") !=
                        int(args.patience) or
                        tc.get("batch_size") != int(args.batch_size) or
                        stored_model_seed is None or
                        int(stored_model_seed) != int(expected_model_seed) or
                        tc.get("seed") != int(expected_model_seed) or
                        r.get("encoder_config_hash") !=
                        ENC.encoder_config_hash(encoder_config) or
                        r.get("hparam_overrides_applied") != expected_ov):
                    raise ValueError(
                        f"Refusing to reuse mismatched existing result {rp}: "
                        f"training/run configuration differs")
                if r.get("code_provenance", {}).get(
                        "algorithms_sha256") != S3._code_provenance()[
                            "algorithms_sha256"]:
                    raise ValueError(
                        f"Refusing to reuse existing result {rp}: "
                        f"algorithms.py code hash differs")
        print(json.dumps({
            "dataset": ds, "fold": int(fold_id), "skipped_fold_resume": True,
            "existing_complete_runs": len(scheme_ids) * len(algorithms),
        }, ensure_ascii=False), flush=True)
        return {"dataset": ds, "fold": int(fold_id), "skipped_resume": True}

    # Prepare native components/treatments/adaptation for all schemes once.
    scheme_entries, prep_meta = S3.prepare_scheme_entries(
        cache, spec, fold_id, sides_indices, configured_schemes,
        args.project_root, target_T=args.target_T, rel_index=rel_index,
        verbose=True)
    support_info = S3.compute_family_support_and_exclusions(
        scheme_entries, configured_schemes, sides_indices)
    # Write per-fold provenance/support artifacts.
    SD._write_json(os.path.join(fold_dir, "support_and_coverage.json"), {
        "schema": "tactile_sequence_stage3_support/v1",
        "dataset": ds, "fold": int(fold_id),
        "task_version": SPECS.TASK_VERSION,
        "split_hash": spec.get("split_hash"),
        "fold_hash": fold.get("fold_hash"),
        "subset_selection": subset_info,
        "common_support": support_info,
        "family_comparison_note": "each scheme family (full_field, "
                                  "component) is evaluated on the common "
                                  "evaluable instance support of all "
                                  "requested schemes in that family; outer "
                                  "test subjects never contribute to "
                                  "encoder fitting/training/selection",
    })
    common_support_export = {
        "schema": "tactile_sequence_stage3_common_support_ids/v1",
        "dataset": ds, "fold": int(fold_id),
        "families": {
            fam: {"schemes": info["schemes"], "sides": {
                side: {"n_common": info["summary"][side]["n_common"],
                       "instance_ids": info["summary"][side][
                           "common_instance_ids"],
                       "global_indices": info["summary"][side][
                           "common_global_indices"],
                       "ids_hash": info["summary"][side][
                           "common_instance_ids_hash"]}
                for side in ("train", "val", "test")}}
            for fam, info in support_info["families"].items()},
    }
    SD._write_json(os.path.join(fold_dir, "common_support.json"),
                   common_support_export)
    SD._write_json(os.path.join(fold_dir, "preparation_summary.json"), {
        "schema": "tactile_sequence_stage3_preparation/v1",
        "dataset": ds, "fold": int(fold_id),
        "target_T": int(args.target_T),
        "split_hash": spec.get("split_hash"),
        "fold_hash": fold.get("fold_hash"),
        "subset_selection": subset_info,
        "needed_components": prep_meta["needed_components"],
        "treatment_status_counts": prep_meta["treatment_status_counts"],
        "adaptation_status_counts": prep_meta["adaptation_status_counts"],
        "reference_selection_counts":
            prep_meta["reference_selection_counts"],
        "n_processed_instances": prep_meta["n_processed_instances"],
        "prepare_elapsed_sec": prep_meta["prepare_elapsed_sec"],
    })
    if rel_index is not None and prep_meta.get("reference_selections"):
        S3._write_csv(
            os.path.join(fold_dir, "reference_selections.csv"),
            prep_meta["reference_selections"])
        SD._write_json(os.path.join(fold_dir, "reference_selections.json"), {
            "schema": "tactile_sequence_reference_selections/v1",
            "dataset": ds, "fold": int(fold_id),
            "n_processed_instances":
                prep_meta["n_processed_instances"],
            "counts": prep_meta["reference_selection_counts"],
            "reference_rule": dict(RR.REFERENCE_RULE),
            "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
            "selections": prep_meta["reference_selections"],
        })
    # Map scheme side entries by global_index for common support access.
    scheme_entries_by_gi = {}
    for sid in scheme_ids:
        scheme_entries_by_gi[sid] = {
            side: {int(e["global_index"]): e
                   for e in scheme_entries[sid][side]}
            for side in ("train", "val", "test")}
    class_names = [str(c) for c in cache.classes]
    n_classes = len(class_names)
    fold_runs = []
    for sc in configured_schemes:
        sid = sc["scheme_id"]
        family = sc["family"]
        fam_support_sides = support_info["families"][family]["sides"]
        entries_side = {}
        for side in ("train", "val", "test"):
            emap = scheme_entries_by_gi[sid][side]
            entries_side[side] = [emap[int(gi)] for gi in
                                  fam_support_sides[side]]
        input_meta = _prepare_scheme_inputs(
            ds, fold_id, sid, sc, scheme_config_hashes[sid], entries_side,
            fam_support_sides, args, encoder_config, device, fold_dir)
        X = input_meta["X"]
        y = input_meta["y"]
        subjects = input_meta["subjects"]
        input_dim = int(input_meta["input_dim"])
        featurizer_config = input_meta["featurizer_config"]
        shared_meta_hash = S3._stable_hash({
            "featurizer_config": featurizer_config,
            "branch_latent_dims": input_meta.get("branch_latent_dims"),
            "encoder_mode": str(args.encoder_mode),
        })
        support_hashes = {
            side: S3._stable_hash([e["instance_id"]
                                   for e in entries_side[side]])
            for side in ("train", "val", "test")}
        coverage = _scheme_results_coverage(
            support_info, sid, original_counts,
            {k: len(v) for k, v in sides_indices.items()},
            sides_indices, fam_support_sides)
        branch_adapt = input_meta["branch_adaptation_summary"]
        # Save per-scheme adaptation/branch summary separately.
        SD._write_json(os.path.join(fold_dir, sid, "scheme_input_summary.json"), {
            "schema": "tactile_sequence_stage3_scheme_input/v1",
            "dataset": ds, "fold": int(fold_id), "scheme": sid,
            "scheme_config": sc,
            "scheme_config_hash": scheme_config_hashes[sid],
            "encoder_mode": str(args.encoder_mode),
            "encoder_config": encoder_config,
            "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
            "featurizer_config": featurizer_config,
            "input_dim": input_dim,
            "branch_order": input_meta["branch_order"],
            "branch_latent_dims": input_meta.get("branch_latent_dims"),
            "branch_records_meta": [
                {k: v for k, v in br.items()
                 if k not in ("encoder_state_dict",)}
                for br in input_meta["branch_records"]],
            "encoder_branch_recon_metrics":
                input_meta.get("encoder_branch_recon_metrics"),
            "encoder_fit_summaries":
                input_meta.get("encoder_fit_summaries"),
            "encoder_parameters_sum": input_meta.get("encoder_parameters_sum"),
            "embedding_standardization":
                input_meta.get("embedding_standardization"),
            "branch_adaptation_summary": branch_adapt,
            "coverage": coverage,
            "support_hashes": support_hashes,
        })
        for alg in algorithms:
            alg_ov = copy.deepcopy(hparam_overrides_json)
            if alg in per_alg_overrides:
                if not isinstance(per_alg_overrides[alg], dict):
                    raise ValueError(
                        f"per_algorithm_hparam_overrides[{alg}] must be an "
                        f"object")
                alg_ov.update(per_alg_overrides[alg])
            fp = _run_fingerprint(
                ds, fold_id, sc, scheme_config_hashes[sid], alg, args,
                encoder_config, args.target_T, spec.get("split_hash"),
                fold.get("fold_hash"), spec.get("task_card_sha256"),
                cache.manifest.get("manifest_sha256"), support_hashes,
                subset_info["selected_hashes"], alg_ov, shared_meta_hash)
            run_dir = os.path.join(fold_dir, sid, alg)
            os.makedirs(run_dir, exist_ok=True)
            result_path = os.path.join(run_dir, "results.json")
            if os.path.exists(result_path):
                with open(result_path, encoding="utf-8") as f:
                    prev = json.load(f)
                if prev.get("run_config_fingerprint") == fp:
                    print(json.dumps({
                        "dataset": ds, "fold": int(fold_id), "scheme": sid,
                        "algorithm": alg, "skipped_existing": True,
                    }, ensure_ascii=False), flush=True)
                    fold_runs.append({"scheme": sid, "algorithm": alg,
                                      "skipped_existing": True})
                    continue
                raise ValueError(
                    f"Refusing to overwrite existing result {result_path} "
                    f"with different run fingerprint; use a new out_dir")
            model_seed = _derive_seed(args.seed, ds, fold_id, "model")
            t0 = time.time()
            train_res = S3.train_stage3_algorithm(
                X["train"], y["train"], subjects["train"],
                X["val"], y["val"], X["test"], y["test"],
                algorithm=alg, input_dim=input_dim,
                class_names=class_names, featurizer_config=featurizer_config,
                lr=args.lr, weight_decay=args.weight_decay,
                epochs=args.epochs, patience=args.patience,
                batch_size=args.batch_size, seed=model_seed,
                device=str(device), hparam_overrides=alg_ov, dataset=ds,
                steps_per_epoch=args.steps_per_epoch,
                eval_batch_size=args.eval_batch_size)
            model = train_res["model"]
            code_prov = S3._code_provenance()
            checkpoint = {
                "schema": S3.STAGE3_CHECKPOINT_SCHEMA,
                "dataset": ds,
                "fold": int(fold_id),
                "fold_hash": fold.get("fold_hash"),
                "scheme": sid,
                "algorithm": alg,
                "scheme_config": sc,
                "scheme_config_hash": scheme_config_hashes[sid],
                "treatment_config": {
                    "requested_treatment": sc["requested_treatment"],
                    "branch_treatment_map": sc["branch_treatment_map"],
                    "branch_nonapplicable_identity_retained":
                        sc["branch_nonapplicable_identity_retained"],
                    "decision_rule": sc.get("decision_rule"),
                    "pi_mapping": sc.get("pi_mapping"),
                    "treatment_order":
                        "native_derive -> native_treat -> adapt_T -> encode",
                    "reference_protocol":
                        RR.PROTOCOL_IN_SAMPLE_REL_QS
                        if any(str(t) in ("N_s", "N_B") for t in
                               (sc.get("branch_treatment_map") or {}).values())
                        else RR.PROTOCOL_NOT_APPLICABLE,
                    "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
                    "no_imputation": True,
                },
                "encoder_mode": str(args.encoder_mode),
                "encoder_config": encoder_config,
                "encoder_config_hash": ENC.encoder_config_hash(
                    encoder_config),
                "branch_order": input_meta["branch_order"],
                "branches": input_meta["branch_records"],
                "branch_latent_dims": input_meta.get("branch_latent_dims"),
                "input_dim": input_dim,
                "embedding_standardization":
                    input_meta.get("embedding_standardization"),
                "featurizer_config": featurizer_config,
                "fusion_config": {
                    "fusion_hidden": int(args.fusion_hidden),
                    "feature_dim": int(args.feature_dim),
                    "dropout": float(args.fusion_dropout),
                },
                "num_classes": int(n_classes),
                "class_names": class_names,
                "num_domains": int(train_res["n_domains"]),
                "domain_names": train_res["domain_names"],
                "hparams": train_res["hparams"],
                "hparams_defaults": train_res["hparams_defaults"],
                "hparam_overrides_applied": alg_ov,
                "algorithm_state_dict": train_res["best"]["state_dict_cpu"],
                "best_epoch": train_res["best"]["epoch"],
                "best_val_ce": train_res["best"]["val_ce"],
                "selection_criterion":
                    "minimum source-domain validation CE (outer test not "
                    "used for model or encoder selection)",
                "outer_test_used_for_model_selection": False,
                "outer_test_used_for_encoder_fit": False,
                "test_labels_used_for_fit_or_selection": False,
                "task_id": cache.manifest.get("task_id"),
                "task_version": cache.task_version,
                "task_card_sha256": cache.manifest.get("task_card_sha256"),
                "task_card_status": cache.manifest.get("task_card_status"),
                "split_file": split_file,
                "split_hash": spec.get("split_hash"),
                "split_protocol": spec.get("protocol"),
                "strict_split_cache_binding_validated": True,
                "split_cache_binding": binding,
                "cache_dir": cache.cache_dir,
                "cache_manifest_sha256": cache.manifest.get(
                    "manifest_sha256"),
                "target_T": int(args.target_T),
                "seed": int(args.seed),
                "model_init_seed": int(model_seed),
                "max_instances_per_split": args.max_instances_per_split,
                "subset_selection": subset_info,
                "support_hashes": support_hashes,
                "coverage": coverage,
                "branch_adaptation_summary": branch_adapt,
                "reference_use": {
                    "reference_index_loaded": bool(rel_index is not None),
                    "reference_protocol":
                        RR.PROTOCOL_IN_SAMPLE_REL_QS if rel_index is not None
                        else RR.PROTOCOL_NOT_APPLICABLE,
                    "reference_rule": dict(RR.REFERENCE_RULE),
                    "missing_reference_rule": dict(
                        RR.MISSING_REFERENCE_RULE),
                    "formal_independent_static_reference": False,
                    "in_sample_relative_qs_control_context": bool(
                        rel_index is not None),
                },
                "code_provenance": code_prov,
                "completed": True,
            }
            ckpt_path = os.path.join(run_dir, "best_model.pt")
            ckpt_info = S3.save_stage3_checkpoint(ckpt_path, checkpoint)
            # Save human-readable checkpoint metadata without tensors.
            SD._write_json(os.path.join(run_dir, "checkpoint_meta.json"), {
                "schema": "tactile_sequence_stage3_checkpoint_meta/v1",
                "dataset": ds, "fold": int(fold_id), "scheme": sid,
                "algorithm": alg, "path": ckpt_path,
                "sha256": ckpt_info["sha256"],
                "bytes": ckpt_info["bytes"],
                "encoder_mode": str(args.encoder_mode),
                "input_dim": input_dim,
                "branch_order": input_meta["branch_order"],
                "branch_latent_dims": input_meta.get("branch_latent_dims"),
                "featurizer_config": featurizer_config,
                "treatment_config": checkpoint["treatment_config"],
                "hparams": train_res["hparams"],
                "best_epoch": train_res["best"]["epoch"],
                "best_val_ce": train_res["best"]["val_ce"],
                "task_version": cache.task_version,
                "task_card_sha256": cache.manifest.get("task_card_sha256"),
                "split_hash": spec.get("split_hash"),
                "fold_hash": fold.get("fold_hash"),
                "cache_manifest_sha256": cache.manifest.get(
                    "manifest_sha256"),
                "seed": int(args.seed),
                "base_seed": int(args.seed),
                "model_init_seed": int(model_seed),
                "selection_criterion": checkpoint[
                    "selection_criterion"],
                "outer_test_used_for_model_selection": False,
                "loader": "domainbed.stage3_controls."
                          "load_stage3_checkpoint(path, device='cpu')",
            })
            # train curve & predictions
            S3._write_csv(os.path.join(run_dir, "train_curve.csv"),
                          train_res["history"])
            for side_key, side_name in (("train", "source_train"),
                                        ("val", "source_val"),
                                        ("test", "outer_test")):
                pred_key = "outer_test" if side_key == "test" else side_key
                S3.write_predictions_csv(
                    os.path.join(run_dir, f"{side_name}_predictions.csv"),
                    entries_side[side_key], y[side_key],
                    train_res["preds"][pred_key],
                    train_res["probs"][pred_key], class_names,
                    dataset=ds, fold=fold_id, scheme=sid, algorithm=alg,
                    split_side=side_name,
                    held_out_identity=held_identity)
            # source_val/outer_test class coverage from entries
            class_cov = {
                "source_train": S3._class_coverage_from_entries(
                    entries_side["train"], class_names),
                "source_val": S3._class_coverage_from_entries(
                    entries_side["val"], class_names),
                "outer_test": S3._class_coverage_from_entries(
                    entries_side["test"], class_names),
            }
            capacity = dict(train_res["capacity"])
            capacity["encoder_parameters_sum"] = int(
                input_meta.get("encoder_parameters_sum", 0))
            capacity["algorithm"] = alg
            capacity["encoder_mode"] = str(args.encoder_mode)
            results = {
                "schema": "tactile_sequence_stage3_result/v1",
                "dataset": ds,
                "fold": int(fold_id),
                "held_out_identity": held,
                "scheme": sid,
                "scheme_config": sc,
                "scheme_config_hash": scheme_config_hashes[sid],
                "algorithm": alg,
                "encoder_mode": str(args.encoder_mode),
                "encoder_config": encoder_config,
                "encoder_config_hash": ENC.encoder_config_hash(
                    encoder_config),
                "featurizer_config": featurizer_config,
                "input_dim": input_dim,
                "branch_order": input_meta["branch_order"],
                "branch_latent_dims": input_meta.get("branch_latent_dims"),
                "branch_records_meta": [
                    {k: v for k, v in br.items()
                     if k not in ("encoder_state_dict",)}
                    for br in input_meta["branch_records"]],
                "embedding_standardization":
                    input_meta.get("embedding_standardization"),
                "encoder_branch_recon_metrics":
                    input_meta.get("encoder_branch_recon_metrics"),
                "encoder_fit_summaries":
                    input_meta.get("encoder_fit_summaries"),
                "encoder_parameters_sum":
                    input_meta.get("encoder_parameters_sum"),
                "branch_adaptation_summary": branch_adapt,
                "adaptation_loss_separate_from_encoder_recon": True,
                "adaptation_loss_note":
                    "native derivation + treatment + fixed-T adaptation "
                    "statuses/diagnostics are recorded separately from "
                    "encoder self-reconstruction loss; no invalid entries "
                    "are imputed",
                "task_id": cache.manifest.get("task_id"),
                "task_version": cache.task_version,
                "task_card_sha256": cache.manifest.get("task_card_sha256"),
                "task_card_status": cache.manifest.get("task_card_status"),
                "split_file": split_file,
                "split_hash": spec.get("split_hash"),
                "split_protocol": spec.get("protocol"),
                "fold_hash": fold.get("fold_hash"),
                "strict_split_cache_binding_validated": True,
                "split_cache_binding": binding,
                "cache_dir": cache.cache_dir,
                "cache_manifest_sha256": cache.manifest.get(
                    "manifest_sha256"),
                "target_T": int(args.target_T),
                "T_selection": "fixed 1024 from protocol; not tuned on "
                               "outer test",
                "training_config": {
                    **train_res["training_config"],
                    "base_seed": int(args.seed),
                    "model_seed": int(model_seed),
                },
                "seed": int(args.seed),
                "base_seed": int(args.seed),
                "model_init_seed": int(model_seed),
                "hparams": train_res["hparams"],
                "hparams_defaults": train_res["hparams_defaults"],
                "hparam_overrides_applied": alg_ov,
                "batch_sampling": train_res["batch_sampling"],
                "domain_names": train_res["domain_names"],
                "num_domains": int(train_res["n_domains"]),
                "class_names": class_names,
                "num_classes": int(n_classes),
                "capacity": capacity,
                "n_parameters": int(capacity["total_parameters"]),
                "n_train": int(len(entries_side["train"])),
                "n_val": int(len(entries_side["val"])),
                "n_test_outer": int(len(entries_side["test"])),
                "n_train_expected_split": int(original_counts["train"]),
                "n_val_expected_split": int(original_counts["val"]),
                "n_test_outer_expected_split": int(original_counts["test"]),
                "n_train_run_subset_expected":
                    int(len(sides_indices["train"])),
                "n_val_run_subset_expected":
                    int(len(sides_indices["val"])),
                "n_test_outer_run_subset_expected":
                    int(len(sides_indices["test"])),
                "subset_selection": subset_info,
                "support_hashes": support_hashes,
                "coverage": coverage,
                "class_coverage_by_split": class_cov,
                "source_train_class_coverage": class_cov["source_train"],
                "source_val_class_coverage": class_cov["source_val"],
                "outer_test_class_coverage": class_cov["outer_test"],
                "support_comparison_scope": {
                    "family": family,
                    "schemes_in_family": support_info["families"][family][
                        "schemes"],
                    "support_scope": support_info.get(
                        "support_scope",
                        "intersection_across_all_configured_requested_"
                        "schemes"),
                    "all_requested_schemes_in_support_scope":
                        support_info.get("schemes_in_scope"),
                    "same_common_support_across_family_schemes": True,
                    "same_common_support_across_all_requested_schemes":
                        True,
                    "common_support_hashes": {
                        side: support_info["families"][family]["summary"][
                            side]["common_instance_ids_hash"]
                        for side in ("train", "val", "test")},
                },
                "selection": {
                    "encoder_fit_on": "family_common_source_train_only",
                    "encoder_selected_on":
                        "family_common_source_val_reconstruction_loss",
                    "algorithm_selected_on": "family_common_source_val_ce",
                    "outer_test_used_for_model_selection": False,
                    "outer_test_used_for_encoder_fit": False,
                    "outer_test_used_for_T_selection": False,
                    "test_labels_used_for_fit_or_selection": False,
                    "treatment_choice_uses_outer_test": False,
                },
                "model_selection_criterion":
                    "minimum source-domain validation CE",
                "selection_criterion":
                    "minimum source-domain validation CE (outer test not "
                    "used)",
                "outer_test_used_for_model_selection": False,
                "outer_test_used_for_encoder_fit": False,
                "outer_test_used_for_T_selection": False,
                "outer_test_evaluated_at_best_val_checkpoint": True,
                "source_domain_only_model_selection": True,
                "test_labels_used_for_fit_or_selection": False,
                "source_domain_only": True,
                "best_checkpoint": {
                    "path": ckpt_path,
                    "sha256": ckpt_info["sha256"],
                    "bytes": ckpt_info["bytes"],
                    "epoch": int(train_res["best"]["epoch"]),
                    "val_ce": float(train_res["best"]["val_ce"]),
                    "val_accuracy": train_res["best"]["val_accuracy"],
                    "val_macro_f1":
                        train_res["best"]["val_macro_f1_present_classes"],
                    "selection_criterion":
                        "minimum source-domain validation CE "
                        "(outer test not used)",
                },
                "prior": train_res["prior"],
                "metrics": {
                    "source_train": train_res["metrics"]["train"],
                    "source_val": train_res["metrics"]["val"],
                    "outer_test": train_res["metrics"]["outer_test"],
                },
                "train_history": train_res["history"],
                "timing": {
                    "algorithm_train_sec":
                        train_res["timing"]["train_loop_sec"],
                    "run_total_sec": float(time.time() - t0),
                    "fold_total_sec": float(time.time() - t_fold),
                },
                "code_provenance": code_prov,
                "reference_use": checkpoint["reference_use"],
                "treatment_config": checkpoint["treatment_config"],
                "run_config_fingerprint": fp,
                "device": str(device),
                "torch_version": torch.__version__,
                "cuda_device_name": (
                    torch.cuda.get_device_name(device)
                    if device.type == "cuda" else None),
                "completed": True,
            }
            SD._write_json(result_path, results)
            fold_runs.append({
                "scheme": sid, "algorithm": alg,
                "best_epoch": int(train_res["best"]["epoch"]),
                "val_ce": float(train_res["best"]["val_ce"]),
                "val_accuracy":
                    train_res["metrics"]["val"]["accuracy"],
                "val_macro_f1": train_res["metrics"]["val"][
                    "macro_f1_present_classes"],
                "outer_test_ce":
                    train_res["metrics"]["outer_test"]["ce"],
                "outer_test_accuracy":
                    train_res["metrics"]["outer_test"]["accuracy"],
                "outer_test_macro_f1": train_res["metrics"]["outer_test"][
                    "macro_f1_present_classes"],
                "checkpoint": ckpt_path,
                "seconds": float(time.time() - t0),
            })
            print(json.dumps({
                "dataset": ds, "fold": int(fold_id), "scheme": sid,
                "algorithm": alg, "done": True,
                "best_epoch": int(train_res["best"]["epoch"]),
                "val_ce": round(float(train_res["best"]["val_ce"]), 6),
                "val_accuracy":
                    train_res["metrics"]["val"]["accuracy"],
                "outer_test_accuracy":
                    train_res["metrics"]["outer_test"]["accuracy"],
                "outer_test_macro_f1":
                    train_res["metrics"]["outer_test"][
                        "macro_f1_present_classes"],
                "checkpoint": ckpt_path,
                "seconds": round(float(time.time() - t0), 2),
            }, ensure_ascii=False), flush=True)
    SD._write_json(os.path.join(fold_dir, "fold_run_summary.json"), {
        "schema": "tactile_sequence_stage3_fold_summary/v1",
        "dataset": ds, "fold": int(fold_id),
        "held_out_identity": held,
        "task_version": SPECS.TASK_VERSION,
        "split_hash": spec.get("split_hash"),
        "fold_hash": fold.get("fold_hash"),
        "subset_selection": subset_info,
        "support_count_summary": {
            fam: {side: info["summary"][side]["n_common"]
                  for side in ("train", "val", "test")}
            for fam, info in support_info["families"].items()},
        "runs": fold_runs,
        "fold_total_sec": float(time.time() - t_fold),
    })
    return {"dataset": ds, "fold": int(fold_id), "runs": fold_runs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(SPECS.DATASET_NAMES))
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--schemes", nargs="+", default=list(S3.DEFAULT_SCHEMES),
                    choices=list(S3.STAGE3_SCHEMES))
    ap.add_argument("--algorithms", nargs="+",
                    default=list(S3.STAGE3_ALGORITHMS),
                    choices=list(S3.STAGE3_ALGORITHMS))
    ap.add_argument("--component_set",
                    choices=["stage3_13", "representative_15"],
                    default="stage3_13")
    ap.add_argument("--components", nargs="+", default=None)
    ap.add_argument("--full_field_treatment", default="N_z")
    ap.add_argument("--component_unified_treatment", default="N_z")
    ap.add_argument("--pi_mapping", default=None,
                    help="JSON string or path mapping component_id -> "
                         "treatment_id for the optional component_pi scheme")
    ap.add_argument("--encoder_mode", choices=["frozen", "end_to_end"],
                    default="frozen")
    ap.add_argument("--encoder_latent_dim", type=int, default=8)
    ap.add_argument("--encoder_temporal_hidden", type=int, default=8)
    ap.add_argument("--encoder_temporal_hidden2", type=int, default=16)
    ap.add_argument("--encoder_spatial_hidden", type=int, default=4)
    ap.add_argument("--encoder_static_hidden", type=int, default=8)
    ap.add_argument("--encoder_decoder_channels", type=int, default=8)
    ap.add_argument("--encoder_batch_size", type=int, default=16)
    ap.add_argument("--encoder_max_epochs", type=int, default=4)
    ap.add_argument("--encoder_max_steps_per_epoch", type=int, default=12)
    ap.add_argument("--encoder_lr", type=float, default=0.01)
    ap.add_argument("--encoder_weight_decay", type=float, default=1e-4)
    ap.add_argument("--encoder_early_stop_patience", type=int, default=2)
    ap.add_argument("--lowdim_mode", choices=["identity_retain", "mlp"],
                    default="identity_retain")
    ap.add_argument("--fusion_hidden", type=int, default=64)
    ap.add_argument("--feature_dim", type=int, default=64)
    ap.add_argument("--fusion_dropout", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--steps_per_epoch", type=int, default=None)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hparam_overrides", default="{}",
                    help="JSON string/path of common algorithm hparam "
                         "overrides; validated against each algorithm's "
                         "registered hparam keys")
    ap.add_argument("--per_algorithm_hparam_overrides", default="{}",
                    help="JSON string/path mapping algorithm -> override "
                         "dict")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--allowed_cuda_devices",
                    default=S3.ALLOWED_CUDA_DEVICES_DEFAULT)
    ap.add_argument("--torch_num_threads", type=int, default=1)
    ap.add_argument("--split_dir", default=None)
    ap.add_argument("--cache_root",
                    default=SD.DEFAULT_SEQUENCE_DATA_ROOT)
    ap.add_argument("--project_root", default=SD.DEFAULT_PROJECT_ROOT)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--relative_reference_dir", default=None)
    ap.add_argument("--target_T", type=int, default=SPECS.DEFAULT_TARGET_T)
    ap.add_argument("--max_instances_per_split", type=int, default=None,
                    help="smoke-only: deterministic subject-preserving "
                         "subset per split side before preparation")
    ap.add_argument("--resume", action="store_true",
                    help="explicit resume flag; matching completed results "
                         "are skipped by default (kept for CLI compatibility)")
    ap.add_argument("--no_aggregate", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(max(1, int(args.torch_num_threads)))
    project_root = os.path.abspath(args.project_root)
    out_root = os.path.abspath(
        args.out_dir or os.path.join(project_root, "experiments",
                                     "full_sequence_har",
                                     "stage3_controls"))
    split_dir = os.path.abspath(
        args.split_dir or os.path.join(project_root, "experiments",
                                       "full_sequence_har", "splits"))
    cache_root = os.path.abspath(args.cache_root)
    os.makedirs(out_root, exist_ok=True)
    if int(args.target_T) != int(SPECS.DEFAULT_TARGET_T) and not \
            args.aggregate_only:
        raise ValueError(
            f"Stage-3 protocol fixes T={SPECS.DEFAULT_TARGET_T}; requested "
            f"T={args.target_T} must not be mixed into formal controls")
    components = (list(args.components) if args.components else
                  (S3.DEFAULT_COMPONENTS_13
                   if args.component_set == "stage3_13"
                   else S3.DEFAULT_COMPONENTS_15))
    pi_mapping_raw = _parse_json_arg(args.pi_mapping, "pi_mapping")
    schemes = S3.resolve_schemes(
        args.schemes, components, args.full_field_treatment,
        args.component_unified_treatment, pi_mapping=pi_mapping_raw)
    configured_schemes = [sc for sc in schemes if sc.get("configured")]
    skipped_schemes = [sc for sc in schemes if not sc.get("configured")]
    if not configured_schemes:
        raise ValueError(
            "No configured Stage-3 schemes to run; requested: "
            f"{args.schemes}; skipped: {[s['scheme_id'] for s in skipped_schemes]}")
    scheme_ids = [sc["scheme_id"] for sc in configured_schemes]
    algorithms = list(OrderedDict.fromkeys([str(a) for a in args.algorithms]))
    for a in algorithms:
        if a not in S3.STAGE3_ALGORITHMS:
            raise ValueError(f"Unsupported algorithm {a!r}")
    encoder_config = _encoder_config_from_args(args)
    # expected fold counts from frozen split specs
    expected_n_folds_by_dataset = OrderedDict()
    for ds in args.datasets:
        sp_path = os.path.join(split_dir, f"{ds}_split.json")
        if os.path.exists(sp_path):
            with open(sp_path, encoding="utf-8") as f:
                sp = json.load(f)
            expected_n_folds_by_dataset[ds] = [int(x["fold"])
                                               for x in sp.get("folds", [])]
    if args.aggregate_only:
        agg = S3.aggregate_stage3(
            out_root, args.datasets, scheme_ids, algorithms,
            expected_n_folds_by_dataset)
        print(json.dumps({
            "aggregate_only": True,
            "total_runs_expected": agg["total_runs_expected"],
            "total_runs_completed": agg["total_runs_completed"],
        }, ensure_ascii=False))
        return
    device = _parse_cuda_device_and_check(args)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    det_settings = _set_determinism(args.seed)
    needs_rel_ref = any(
        str(t) in ("N_s", "N_B")
        for sc in configured_schemes
        for t in (sc.get("branch_treatment_map") or {}).values())
    rel_index = None
    rel_provenance = None
    if needs_rel_ref:
        rel_index = RR.BilateralSupportRelativeReferenceIndex(
            output_dir=args.relative_reference_dir,
            project_root=project_root, verify=True)
        rel_provenance = rel_index.provenance_summary()
    run_manifest = {
        "schema": S3.STAGE3_SCHEMA,
        "argv": __import__("sys").argv,
        "args": vars(args),
        "device_resolved": str(device),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (torch.cuda.get_device_name(device)
                             if device.type == "cuda" else None),
        "task_version": SPECS.TASK_VERSION,
        "protocol_version": SPECS.PROTOCOL_VERSION,
        "target_T": int(args.target_T),
        "T_fixed": int(args.target_T),
        "components": list(components),
        "component_set": (args.component_set if args.components is None
                          else "custom"),
        "default_component_set_note": (
            "stage3_13 excludes dist.relative and dist.cop from the 15 "
            "representative components in the default joint component "
            "branch set because their frozen-adaptation output is "
            "unavailable on all UnderPressure instances (incomplete native "
            "validity) and most Self instances; no imputation is performed"
            if args.component_set == "stage3_13" and not args.components
            else None),
        "schemes_requested": list(args.schemes),
        "schemes_configured": configured_schemes,
        "schemes_skipped": skipped_schemes,
        "scheme_ids": scheme_ids,
        "algorithms": algorithms,
        "algorithm_code_provenance": S3._code_provenance(),
        "encoder_mode": str(args.encoder_mode),
        "encoder_config": encoder_config,
        "encoder_config_hash": ENC.encoder_config_hash(encoder_config),
        "fusion_config": {
            "fusion_hidden": int(args.fusion_hidden),
            "feature_dim": int(args.feature_dim),
            "dropout": float(args.fusion_dropout),
        },
        "determinism_settings": det_settings,
        "seed": int(args.seed),
        "outer_test_used_for_model_selection": False,
        "outer_test_used_for_encoder_fit": False,
        "outer_test_used_for_T_selection": False,
        "test_labels_used_for_fit_or_selection": False,
        "instance_weight_policy":
            "one complete instance = one label row; equal per-instance "
            "weight in CE; no windowing",
        "reference_provenance": rel_provenance,
        "reference_index_loaded": bool(rel_index is not None),
        "missing_reference_rule": dict(RR.MISSING_REFERENCE_RULE),
        "started_unix": time.time(),
        "resume_policy":
            "existing results with matching run_config_fingerprint are "
            "skipped; mismatching configs are refused, never overwritten",
    }
    SD._write_json(os.path.join(out_root, "run_manifest.json"), run_manifest)
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    for ds in args.datasets:
        cache_dir = os.path.join(cache_root, f"T{int(args.target_T)}", ds)
        cache = SD.SequenceCache(cache_dir)
        split_file = os.path.join(split_dir, f"{ds}_split.json")
        spec = SS.load_bound_sequence_split(split_file, cache, verify=True)
        binding = SS.validate_split_against_cache(spec, cache)
        if spec["task_version"] != cache.task_version or \
                spec["task_card_sha256"] != cache.manifest.get(
                    "task_card_sha256"):
            raise ValueError(
                f"{ds}: split/cache task version or card hash mismatch after "
                f"binding")
        folds = ([int(x) for x in args.folds] if args.folds is not None
                 else sorted(int(f["fold"]) for f in spec["folds"]))
        print(json.dumps({
            "start_dataset": ds, "folds": folds,
            "schemes": scheme_ids, "algorithms": algorithms,
            "split_hash": spec["split_hash"],
            "task_version": spec["task_version"],
            "task_card_sha256": spec["task_card_sha256"],
            "strict_split_cache_binding_validated": True,
            "device": str(device),
            "encoder_mode": str(args.encoder_mode),
            "max_instances_per_split": args.max_instances_per_split,
        }, ensure_ascii=False), flush=True)
        for fid in folds:
            fold = next((f for f in spec["folds"]
                         if int(f["fold"]) == int(fid)), None)
            if fold is None:
                raise ValueError(f"{ds}: fold {fid} not in split spec")
            process_fold(ds, int(fid), args, out_root, cache, spec, binding,
                         fold, split_file, configured_schemes, scheme_ids,
                         algorithms, rel_index, encoder_config, device)
            if not args.no_aggregate:
                S3.aggregate_stage3(
                    out_root, [ds], scheme_ids, algorithms,
                    expected_n_folds_by_dataset)
    if not args.no_aggregate:
        agg = S3.aggregate_stage3(
            out_root, args.datasets, scheme_ids, algorithms,
            expected_n_folds_by_dataset)
        print(json.dumps({
            "finished_unix": time.time(),
            "total_runs_expected": agg["total_runs_expected"],
            "total_runs_completed": agg["total_runs_completed"],
            "out_dir": out_root,
        }, ensure_ascii=False), flush=True)
    else:
        print(json.dumps({
            "finished_unix": time.time(),
            "no_aggregate": True,
            "out_dir": out_root,
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
