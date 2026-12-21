"""Tests for the Stage-3 unified-treatment control group implementation."""
from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import OrderedDict

import numpy as np
import torch

from domainbed import algorithms as ALG
from domainbed import hparams_registry as HR
from domainbed import stage3_controls as S3
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_relative_reference as RR
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_splits as SS


def _synthetic_loaded_self(N=36, hz=30.0, seed=0):
    rng = np.random.RandomState(seed)
    X = (rng.rand(N, 2, 4, 12).astype(np.float32) * 5.0 + 2.0)
    V = np.ones_like(X, dtype=bool)
    rec = {
        "dataset": "TactileSelfAction",
        "instance_id": "SyntheticSelf:S5:S5011",
        "subject": "S5", "class_name": "test", "class_index": 0,
        "label": 0, "split_group": "SyntheticSelf:S5:S5011",
        "condition": {}, "source_path": None, "source_files": [],
        "boundary_status": "pending_audit",
    }
    meta = {
        "N_native": N, "native_hz": hz, "native_start": 0.0,
        "native_last_timestamp": (N - 1) / hz,
        "duration_support_sec": N / hz,
        "native_valid_all": True, "native_valid_fraction": 1.0,
        "validity_rule": "synthetic all valid", "invalid_frame_count": 0,
        "layout": [2, 4, 12], "raw_unit": "ADC_amplitude_counts",
        "field_unit": "ADC_amplitude", "area_conversion": "proxy 1.0",
        "source_metadata": {}, "raw_time_stats": {},
    }
    return {
        "record": rec, "dataset": "TactileSelfAction",
        "X": X, "raw_input": X, "V": V, "meta": meta,
    }


def _tiny_encoder_config():
    return ENC.merge_encoder_config({
        "latent_dim": 4,
        "temporal_hidden": 4,
        "temporal_hidden2": 8,
        "spatial_hidden": 2,
        "static_hidden": 2,
        "decoder_channels": 2,
        "decoder_init_len": 4,
        "batch_size": 2,
        "max_epochs": 1,
        "max_steps_per_epoch": 1,
        "early_stop_patience": 1,
        "lowdim_mode": "identity_retain",
    })


class TestStage3Algorithms(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.feat_cfg = {
            "mode": "frozen_fusion", "input_dim": 16,
            "fusion_hidden": 8, "feature_dim": 8, "dropout": 0.0,
        }
        self.x = torch.randn(4, 16)
        self.y = torch.tensor([0, 1, 2, 0])
        self.minibatches = [(self.x[:2], self.y[:2]),
                            (self.x[2:], self.y[2:])]

    def test_five_algorithms_instantiate_update_forward_default_hparams(self):
        seen = {}
        for alg in S3.STAGE3_ALGORITHMS:
            model, hp_def, hp = S3.make_algorithm_model(
                alg, 16, 3, 2, "SyntheticStage3", self.feat_cfg,
                lr=None, weight_decay=None, seed=0)
            self.assertIn(type(model).__module__, ("domainbed.algorithms",
                                                   "domainbed.algorithms"))
            self.assertEqual(type(model).__name__, alg)
            self.assertEqual(type(model.featurizer).__name__,
                             "Stage3FusionFeaturizer")
            self.assertIn("tactile_stage3_featurizer_config", model.hparams)
            # Algorithm-specific registered defaults are not changed.
            for key in ("lambda", "grad_penalty", "d_steps_per_g_step",
                        "mlp_width", "mlp_depth", "mlp_dropout", "lr_g",
                        "lr_d"):
                if key in hp_def:
                    self.assertEqual(model.hparams[key], hp_def[key],
                                     (alg, key))
            for key in ("irm_lambda", "irm_penalty_anneal_iters"):
                if key in hp_def:
                    self.assertEqual(model.hparams[key], hp_def[key],
                                     (alg, key))
            for key in ("mmd_gamma", "groupdro_eta"):
                if key in hp_def:
                    self.assertEqual(model.hparams[key], hp_def[key],
                                     (alg, key))
            before = [p.detach().clone() for p in model.parameters()]
            r1 = model.update(self.minibatches)
            self.assertIsInstance(r1, dict)
            for k, v in r1.items():
                try:
                    self.assertTrue(np.isfinite(float(v)), (alg, k, v))
                except (TypeError, ValueError):
                    pass
            if alg == "DANN":
                r2 = model.update(self.minibatches)
                self.assertIn("disc_loss", r2)
            logits = model.predict(self.x)
            self.assertEqual(tuple(logits.shape), (4, 3))
            self.assertTrue(torch.isfinite(logits).all())
            changed = sum(
                float((p.detach() - b).abs().sum())
                for p, b in zip(model.parameters(), before))
            self.assertGreater(changed, 0.0, alg)
            cap = S3.model_capacity_summary(model, alg)
            self.assertGreater(cap["total_parameters"], 0)
            self.assertGreater(cap["featurizer_parameters"], 0)
            self.assertEqual(cap["classifier_parameters"], 8 * 3 + 3)
            seen[alg] = cap
        # ERM/CORAL/IRM/GroupDRO share identical task-model capacity.
        for alg in ("ERM", "CORAL", "IRM", "GroupDRO"):
            self.assertEqual(seen[alg]["total_parameters"],
                             seen["ERM"]["total_parameters"])

    def test_training_loop_metrics_equal_weight_and_test_label_isolation(self):
        rng = np.random.RandomState(0)
        Xtr = rng.randn(8, 16).astype(np.float32)
        ytr = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
        subj_tr = ["A"] * 4 + ["B"] * 4
        Xva = Xtr[:4].copy()
        yva = ytr[:4].copy()
        Xte = Xtr[:4].copy()
        yte = ytr[:4].copy()
        base = None
        for alg in S3.STAGE3_ALGORITHMS:
            res = S3.train_stage3_algorithm(
                Xtr, ytr, subj_tr, Xva, yva, Xte, yte,
                algorithm=alg, input_dim=16,
                class_names=["c0", "c1"], featurizer_config=self.feat_cfg,
                lr=1e-3, weight_decay=0.0, epochs=2, patience=2,
                batch_size=8, seed=0, device="cpu", dataset="SyntheticStage3")
            self.assertEqual(res["training_config"]["algorithm"], alg)
            self.assertGreaterEqual(res["best"]["epoch"], 1)
            self.assertTrue(np.isfinite(res["best"]["val_ce"]))
            for side in ("train", "val", "outer_test"):
                m = res["metrics"][side]
                for key in ("ce", "accuracy", "macro_f1_present_classes",
                            "class_coverage_fraction",
                            "no_input_prior_ce",
                            "no_input_prior_accuracy",
                            "no_input_prior_macro_f1_present_classes"):
                    self.assertIn(key, m, (alg, side, key))
            self.assertEqual(res["prior"]["source"],
                             "family_common_source_train_labels")
            self.assertFalse(res["best"][
                "outer_test_used_for_model_selection"])
            self.assertEqual(res["batch_sampling"]["per_domain_per_step"],
                             max(2, 8 // 2))
            if alg == "ERM":
                base = res
        # Changing only outer-test labels must not change fitted/selected model
        # or predicted probabilities (no test-label leakage into training).
        Xte2 = Xte.copy()
        yte2 = 1 - yte
        res2 = S3.train_stage3_algorithm(
            Xtr, ytr, subj_tr, Xva, yva, Xte2, yte2,
            algorithm="ERM", input_dim=16, class_names=["c0", "c1"],
            featurizer_config=self.feat_cfg, lr=1e-3, weight_decay=0.0,
            epochs=2, patience=2, batch_size=8, seed=0, device="cpu",
            dataset="SyntheticStage3")
        for k, v in base["best"]["state_dict_cpu"].items():
            torch.testing.assert_close(v, res2["best"]["state_dict_cpu"][k])
        np.testing.assert_allclose(base["probs"]["outer_test"],
                                   res2["probs"]["outer_test"], atol=1e-6)
        self.assertEqual(base["best"]["epoch"], res2["best"]["epoch"])


class TestStage3SchemesAndSupport(unittest.TestCase):
    def test_resolve_schemes_unified_applicability_and_pi_reserved(self):
        comps = ["field.full", "load.total", "mask.contact",
                 "time.first_contact"]
        schemes = S3.resolve_schemes(
            list(S3.STAGE3_SCHEMES), comps, "N_z", "N_z", pi_mapping=None)
        by_id = {s["scheme_id"]: s for s in schemes}
        self.assertEqual(by_id["full_field_raw"]["branch_treatment_map"],
                         {"field.full": "N0"})
        self.assertEqual(by_id["full_field_treated"]["branch_treatment_map"],
                         {"field.full": "N_z"})
        self.assertEqual(by_id["component_raw"]["branch_treatment_map"],
                         {c: "N0" for c in comps})
        cu = by_id["component_unified"]
        self.assertEqual(cu["branch_treatment_map"]["field.full"], "N_z")
        self.assertEqual(cu["branch_treatment_map"]["load.total"], "N_z")
        # mask.contact zscore_mode None -> explicit N/A identity retained
        self.assertEqual(cu["branch_treatment_map"]["mask.contact"], "N0")
        self.assertTrue(cu["branch_nonapplicable_identity_retained"][
            "mask.contact"])
        self.assertEqual(cu["branch_treatment_map"]["time.first_contact"],
                         "N0")
        self.assertTrue(cu["branch_nonapplicable_identity_retained"][
            "time.first_contact"])
        pi = by_id["component_pi"]
        self.assertFalse(pi["configured"])
        self.assertEqual(pi["status"], "reserved_not_configured")
        schemes_pi = S3.resolve_schemes(
            ["component_pi"], comps, "N_z", "N_z",
            pi_mapping={"field.full": "N_z", "mask.contact": "N_z"})
        p = [s for s in schemes_pi if s["scheme_id"] == "component_pi"][0]
        self.assertTrue(p["configured"])
        self.assertEqual(p["branch_treatment_map"]["field.full"], "N_z")
        # mask.contact not N_z applicable -> N0 explicit N/A
        self.assertEqual(p["branch_treatment_map"]["mask.contact"], "N0")
        self.assertTrue(p["branch_nonapplicable_identity_retained"][
            "mask.contact"])
        self.assertEqual(p["pi_mapping"]["field.full"], "N_z")
        with self.assertRaises(KeyError):
            S3.resolve_schemes(["full_field_treated"], ["field.full"],
                               "N_not_a_treatment", "N_z")

    def test_missing_reference_and_not_applicable_variant_status(self):
        loaded = _synthetic_loaded_self(N=36, seed=2)
        comps, ctx_native, sensor, refs = SC.compute_native_components(
            loaded, component_ids=["field.full", "mask.contact"],
            project_root=SD.DEFAULT_PROJECT_ROOT)
        nm = loaded["meta"]
        neutral, rel_ctx, rel_protocol = S3._reference_contexts(
            loaded, sensor, None)
        self.assertEqual(rel_protocol, RR.PROTOCOL_NOT_APPLICABLE)
        v_nz = S3._prepare_variant(
            "field.full", comps["field.full"], "N_z", neutral, None, nm,
            16, RR.PROTOCOL_NOT_APPLICABLE, "sid")
        self.assertTrue(v_nz["usable"])
        self.assertEqual(v_nz["status"], "applied")
        self.assertEqual(v_nz["template_info"]["template"],
                         "SpatioTemporalEncoder")
        v_na = S3._prepare_variant(
            "mask.contact", comps["mask.contact"], "N_z", neutral, None,
            nm, 16, RR.PROTOCOL_NOT_APPLICABLE, "sid")
        self.assertFalse(v_na["usable"])
        self.assertEqual(v_na["status"], "not_applicable")
        # Missing reference for N_s yields explicit missing_reference, no
        # fallback or fabricated values.
        missing_ctx = SC.build_treatment_context(
            loaded, sensor, reference=None,
            reference_protocol=RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING)
        v_ns = S3._prepare_variant(
            "field.full", comps["field.full"], "N_s", missing_ctx, None, nm,
            16, RR.PROTOCOL_IN_SAMPLE_REL_QS_MISSING, "sid")
        self.assertFalse(v_ns["usable"])
        self.assertEqual(v_ns["status"], "missing_reference")
        self.assertIsNone(v_ns["array"])
        self.assertIsNotNone(v_ns["unusable_reason"])
        # N_z remains independent of reference availability.
        v_indep = S3._prepare_variant(
            "field.full", comps["field.full"], "N_z", neutral, None, nm,
            16, RR.PROTOCOL_NOT_APPLICABLE, "sid")
        self.assertTrue(v_indep["usable"])

    def test_family_common_support_and_exclusion_counts(self):
        def mk(gi, sid, usable, reasons=None):
            return {
                "global_index": gi, "instance_id": f"{sid}:{gi}",
                "subject": f"S{gi}", "label": 0, "class_name": "c",
                "split_side": "train", "scheme_id": sid, "usable": usable,
                "unusable_reasons": list(reasons or []),
                "branches": {}, "branch_arrays": {},
                "branch_treatment_status": {},
                "branch_applied_treatment": {},
                "branch_requested_treatment": {},
                "branch_fallback_to_identity": {},
                "reference": {},
            }
        schemes = [
            {"scheme_id": "component_raw", "family": "component",
             "configured": True},
            {"scheme_id": "component_unified", "family": "component",
             "configured": True},
        ]
        entries = {
            "component_raw": {
                "train": [mk(0, "component_raw", True),
                          mk(1, "component_raw", True),
                          mk(2, "component_raw", False,
                             ["field.full:native_only_incomplete_validity"])],
                "val": [mk(3, "component_raw", True)],
                "test": [mk(4, "component_raw", False,
                            ["dist.cop:missing_reference"])],
            },
            "component_unified": {
                "train": [mk(0, "component_unified", False,
                             ["field.full:missing_reference"]),
                          mk(1, "component_unified", True),
                          mk(2, "component_unified", False,
                             ["field.full:native_only_incomplete_validity"])],
                "val": [mk(3, "component_unified", True)],
                "test": [mk(4, "component_unified", False,
                            ["dist.cop:missing_reference"])],
            },
        }
        sides = {"train": [0, 1, 2], "val": [3], "test": [4]}
        sup = S3.compute_family_support_and_exclusions(entries, schemes, sides)
        fam = sup["families"]["component"]
        self.assertEqual(fam["sides"]["train"], [1])
        self.assertEqual(fam["sides"]["val"], [3])
        self.assertEqual(fam["sides"]["test"], [])
        self.assertAlmostEqual(
            fam["summary"]["train"]["coverage_of_expected_split"], 1 / 3)
        raw_tr = sup["per_scheme"]["component_raw"]["sides"]["train"]
        self.assertEqual(raw_tr["n_excluded_by_scheme_unavailable"], 1)
        self.assertEqual(raw_tr["n_usable_in_scheme_but_excluded_by_family_"
                                "common"], 1)
        self.assertIn("native_only_incomplete_validity",
                      raw_tr["unavailable_reason_counts"])
        uni_tr = sup["per_scheme"]["component_unified"]["sides"]["train"]
        self.assertIn("missing_reference",
                      uni_tr["unavailable_reason_counts"])


class TestStage3Checkpoint(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.mkdtemp(prefix="stage3_ckpt_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _fit_branch(self, cid, template_info, arrays, val_arrays, seed=0):
        cfg = _tiny_encoder_config()
        fitter = ENC.fit_component_encoder(
            arrays, None, val_arrays, None, template_info, config=cfg,
            seed=seed, device="cpu")
        return S3.frozen_branch_from_fitter(fitter)

    def test_frozen_encoder_fusion_checkpoint_roundtrip_and_fields(self):
        rng = np.random.RandomState(0)
        ti_a = {"component_id": "field.mean",
                "template": "StaticFieldEncoder",
                "input_shape": [1, 2, 2], "is_binary": False,
                "loss_type": "mse"}
        ti_b = {"component_id": "time.contact_duration_foot",
                "template": "LowDimEncoder", "input_shape": [2],
                "is_binary": False, "loss_type": "none_identity_retain"}
        tr_a = [rng.randn(1, 2, 2).astype(np.float32) for _ in range(4)]
        va_a = [rng.randn(1, 2, 2).astype(np.float32) for _ in range(2)]
        tr_b = [rng.randn(2).astype(np.float32) for _ in range(4)]
        va_b = [rng.randn(2).astype(np.float32) for _ in range(2)]
        ba = self._fit_branch("field.mean", ti_a, tr_a, va_a, seed=0)
        bb = self._fit_branch("time.contact_duration_foot", ti_b, tr_b,
                              va_b, seed=1)
        branches = OrderedDict([("field.mean", ba),
                                ("time.contact_duration_foot", bb)])
        branch_order = list(branches.keys())
        branch_records = [
            S3.branch_encoder_checkpoint_record(cid, br, extra={
                "labels_used_for_encoder_fit": False})
            for cid, br in branches.items()]
        # Synthetic instance arrays (train 4, val 2, test 2).
        arrs = {
            "train": {"field.mean": tr_a,
                      "time.contact_duration_foot": tr_b},
            "val": {"field.mean": va_a,
                    "time.contact_duration_foot": va_b},
            "test": {"field.mean": va_a,
                     "time.contact_duration_foot": va_b},
        }
        y = {"train": np.array([0, 1, 0, 1], dtype=np.int64),
             "val": np.array([0, 1], dtype=np.int64),
             "test": np.array([1, 0], dtype=np.int64)}
        subj = {"train": ["A", "A", "B", "B"], "val": ["A", "B"],
                "test": ["A", "B"]}
        raw_emb = {}
        for side in ("train", "val", "test"):
            zs = [branches[cid].encode_numpy_arrays(
                arrs[side][cid], batch_size=2) for cid in branch_order]
            raw_emb[side] = np.concatenate(zs, axis=1)
        emb_mean, emb_std = S3.compute_embedding_standardization(
            raw_emb["train"])
        X = {s: ((raw_emb[s] - emb_mean) / emb_std).astype(np.float32)
             for s in ("train", "val", "test")}
        feat_cfg = {"mode": "frozen_fusion",
                    "input_dim": int(X["train"].shape[1]),
                    "fusion_hidden": 8, "feature_dim": 8, "dropout": 0.0}
        for alg in S3.STAGE3_ALGORITHMS:
            res = S3.train_stage3_algorithm(
                X["train"], y["train"], subj["train"],
                X["val"], y["val"], X["test"], y["test"],
                algorithm=alg, input_dim=feat_cfg["input_dim"],
                class_names=["c0", "c1"], featurizer_config=feat_cfg,
                lr=1e-3, weight_decay=0.0, epochs=1, patience=1,
                batch_size=4, seed=0, device="cpu",
                dataset="TactileMovePortAction")
            ckpt = {
                "schema": S3.STAGE3_CHECKPOINT_SCHEMA,
                "dataset": "SyntheticStage3", "fold": 0,
                "scheme": "component_raw", "algorithm": alg,
                "scheme_config": {"scheme_id": "component_raw",
                                  "family": "component",
                                  "branches": branch_order,
                                  "requested_treatment": "N0",
                                  "branch_treatment_map": {c: "N0" for c in
                                                           branch_order}},
                "scheme_config_hash": "synthetic_scheme_hash",
                "treatment_config": {"requested_treatment": "N0",
                                     "no_imputation": True},
                "encoder_mode": "frozen",
                "encoder_config": _tiny_encoder_config(),
                "encoder_config_hash": ENC.encoder_config_hash(
                    _tiny_encoder_config()),
                "branch_order": branch_order,
                "branches": branch_records,
                "branch_latent_dims": [int(b.latent_dim)
                                       for b in branches.values()],
                "input_dim": int(X["train"].shape[1]),
                "embedding_standardization": {
                    "source": "family_common_source_train_only",
                    "mean": [float(v) for v in emb_mean.tolist()],
                    "std": [float(v) for v in emb_std.tolist()],
                },
                "featurizer_config": feat_cfg,
                "num_classes": 2,
                "class_names": ["c0", "c1"],
                "num_domains": 2,
                "domain_names": ["A", "B"],
                "hparams": res["hparams"],
                "hparams_defaults": res["hparams_defaults"],
                "algorithm_state_dict": res["best"]["state_dict_cpu"],
                "best_epoch": res["best"]["epoch"],
                "best_val_ce": res["best"]["val_ce"],
                "selection_criterion":
                    "minimum source-domain validation CE (outer test not "
                    "used for model or encoder selection)",
                "outer_test_used_for_model_selection": False,
                "outer_test_used_for_encoder_fit": False,
                "test_labels_used_for_fit_or_selection": False,
                "task_version": SPECS.TASK_VERSION,
                "task_card_sha256": "card_sha", "split_hash": "split_hash",
                "fold_hash": "fold_hash", "cache_manifest_sha256": "cache",
                "target_T": 16, "seed": 0,
                "code_provenance": S3._code_provenance(),
                "completed": True,
            }
            path = os.path.join(self.tmp, f"{alg}.pt")
            info = S3.save_stage3_checkpoint(path, ckpt)
            self.assertTrue(os.path.exists(path))
            self.assertEqual(len(info["sha256"]), 64)
            loaded = S3.load_stage3_checkpoint(path, device="cpu")
            self.assertEqual(loaded.algorithm, alg)
            self.assertEqual(loaded.scheme, "component_raw")
            self.assertEqual(loaded.encoder_mode, "frozen")
            self.assertEqual(loaded.branch_order, branch_order)
            logits0, probs0, preds0 = loaded.predict_from_fusion_input(
                X["val"])
            # compare with the saved source-val predictions of this run
            np.testing.assert_allclose(probs0, res["probs"]["val"],
                                       atol=1e-6)
            np.testing.assert_array_equal(preds0, res["preds"]["val"])
            logits1, probs1, preds1 = loaded.predict_from_branch_arrays(
                {"field.mean": va_a,
                 "time.contact_duration_foot": va_b}, batch_size=2)
            np.testing.assert_allclose(probs1, probs0, atol=1e-6)
            np.testing.assert_array_equal(preds1, preds0)
            ck = loaded.checkpoint
            self.assertEqual(ck["task_version"], SPECS.TASK_VERSION)
            self.assertFalse(ck["outer_test_used_for_model_selection"])
            self.assertFalse(ck["test_labels_used_for_fit_or_selection"])
            self.assertIn("branches", ck)
            self.assertIn("algorithm_state_dict", ck)
            self.assertTrue(all("encoder_state_dict" in b
                                for b in ck["branches"]))

    def test_end_to_end_checkpoint_roundtrip(self):
        rng = np.random.RandomState(1)
        ti_a = {"component_id": "field.mean",
                "template": "StaticFieldEncoder",
                "input_shape": [1, 2, 2], "is_binary": False,
                "loss_type": "mse"}
        ti_b = {"component_id": "curve", "template": "TimeCurveEncoder",
                "input_shape": [16, 2], "is_binary": False,
                "loss_type": "mse"}
        cfg = _tiny_encoder_config()
        branches_cfg = [
            {"component_id": "field.mean", "template_info": ti_a,
             "encoder_config": cfg, "input_mean": 0.0, "input_std": 1.0},
            {"component_id": "curve", "template_info": ti_b,
             "encoder_config": cfg, "input_mean": 0.0, "input_std": 1.0},
        ]
        feat_cfg = {"mode": "end_to_end", "branches": branches_cfg,
                    "fusion_hidden": 8, "feature_dim": 8, "dropout": 0.0}
        width = 1 * 2 * 2 + 16 * 2
        Xtr = rng.randn(4, width).astype(np.float32)
        Xva = rng.randn(2, width).astype(np.float32)
        ytr = np.array([0, 1, 0, 1], dtype=np.int64)
        yva = np.array([0, 1], dtype=np.int64)
        res = S3.train_stage3_algorithm(
            Xtr, ytr, ["A", "A", "B", "B"], Xva, yva, Xva, yva,
            algorithm="ERM", input_dim=width, class_names=["c0", "c1"],
            featurizer_config=feat_cfg, lr=1e-3, weight_decay=0.0,
            epochs=1, patience=1, batch_size=4, seed=0, device="cpu",
            dataset="SyntheticStage3")
        ckpt = {
            "schema": S3.STAGE3_CHECKPOINT_SCHEMA,
            "dataset": "SyntheticStage3", "fold": 0,
            "scheme": "component_raw", "algorithm": "ERM",
            "encoder_mode": "end_to_end",
            "branch_order": ["field.mean", "curve"],
            "branches": [
                {"component_id": "field.mean", "input_shape": [1, 2, 2]},
                {"component_id": "curve", "input_shape": [16, 2]},
            ],
            "branch_latent_dims": [4, 4],
            "input_dim": width,
            "embedding_standardization": None,
            "featurizer_config": feat_cfg,
            "num_classes": 2, "class_names": ["c0", "c1"],
            "num_domains": 2, "domain_names": ["A", "B"],
            "hparams": res["hparams"],
            "hparams_defaults": res["hparams_defaults"],
            "algorithm_state_dict": res["best"]["state_dict_cpu"],
            "best_epoch": res["best"]["epoch"],
            "best_val_ce": res["best"]["val_ce"],
            "selection_criterion": "minimum source-domain validation CE",
            "outer_test_used_for_model_selection": False,
            "task_version": SPECS.TASK_VERSION,
            "completed": True,
        }
        path = os.path.join(self.tmp, "e2e.pt")
        S3.save_stage3_checkpoint(path, ckpt)
        loaded = S3.load_stage3_checkpoint(path, device="cpu")
        self.assertEqual(loaded.encoder_mode, "end_to_end")
        a_flat = Xva[:, :4].reshape(2, 1, 2, 2)
        b_flat = Xva[:, 4:].reshape(2, 16, 2)
        logits, probs, preds = loaded.predict_from_branch_arrays(
            {"field.mean": a_flat, "curve": b_flat})
        np.testing.assert_allclose(probs, res["probs"]["val"], atol=1e-6)
        np.testing.assert_array_equal(preds, res["preds"]["val"])


class TestStage3SplitIsolationAndArtifacts(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.mkdtemp(prefix="stage3_artifacts_test_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_frozen_split_binding_and_outer_test_subject_isolation(self):
        root = SD.DEFAULT_PROJECT_ROOT
        split_dir = os.path.join(root, "experiments", "full_sequence_har",
                                 "splits")
        cache_root = os.path.join(root, "data",
                                  "domainbed_tactile_full_sequence", "T1024")
        checked = 0
        for ds in SPECS.DATASET_NAMES:
            sp_path = os.path.join(split_dir, f"{ds}_split.json")
            cache_dir = os.path.join(cache_root, ds)
            if not (os.path.exists(sp_path) and os.path.isdir(cache_dir)):
                continue
            cache = SD.SequenceCache(cache_dir)
            spec = SS.load_bound_sequence_split(sp_path, cache, verify=True)
            binding = SS.validate_split_against_cache(spec, cache)
            self.assertTrue(binding["row_level_binding_verified"])
            self.assertTrue(binding["held_out_identity_verified"])
            self.assertEqual(spec["task_version"], cache.task_version)
            self.assertEqual(spec["task_card_sha256"],
                             cache.manifest.get("task_card_sha256"))
            subjects = [str(x) for x in cache.meta["subject"]]
            self.assertFalse(spec.get("old_window_split_compatible", False))
            for fold in spec["folds"]:
                tr = {int(i) for i in fold["train_indices"]}
                va = {int(i) for i in fold["val_indices"]}
                te = {int(i) for i in fold["test_indices"]}
                self.assertFalse(tr & va)
                self.assertFalse((tr | va) & te)
                held = fold.get("held_out_identity") or {}
                if held.get("type") == "subject":
                    hs = str(held["subject"])
                    self.assertFalse(any(subjects[i] == hs
                                         for i in (tr | va)))
                    self.assertTrue(all(subjects[i] == hs for i in te))
            # Tampering a cache label row must be rejected by strict binding.
            bad = copy.copy(cache)
            bad.meta = {k: np.array(v, copy=True)
                        for k, v in cache.meta.items()}
            bad.meta["y"][0] = (int(bad.meta["y"][0]) + 1) % max(
                1, cache.num_classes) if cache.num_classes > 1 else 0
            if cache.num_classes > 1:
                with self.assertRaises(ValueError):
                    SS.validate_split_against_cache(spec, bad)
            checked += 1
        if checked == 0:
            self.skipTest("frozen caches/splits not present")

    def test_scheme_support_uses_only_source_labels_and_provenance(self):
        # Mechanism check: family-common support membership is determined by
        # instance usability/ids, not by outer-test labels.
        loaded = _synthetic_loaded_self(N=36, seed=4)
        comps, _, sensor, _ = SC.compute_native_components(
            loaded, component_ids=["field.full"],
            project_root=SD.DEFAULT_PROJECT_ROOT)
        nm = loaded["meta"]
        neutral, _, _ = S3._reference_contexts(loaded, sensor, None)
        v1 = S3._prepare_variant(
            "field.full", comps["field.full"], "N0", neutral, None, nm,
            16, RR.PROTOCOL_NOT_APPLICABLE, "sid")
        self.assertTrue(v1["usable"])
        v2 = S3._prepare_variant(
            "field.full", comps["field.full"], "N_z", neutral, None, nm,
            16, RR.PROTOCOL_NOT_APPLICABLE, "sid")
        self.assertTrue(v2["usable"])
        # No reference objects are attached to reference-independent results.
        self.assertIsNone(v1["reference_is_formal_independent_static_"
                             "reference"])

    def test_aggregate_outputs_fields_and_checkpoint_index(self):
        out = os.path.join(self.tmp, "out")
        ds = "TactileSelfAction"
        base = {
            "dataset": ds, "fold": 0,
            "held_out_identity": {"type": "subject", "subject": "S5"},
            "scheme": "full_field_raw", "scheme_config": {
                "family": "full_field", "requested_treatment": "N0"},
            "algorithm": "ERM", "encoder_mode": "frozen",
            "task_version": SPECS.TASK_VERSION,
            "task_card_sha256": "card", "split_hash": "split",
            "fold_hash": "fold", "target_T": 1024,
            "n_train": 10, "n_val": 4, "n_test_outer": 2,
            "n_train_expected_split": 20, "n_val_expected_split": 8,
            "n_test_outer_expected_split": 2,
            "coverage": {
                "train": {"n_expected_split": 20, "n_common": 10,
                          "coverage_of_expected_split": 0.5,
                          "n_excluded_by_scheme_unavailable": 5,
                          "n_usable_in_scheme_but_excluded_by_family_common": 5,
                          "unavailable_reason_counts": {"x": 5}},
                "val": {"n_expected_split": 8, "n_common": 4,
                        "coverage_of_expected_split": 0.5,
                        "n_excluded_by_scheme_unavailable": 2,
                        "n_usable_in_scheme_but_excluded_by_family_common": 2,
                        "unavailable_reason_counts": {}},
                "outer_test": {"n_expected_split": 2, "n_common": 2,
                               "coverage_of_expected_split": 1.0,
                               "n_excluded_by_scheme_unavailable": 0,
                               "n_usable_in_scheme_but_excluded_by_family_"
                               "common": 0,
                               "unavailable_reason_counts": {}},
            },
            "metrics": {
                "source_val": {
                    "ce": 1.0, "accuracy": 0.5,
                    "macro_f1_present_classes": 0.5,
                    "class_coverage_fraction": 1.0,
                    "missing_reference_classes": "",
                    "no_input_prior_ce": 0.7,
                    "no_input_prior_accuracy": 0.5,
                    "no_input_prior_macro_f1_present_classes": 0.33,
                },
                "outer_test": {
                    "ce": 1.1, "accuracy": 0.6,
                    "macro_f1_present_classes": 0.55,
                    "class_coverage_fraction": 1.0,
                    "missing_reference_classes": "",
                    "no_input_prior_ce": 0.7,
                    "no_input_prior_accuracy": 0.5,
                    "no_input_prior_macro_f1_present_classes": 0.33,
                },
            },
            "best_checkpoint": {"path": "/tmp/ckpt.pt", "sha256": "abc",
                                "bytes": 10, "epoch": 3, "val_ce": 1.0},
            "training_config": {"epochs_completed": 3, "lr": 1e-3},
            "capacity": {"total_parameters": 100,
                         "featurizer_parameters": 50,
                         "encoder_parameters_sum": 20},
            "timing": {"fold_total_sec": 1.0},
            "completed": True,
        }
        for alg, sid in (("ERM", "full_field_raw"),
                         ("DANN", "full_field_raw")):
            r = copy.deepcopy(base)
            r["algorithm"] = alg
            r["scheme"] = sid
            p = os.path.join(out, ds, "fold_0", sid, alg, "results.json")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump(r, f)
        agg = S3.aggregate_stage3(
            out, [ds], ["full_field_raw"], ["ERM", "DANN"],
            expected_n_folds_by_dataset={ds: [0]})
        self.assertEqual(agg["total_runs_completed"], 2)
        for fn in ("all_fold_metrics.csv", "summary_by_dataset.json",
                   "summary_by_scheme_algorithm.csv",
                   "completion_matrix.json", "checkpoint_index.json",
                   "coverage_and_exclusions.csv"):
            self.assertTrue(os.path.exists(os.path.join(out, fn)), fn)
        with open(os.path.join(out, "all_fold_metrics.csv"),
                  encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        row = rows[0]
        for key in ("source_val_ce", "source_val_accuracy",
                    "source_val_macro_f1_present_classes",
                    "source_val_class_coverage_fraction",
                    "source_val_no_input_prior_ce",
                    "outer_test_ce", "outer_test_accuracy",
                    "outer_test_macro_f1_present_classes",
                    "outer_test_no_input_prior_ce"):
            self.assertIn(key, row)
        self.assertEqual(row["outer_test_used_for_model_selection"], "False")
        idx = json.load(open(os.path.join(out, "checkpoint_index.json"),
                             encoding="utf-8"))
        self.assertEqual(idx["n_checkpoints"], 2)
        self.assertEqual(idx["checkpoints"][0]["scheme"], "full_field_raw")

    def test_minimal_fold_smoke_eight_runs_and_checkpoint_reload(self):
        root = SD.DEFAULT_PROJECT_ROOT
        split = os.path.join(root, "experiments", "full_sequence_har", "splits",
                             "TactileSelfAction_split.json")
        cache = os.path.join(root, "data", "domainbed_tactile_full_sequence",
                             "T1024", "TactileSelfAction")
        if not (os.path.exists(split) and os.path.isdir(cache)):
            self.skipTest("frozen TactileSelfAction cache/split not present")
        out = os.path.join(self.tmp, "smoke")
        env = dict(os.environ)
        env["PYTHONPATH"] = os.path.join(root, "DomainBed") + os.pathsep + \
            env.get("PYTHONPATH", "")
        cmd = [
            sys.executable, "-m",
            "domainbed.scripts.run_tactile_sequence_stage3_controls",
            "--datasets", "TactileSelfAction", "--folds", "0",
            "--schemes", "full_field_raw", "full_field_treated",
            "component_raw", "component_unified",
            "--algorithms", "ERM", "DANN", "CORAL", "IRM", "GroupDRO",
            "--components", "field.full",
            "--max_instances_per_split", "8",
            "--epochs", "1", "--patience", "1",
            "--encoder_max_epochs", "1",
            "--encoder_max_steps_per_epoch", "1",
            "--encoder_batch_size", "4",
            "--fusion_hidden", "8", "--feature_dim", "8",
            "--lr", "1e-3", "--seed", "0", "--device", "cpu",
            "--torch_num_threads", "1",
            "--out_dir", out,
        ]
        r = subprocess.run(cmd, cwd=root, env=env, capture_output=True,
                           text=True, timeout=300)
        if r.returncode != 0:
            self.fail(f"smoke failed:\nSTDOUT:\n{r.stdout[-2000:]}\n"
                      f"STDERR:\n{r.stderr[-3000:]}")
        comp = json.load(open(os.path.join(out, "completion_matrix.json"),
                              encoding="utf-8"))
        self.assertEqual(comp["total_runs_completed"], 20)
        self.assertEqual(comp["total_runs_expected"], 9 * 4 * 5)
        ckpt_paths = []
        for sid in ("full_field_raw", "full_field_treated",
                    "component_raw", "component_unified"):
            for alg in S3.STAGE3_ALGORITHMS:
                rp = os.path.join(out, "TactileSelfAction", "fold_0", sid,
                                  alg, "results.json")
                self.assertTrue(os.path.exists(rp), rp)
                res = json.load(open(rp, encoding="utf-8"))
                self.assertTrue(res["completed"])
                self.assertEqual(res["scheme"], sid)
                self.assertEqual(res["algorithm"], alg)
                self.assertEqual(res["task_version"], SPECS.TASK_VERSION)
                self.assertTrue(res["strict_split_cache_binding_validated"])
                self.assertFalse(res["outer_test_used_for_model_selection"])
                self.assertFalse(res["outer_test_used_for_encoder_fit"])
                self.assertFalse(res["test_labels_used_for_fit_or_selection"])
                self.assertEqual(res["target_T"], 1024)
                self.assertIn("coverage", res)
                self.assertEqual(res["support_comparison_scope"]["family"],
                                 "full_field" if sid.startswith("full_field")
                                 else "component")
                for side in ("source_val", "outer_test"):
                    m = res["metrics"][side]
                    for key in ("ce", "accuracy",
                                "macro_f1_present_classes",
                                "class_coverage_fraction",
                                "no_input_prior_ce",
                                "no_input_prior_accuracy"):
                        self.assertIn(key, m)
                cp = res["best_checkpoint"]["path"]
                self.assertTrue(os.path.exists(cp))
                self.assertTrue(os.path.exists(os.path.join(
                    os.path.dirname(rp), "checkpoint_meta.json")))
                ckpt_paths.append(cp)
        # Recorded seed metadata keeps base seed and derived model seed
        # separate for every run.
        for sid in ("full_field_raw", "full_field_treated",
                    "component_raw", "component_unified"):
            for alg in S3.STAGE3_ALGORITHMS:
                res = json.load(open(os.path.join(
                    out, "TactileSelfAction", "fold_0", sid, alg,
                    "results.json"), encoding="utf-8"))
                self.assertEqual(res["base_seed"], 0)
                self.assertEqual(res["seed"], 0)
                self.assertEqual(res["training_config"]["base_seed"], 0)
                self.assertEqual(res["training_config"]["model_seed"],
                                 res["model_init_seed"])
                self.assertEqual(res["training_config"]["seed"],
                                 res["model_init_seed"])
        # Exact same configuration must resume cleanly (must compare the
        # derived model seed, not the CLI base seed).
        r_resume = subprocess.run(cmd, cwd=root, env=env,
                                  capture_output=True, text=True,
                                  timeout=300)
        self.assertEqual(r_resume.returncode, 0,
                         r_resume.stdout[-2000:] + "\n" +
                         r_resume.stderr[-3000:])
        self.assertIn("skipped_fold_resume", r_resume.stdout)
        # A changed seed must be rejected instead of silently reusing results.
        cmd_bad = list(cmd)
        cmd_bad[cmd_bad.index("--seed") + 1] = "1"
        r_bad = subprocess.run(cmd_bad, cwd=root, env=env,
                              capture_output=True, text=True, timeout=300)
        self.assertNotEqual(r_bad.returncode, 0)
        combined = r_bad.stdout + r_bad.stderr
        self.assertTrue(
            "training/run configuration differs" in combined or
            "base seed stored" in combined, combined[-2000:])
        # Reload checkpoint and check deterministic forward on saved schema.
        loaded = S3.load_stage3_checkpoint(ckpt_paths[0], device="cpu")
        x = np.random.RandomState(0).randn(2, loaded.input_dim).astype(
            np.float32)
        l1, p1, pr1 = loaded.predict_from_fusion_input(x)
        l2, p2, pr2 = loaded.predict_from_fusion_input(x)
        np.testing.assert_allclose(p1, p2, atol=1e-7)
        self.assertEqual(tuple(l1.shape), (2, len(loaded.class_names)))
        # Shared encoder bundle / features exist for frozen mode.
        feat_path = os.path.join(out, "TactileSelfAction", "fold_0",
                                 "component_raw", "shared_inputs",
                                 "features.npz")
        self.assertTrue(os.path.exists(feat_path))
        self.assertTrue(os.path.exists(os.path.join(
            out, "checkpoint_index.json")))


if __name__ == "__main__":
    unittest.main()
