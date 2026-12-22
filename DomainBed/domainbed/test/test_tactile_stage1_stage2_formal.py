"""Tests for the formal Stage-1/Stage-2 runner helpers: adaptation
conventions, identity action-stratified/pooled controls, shared-support
no-leakage evaluation, checkpoint save/load/sha, provenance and coverage."""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace
from collections import OrderedDict

import numpy as np
import torch

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_stage1_axis_objects as S1
from domainbed import tactile_stage2_decoupling as S2
from domainbed import tactile_stage2_evaluation as EV
from domainbed import tactile_stage1_stage2_formal as F


def _records():
    recs = []
    for subj in ("S1", "S2", "S3"):
        for act, lab in (("walk", 0), ("run", 1)):
            for rep in range(4):
                recs.append({
                    "instance_id": f"{subj}_{act}_{rep}",
                    "subject": subj,
                    "class_name": act,
                    "label": lab,
                    "recording_id": f"{subj}_{act}_rec{rep}",
                    "split_group": f"{subj}_{act}_rec{rep}",
                })
    return recs


class TestFormalAdaptation(unittest.TestCase):
    def test_continuous_partial_validity_nearest_masked_and_full_fft(self):
        T, C, H, W = 12, 2, 2, 2
        arr = np.arange(T * C * H * W, dtype=float).reshape(T, C, H, W)
        valid = np.ones_like(arr, bool)
        valid[3, 0, 0, 0] = False
        res = OPS.ObjectResult("x.time_field", arr, valid,
                               status="defined", unit="u")
        spec = {"object_id": "x.time_field", "structure": "time_field",
                "policy": "continuous_fft_resample",
                "template": "SpatioTemporalEncoder", "kind": "continuous",
                "binary": False, "time_axis": True}
        ad = F.adapt_object_result(res, spec, {"N_native": T})
        self.assertTrue(ad["available"])
        self.assertEqual(ad["adaptation"]["policy"],
                         "continuous_nearest_masked_partial_validity")
        self.assertFalse(ad["adaptation"]["fft_used"])
        self.assertIsNotNone(ad["mask"])
        self.assertFalse(ad["mask"].all())
        # full validity -> FFT resample path
        res2 = OPS.ObjectResult("x.time_field", arr, np.ones_like(valid),
                                status="defined", unit="u")
        ad2 = F.adapt_object_result(res2, spec, {"N_native": T})
        self.assertTrue(ad2["available"])
        self.assertEqual(ad2["adaptation"]["policy"],
                         "continuous_fft_resample")
        self.assertTrue(ad2["adaptation"]["fft_used"])
        self.assertEqual(ad2["array"].shape[0], F.TARGET_T)
        # static/lowdim unchanged, no T expansion
        st = OPS.ObjectResult("x.static", np.ones((2, H, W)),
                              np.ones((2, H, W), bool), status="defined")
        ad3 = F.adapt_object_result(st, {
            "object_id": "x.static", "structure": "static_field",
            "policy": "static_or_lowdim_no_temporal_expansion",
            "template": "StaticFieldEncoder", "kind": "continuous",
            "binary": False, "time_axis": False}, {"N_native": T})
        self.assertEqual(ad3["array"].shape, (2, H, W))
        # binary nearest
        b = np.zeros((8, 2), float)
        b[:, 0] = 0.0
        b[:, 1] = 1.0
        bres = OPS.ObjectResult("event.foot_contact_state", b,
                                np.ones_like(b, bool), status="defined")
        ad4 = F.adapt_object_result(bres, {
            "object_id": "event.foot_contact_state",
            "structure": "time_curve", "policy": "binary_nearest_native",
            "template": "TimeCurveEncoder", "kind": "binary", "binary": True,
            "time_axis": True}, {"N_native": 8})
        self.assertTrue(ad4["available"])
        self.assertEqual(ad4["adaptation"]["policy"],
                         "binary_nearest_native")
        self.assertEqual(ad4["array"].shape[0], F.TARGET_T)

    def test_interval_summary_convention_shape_and_values(self):
        table = np.asarray([[0, 1, 3, 3, 0.1, 0.4, 0.3],
                            [1, 5, 5, 1, 0.5, 0.6, 0.1]], float)
        intervals = [
            {"foot_index": 0, "n_contact_frames": 3,
             "observed_duration_seconds": 0.3, "truncated": False},
            {"foot_index": 1, "n_contact_frames": 1,
             "observed_duration_seconds": 0.1, "truncated": True},
        ]
        res = OPS.ObjectResult(
            "event.contact_intervals", table, np.ones(table.shape, bool),
            status="defined", unit="interval_table",
            meta={"intervals": intervals, "n_intervals": 2,
                  "n_truncated_intervals": 1})
        ad = F.adapt_object_result(res, F.stage1_object_structure(
            "event.contact_intervals"), {})
        self.assertTrue(ad["available"])
        self.assertEqual(ad["array"].shape, (1, 16))
        # foot0 n=1,trunc=0,frames=3,total=0.3; foot1 n=1,trunc=1,frames=1
        self.assertEqual(float(ad["array"][0, 0]), 1.0)
        self.assertEqual(float(ad["array"][0, 1]), 0.0)
        self.assertEqual(float(ad["array"][0, 2]), 3.0)
        self.assertAlmostEqual(float(ad["array"][0, 3]), 0.3)
        self.assertEqual(float(ad["array"][0, 8]), 1.0)
        self.assertEqual(float(ad["array"][0, 9]), 1.0)
        self.assertIn("implementation convention",
                      ad["interval_summary"]["convention"])

    def test_layout_not_applicable_up_gradient_and_scope_excluded(self):
        spec = F.stage1_object_structure("spatial.grad_grid_row",
                                         dataset="TactileUnderPressureAction")
        self.assertEqual(spec["structure"], "layout_not_applicable")
        res = OPS.ObjectResult("spatial.grad_grid_row", None, None,
                               status="layout_not_applicable")
        ad = F.adapt_object_result(res, spec, {})
        self.assertFalse(ad["available"])
        self.assertEqual(ad["status"], "layout_not_applicable")
        self.assertNotIn("time.temporal_centroid", F.STAGE1_EVAL_OBJECT_IDS)
        self.assertIn("time.temporal_centroid", F.STAGE1_SCOPE_EXCLUDED_IDS)
        self.assertEqual(len(F.PAIRING_IDS), 12)

    def test_one_dimensional_time_curve_and_multistat_factor_shapes(self):
        arr = np.arange(6, dtype=float)
        res = OPS.ObjectResult("bilateral.load_sum", arr,
                               np.ones_like(arr, bool), status="defined")
        ad = F.adapt_object_result(res, F.stage1_object_structure(
            "bilateral.load_sum"), {"N_native": 6})
        self.assertTrue(ad["available"])
        self.assertEqual(ad["array"].shape, (F.TARGET_T, 1))
        self.assertTrue(ad["time_curve_1d_reshaped_to_T_by_1"])
        # T3 multi-stat factor: two static fields [2,H,W] -> [4,H,W]
        def _ad(arr):
            return {"available": True, "array": np.asarray(
                arr, dtype=np.float32), "mask": None}
        mean_a = _ad(np.ones((2, 2, 2), np.float32))
        std_a = _ad(np.ones((2, 2, 2), np.float32) * 2)
        th3 = F._combine_two_factor_theta(mean_a, std_a, "T3")
        self.assertTrue(th3["available"])
        self.assertEqual(th3["array"].shape, (4, 2, 2))
        self.assertEqual(th3["template"], "StaticFieldEncoder")
        # T4 multi-stat factor: two [2] vectors -> [4] low-dim
        mean_4 = _ad(np.ones((2,), np.float32))
        std_4 = _ad(np.ones((2,), np.float32) * 2)
        th4 = F._combine_two_factor_theta(mean_4, std_4, "T4")
        self.assertTrue(th4["available"])
        self.assertEqual(th4["array"].shape, (4,))
        self.assertEqual(th4["template"], "LowDimEncoder")
        # same-rank broadcast e.g B1 theta [T,1] -> [T,2]
        rb = np.ones((8, 2), np.float32)
        tb = np.ones((8, 1), np.float32) * 3
        outb, _ = F._concat_joint_arrays([rb, tb], [None, None],
                                         "time_curve")
        self.assertEqual(outb.shape, (8, 4))
        self.assertTrue(np.all(outb[:, 2:] == 3))

    def test_joint_broadcast_concat_conventions(self):
        # time field [T,2,H,W] with curve [T,2] theta -> [T,4,H,W]
        P, C, H, W = 8, 2, 2, 2
        r = np.ones((P, C, H, W), np.float32)
        th = np.ones((P, C), np.float32) * 2
        out, mask = F._concat_joint_arrays([r, th], [None, None],
                                           "time_field")
        self.assertEqual(out.shape, (P, 4, H, W))
        # T3/T4 three-way special concat
        mean = np.ones((C, H, W), np.float32)
        std = np.ones((C, H, W), np.float32) * 3
        out3, _ = F._concat_joint_arrays([r, mean, std], [None, None, None],
                                         "time_field")
        self.assertEqual(out3.shape, (P, 6, H, W))
        # static field theta flattened broadcast over H,W then channel concat
        rs = np.ones((2, H, W), np.float32)
        ths = np.ones((2,), np.float32)
        outs, _ = F._concat_joint_arrays([rs, ths], [None, None],
                                         "static_field")
        self.assertEqual(outs.shape, (4, H, W))
        # lowdim flattened concatenation
        rl = np.ones((2,), np.float32)
        thl = np.ones((3,), np.float32)
        outl, _ = F._concat_joint_arrays([rl, thl], [None, None], "lowdim")
        self.assertEqual(outl.shape, (5,))
        # B1: R[T,2] + theta[T] -> theta broadcast -> [T,4]
        rb = np.ones((P, 2), np.float32)
        tb = np.ones((P,), np.float32)
        outb, _ = F._concat_joint_arrays([rb, tb], [None, None], "time_curve")
        self.assertEqual(outb.shape, (P, 4))

    def test_pairing_delta_assembly_formulas_and_subterm_aliases(self):
        def _br(name, loss, status="evaluated"):
            return {
                "branch": name, "status": status, "evaluated": status == "evaluated",
                "loss_R_Q": loss, "U_Q": 0.1 if loss is not None else None,
                "metrics": {"test": {"ce": loss, "accuracy": 0.5},
                            "val": {"ce": loss, "accuracy": 0.5}},
                "coverage": {}, "checkpoint": {"checkpoint_saved": False},
            }
        branches = OrderedDict([
            ("X", _br("X", 1.0)), ("theta", _br("theta", 0.8)),
            ("R", _br("R", 0.9)), ("joint", _br("joint", 0.5)),
            ("theta_mean", _br("theta_mean", 0.85)),
            ("theta_std", _br("theta_std", 0.95)),
        ])
        protocol_rec = {
            "protocol_key": "task_loso", "protocol_type": "task_loso",
            "action": None, "target_kind": "classification",
            "protocol": {"protocol": "task_loso", "target": "Y"}}
        out = F._assemble_pairing_result(
            pairing_id="T3", protocol_rec=protocol_rec,
            branches_out=branches)
        d = out["deltas"]
        self.assertAlmostEqual(d["Delta_Q(R;X)"], 0.1)
        self.assertAlmostEqual(d["Delta_Q(theta|R)"], 0.4)
        self.assertAlmostEqual(d["Delta_Q(R|theta)"], 0.3)
        self.assertAlmostEqual(d["Delta_Q_best"], 0.3)
        self.assertTrue(out["evaluated"])
        self.assertIn("theta_mean", out["factor_subterms"])
        self.assertIn("theta_std", out["factor_subterms"])
        self.assertIn("theta_joint", out["factor_subterms"])
        # missing primary branch -> not evaluated
        b2 = dict(branches)
        b2["R"] = {"branch": "R", "status": "insufficient_data",
                   "evaluated": False, "loss_R_Q": None}
        out2 = F._assemble_pairing_result(
            pairing_id="T3", protocol_rec=protocol_rec, branches_out=b2)
        self.assertFalse(out2["evaluated"])
        self.assertIsNone(out2["deltas"]["Delta_Q_best"])


class _FakeCache:
    def __init__(self, item_arrays, key_specs, branch_map,
                 protocol_ids):
        self._items = item_arrays
        self.keys = OrderedDict((k, {"shape": list(s["shape"])})
                                for k, s in key_specs.items())
        self._specs = key_specs
        self.branch_map = OrderedDict(branch_map)
        self.instance_ids = list(protocol_ids)
        self.meta = {"conventions": {"target_T_fixed": F.TARGET_T}}

    def key_spec(self, key):
        return dict(self._specs[key])

    def key_static_meta(self, key):
        s = dict(self._specs[key])
        s.pop("shape", None)
        return s

    def branch_input_spec(self, key):
        m = self.key_static_meta(key)
        return {"template": m["template"], "kind": m.get("kind",
                                                          "continuous"),
                "structure": m["structure"], "binary": False,
                "policy": m.get("policy"), "input_key": key}

    def is_available(self, key, iid):
        if key not in self._items:
            return False, "key_missing"
        if str(iid) in self._items[key]:
            return True, None
        return False, "item_missing"

    def get_items(self, key, ids):
        return {str(i): copy.deepcopy(self._items[key][str(i)])
                for i in ids}

    def load_native_summary(self):
        return {"stage1_objects": {
            "time.load_total_mean": {
                "status_counts": {"defined": 24}, "coverage_fraction": {}}},
            "stage2_pairings": {"S1": {
                "n_instances": 24, "status_counts": {"defined": 24},
                "recovery_status_counts": {"passed": 24},
                "recovery_passed_counts": {"True": 24},
                "recovery_max_abs_error_max": 0.0,
                "recovery_max_rel_error_max": 0.0, "epsilon_values": [],
                "state_sums": {}, "support_coverage_fraction_of_mother_valid":
                {"n": 24, "min": 1.0, "mean": 1.0, "max": 1.0}}}}

    def native_recovery_for_protocol(self, pair_id, ids):
        return {
            "pairing_id": pair_id, "n_instances_in_protocol": len(ids),
            "status_counts": {"defined": len(ids)},
            "recovery_status_counts": {"passed": len(ids)},
            "recovery_passed_counts": {"True": len(ids)},
            "recovery_max_abs_error_max": 0.0,
            "recovery_max_rel_error_max": 0.0,
            "epsilon_values": [], "n_failed_recovery": 0,
            "state_sums": {}, "support_coverage_fraction_of_mother_valid":
            {"n": len(ids), "min": 1.0, "mean": 1.0, "max": 1.0},
            "support_flag_counts": {},
        }


class TestFormalProtocolEvaluationAndCheckpoints(unittest.TestCase):
    def test_shared_support_no_leakage_checkpoint_save_load_and_reuse(self):
        recs = _records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        all_ids = [r["instance_id"] for r in recs]
        rng = np.random.RandomState(0)
        base_items = {}
        for r in recs:
            lbl = 0.0 if r["class_name"] == "walk" else 1.0
            base_items[r["instance_id"]] = {
                "array": np.asarray(
                    [lbl + 0.05 * rng.randn(), 1.0 + 0.05 * rng.randn()],
                    dtype=np.float32)}
        item_arrays = {
            "time.load_total_mean": {k: copy.deepcopy(v)
                                     for k, v in base_items.items()},
            "field.load": {k: copy.deepcopy(v)
                           for k, v in base_items.items()},
            "spatial.load_total": {k: copy.deepcopy(v)
                                   for k, v in base_items.items()},
            "stage2::S1::R": {k: copy.deepcopy(v)
                              for k, v in base_items.items()},
            "stage2::S1::joint": {k: copy.deepcopy(v)
                                  for k, v in base_items.items()},
        }
        spec = {"shape": [2], "structure": "lowdim",
                "policy": "static_or_lowdim_no_temporal_expansion",
                "template": "LowDimEncoder", "kind": "continuous",
                "binary": False, "time_axis": False}
        key_specs = {k: dict(spec) for k in item_arrays}
        branch_map = {"S1": {
            "pairing_id": "S1", "name": "S1",
            "roles": {"X": {"input_key": "field.load"},
                      "theta": {"input_key": "time.load_total_mean"},
                      "R": {"input_key": "stage2::S1::R"},
                      "joint": {"input_key": "stage2::S1::joint"}},
            "subterm_roles": {}, "mother_object_id": "field.load",
            "factor_object_ids": ["time.load_total_mean"],
            "remainder_structure": "lowdim"}}
        cache = _FakeCache(item_arrays, key_specs, branch_map, all_ids)
        binding = {
            "task_id": "synthetic", "task_version": "full_sequence_har.v2",
            "split_hash": "split_hash_x", "split_file": "synthetic.json",
            "task_card_sha256": "task_card_x",
            "cache_manifest_sha256": "cache_manifest_x",
            "split_spec": {"folds": [{"fold": 0, "fold_hash": "fh0"}]},
        }
        tmp = tempfile.mkdtemp(prefix="tacl_formal_test_")
        try:
            enc_cfg = {"latent_dim": 4, "max_epochs": 1,
                       "max_steps_per_epoch": 1, "batch_size": 4}
            ro_cfg = {"steps": 3, "mlp_steps": 3, "eval_every": 3,
                      "nonlinear_readout": True, "mlp_hidden": 4,
                      "seed": 0}
            evaluator = F.SharedBranchEvaluator(
                device="cpu", seed=0, encoder_config=enc_cfg,
                readout_config=ro_cfg, item_loader=cache.get_items)
            tsum = F._protocol_summary(
                task, "task_loso", None, "TactileSelfAction", binding, 0,
                ["walk", "run"])
            tsum["protocol_key"] = "task_loso"
            prec = {"protocol_key": "task_loso",
                    "protocol_type": "task_loso", "action": None,
                    "protocol": task, "summary": tsum,
                    "aux_features_by_id": None, "aux_tag": None,
                    "target_kind": "classification"}
            s1_res = F.run_stage1_protocol(
                prec, cache, evaluator,
                stage1_out_dir=os.path.join(tmp, "s1"),
                dataset="TactileSelfAction", fold=0, binding=binding,
                fingerprint="fp_test", object_ids=["time.load_total_mean"],
                result_path=os.path.join(tmp, "s1_protocol.json"))
            obj = s1_res["objects"]["time.load_total_mean"]
            self.assertTrue(obj["evaluated"])
            self.assertFalse(obj["labels_used_for_encoder_fit"])
            self.assertFalse(obj["test_labels_used_for_fit_or_selection"])
            ck = obj["checkpoint"]
            self.assertTrue(ck["checkpoint_saved"])
            val = F.validate_checkpoint_dir(ck["dir"])
            self.assertTrue(val["valid"], val["errors"])
            self.assertIsNotNone(val["selected_epoch"])
            self.assertIn("predictions.json", val["files"])
            self.assertEqual(val["provenance_split_hash"], "split_hash_x")
            self.assertEqual(val["provenance_task_card_sha256"],
                             "task_card_x")
            # tamper detection
            pred_path = os.path.join(ck["dir"], "predictions.json")
            with open(pred_path, "a", encoding="utf-8") as f:
                f.write(" ")
            val_bad = F.validate_checkpoint_dir(ck["dir"])
            self.assertFalse(val_bad["valid"])
            self.assertTrue(any("sha256 mismatch" in e
                                for e in val_bad["errors"]))
            # Stage-2 uses same common support/input key -> shared fit reused
            s2_res = F.run_stage2_protocol(
                prec, cache, evaluator,
                stage2_out_dir=os.path.join(tmp, "s2"),
                dataset="TactileSelfAction", fold=0, binding=binding,
                fingerprint="fp_test", pairing_ids=["S1"],
                result_path=os.path.join(tmp, "s2_protocol.json"))
            pr = s2_res["pairings"]["S1"]
            self.assertTrue(pr["evaluated"])
            self.assertTrue(pr["labels_isolated_from_encoders"])
            self.assertEqual(pr["branches"]["theta"]["shared_fit"]["fit_id"],
                             obj["shared_fit"]["fit_id"])
            # theta branch shares Stage-1 fit on identical support/protocol
            self.assertTrue(pr["branches"]["theta"]["shared_fit"]["reused"])
            self.assertEqual(evaluator.n_fits, 4)
            self.assertEqual(evaluator.n_reuses, 1)
            self.assertTrue(os.path.exists(os.path.join(tmp,
                                                        "s2_protocol.json")))
            self.assertEqual(s1_res["coverage_summary"]["evaluated_count"], 1)
            self.assertEqual(
                s1_res["coverage_summary"]["checkpoint_saved_count"], 1)
            self.assertGreaterEqual(s2_res["coverage_summary"]
                                    ["checkpoint_saved_count"], 4)
            self.assertTrue(pr["labels_isolated_from_encoders"])
            self.assertIn("Delta_Q_best", pr["deltas"])
            self.assertIsNotNone(pr["protocol_common_support"]["common_counts"])
            self.assertEqual(
                obj["registry_entry"]["object_id"], "time.load_total_mean")
            prov_path = os.path.join(ck["dir"], "provenance.json")
            self.assertTrue(os.path.exists(prov_path))
            prov = F._read_json(prov_path)["provenance"]
            self.assertEqual(prov["protocol_key"], "task_loso")
            self.assertFalse(prov["labels_used_for_encoder_fit"])
            self.assertEqual(prov["adapter_cache_schema"],
                             F.ADAPTED_CACHE_SCHEMA)
            # Different common support must NOT reuse the same fit.
            common2 = {
                "train": task["splits"]["train"]["instance_ids"],
                "val": task["splits"]["val"]["instance_ids"][:-1],
                "test": task["splits"]["test"]["instance_ids"],
            }
            res_nr, info_nr = evaluator.evaluate(
                task, "task_loso", "time.load_total_mean", common2,
                {"template": "LowDimEncoder", "kind": "continuous"},
                target_kind="classification",
                labels_by_id=task["label_by_instance_id"],
                class_names=task["classes"], branch_name="time.load_total_mean")
            self.assertFalse(info_nr["reused"])
            self.assertNotEqual(info_nr["fit_id"], obj["shared_fit"]["fit_id"])
            # leakage validator accepts synthetic protocol result files
            leak = F._validate_protocol_result_leakage(
                os.path.join(tmp, "s1"), os.path.join(tmp, "s2"),
                ["TactileSelfAction"])
            self.assertTrue(leak["valid"], leak["errors"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_identity_action_stratified_and_pooled_controls(self):
        recs = _records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        records = task["instances"]
        ident = EV.build_identity_protocol(
            records, held_out_subject="S3", per_action=True, seed=0)
        self.assertEqual(ident["status"], "sufficient")
        self.assertNotIn("S3", set(ident["splits"]["train"]["subjects"]))
        self.assertNotIn("S3", set(ident["splits"]["test"]["subjects"]))
        iso = EV.validate_protocol_isolation(task, ident)
        self.assertTrue(iso["valid"], iso["errors"])
        # per-action filtered protocol
        filtered = [r for r in records if r["action"] == "walk"]
        ident_act = EV.build_identity_protocol(
            filtered, held_out_subject="S3", per_action=True, seed=0)
        self.assertEqual(ident_act["status"], "sufficient")
        sup = F._compact_identity_support(ident_act,
                                          action_class_names=["walk", "run"])
        self.assertEqual(sup["actions"], ["walk"])
        self.assertGreater(sup["n_cells_with_test"], 0)
        self.assertTrue(all(c["action"] == "walk"
                            for c in sup["cells"]))
        # pooled multi-action protocol + identity x action support
        pooled = EV.build_identity_protocol(
            records, held_out_subject="S3", per_action=False, seed=0)
        self.assertEqual(pooled["status"], "sufficient")
        sup_p = F._compact_identity_support(pooled,
                                            action_class_names=["walk", "run"])
        self.assertEqual(set(sup_p["actions"]), {"walk", "run"})
        cells = {(c["identity"], c["action"]): c for c in sup_p["cells"]}
        self.assertTrue(any("walk" in k[1] for k in cells))
        # action one-hot feature helper
        aux = EV.action_onehot_features(records, ["walk", "run"])
        self.assertEqual(aux["dim"], 2)
        self.assertEqual(len(aux["features_by_instance_id"]),
                         len(records))
        # evaluation with auxiliary action features produces action-only and
        # (Y,X) readouts on identical support, and branch-only/action/joint
        # metrics all present with label isolation
        rng = np.random.RandomState(1)
        items = {}
        for r in records:
            subj = 0.0 if r["subject"] == "S1" else 1.0
            items[r["instance_id"]] = np.asarray(
                [subj + 0.05 * rng.randn(),
                 0.3 * subj + 0.05 * rng.randn()], dtype=np.float32)
        ro_cfg = {"steps": 3, "mlp_steps": 3, "eval_every": 3,
                  "nonlinear_readout": True, "mlp_hidden": 4, "seed": 0}
        res = EV.evaluate_branch_on_protocol(
            pooled, items, target_kind="classification",
            class_names=pooled["classes"],
            labels_by_id=pooled["label_by_instance_id"],
            branch_spec={"template": "LowDimEncoder"},
            readout_config=ro_cfg,
            encoder_config={"max_epochs": 1, "max_steps_per_epoch": 1},
            device="cpu", seed=0,
            aux_features_by_id=aux["features_by_instance_id"])
        self.assertTrue(res["evaluated"])
        aux_res = res["aux_action_controls"]
        self.assertIsNotNone(aux_res)
        self.assertIn("action_only", aux_res)
        self.assertIn("joint_XY", aux_res)
        self.assertIsNotNone(
            aux_res["action_only"]["linear"]["metrics_test_normalized"]["ce"])
        self.assertIsNotNone(
            aux_res["joint_XY"]["linear"]["metrics_test_normalized"]["ce"])
        self.assertGreater(aux_res["joint_embedding_dim"],
                           aux_res["branch_embedding_dim"])
        self.assertFalse(res["labels_used_for_encoder_fit"])
        # identity insufficient support recorded, no recording split
        recs2 = []
        for subj in ("S1", "S2"):
            for rep in range(4):
                recs2.append({
                    "instance_id": f"{subj}_walk_{rep}", "subject": subj,
                    "class_name": "walk", "label": 0,
                    "recording_id": f"{subj}_walk_rec{rep}",
                    "split_group": f"{subj}_walk_rec{rep}"})
        recs2.append({
            "instance_id": "S1_run_0", "subject": "S1",
            "class_name": "run", "label": 1,
            "recording_id": "S1_run_rec0",
            "split_group": "S1_run_rec0"})
        ident_ins = EV.build_identity_protocol(
            recs2, held_out_subject="S3", per_action=True, seed=0)
        sup_ins = F._compact_identity_support(ident_ins)
        self.assertGreaterEqual(sup_ins["n_strata_insufficient"], 1)
        self.assertGreaterEqual(sup_ins["insufficient_rows_count"], 1)
        all_ids = set()
        for side in ("train", "val", "test"):
            all_ids |= set(ident_ins["splits"][side]["instance_ids"])
        self.assertNotIn("S1_run_0", all_ids)


    def test_layout_not_applicable_placeholder_in_stage1_protocol_no_crash(self):
        recs = _records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        all_ids = [r["instance_id"] for r in recs]
        layout_key = "spatial.grad_grid_row"
        key_specs = {layout_key: {
            "shape": [], "structure": "layout_not_applicable",
            "policy": "layout_not_applicable", "template": None,
            "kind": None, "status": "layout_not_applicable",
            "note": "layout_not_applicable: 1x16 sparse storage",
            "binary": False, "time_axis": False}}
        cache = _FakeCache({}, key_specs, {}, all_ids)
        binding = {
            "task_id": "synthetic",
            "task_version": "full_sequence_har.v2",
            "split_hash": "split_hash_x", "split_file": "synthetic.json",
            "task_card_sha256": "task_card_x",
            "cache_manifest_sha256": "cache_manifest_x",
            "split_spec": {"folds": [{"fold": 0, "fold_hash": "fh0"}]},
        }
        tmp = tempfile.mkdtemp(prefix="tacl_formal_layout_test_")
        try:
            evaluator = F.SharedBranchEvaluator(
                device="cpu", seed=0,
                encoder_config={"latent_dim": 4, "max_epochs": 1,
                                "max_steps_per_epoch": 1, "batch_size": 4},
                readout_config={"steps": 3, "mlp_steps": 3,
                                "eval_every": 3, "nonlinear_readout": True,
                                "mlp_hidden": 4, "seed": 0},
                item_loader=cache.get_items)
            tsum = F._protocol_summary(
                task, "task_loso", None, "TactileUnderPressureAction",
                binding, 0, ["walk", "run"])
            tsum["protocol_key"] = "task_loso"
            prec = {"protocol_key": "task_loso",
                    "protocol_type": "task_loso", "action": None,
                    "protocol": task, "summary": tsum,
                    "aux_features_by_id": None, "aux_tag": None,
                    "target_kind": "classification"}
            res = F.run_stage1_protocol(
                prec, cache, evaluator,
                stage1_out_dir=os.path.join(tmp, "s1"),
                dataset="TactileUnderPressureAction", fold=0,
                binding=binding, fingerprint="fp_test",
                object_ids=[layout_key],
                result_path=os.path.join(tmp, "s1_protocol.json"))
            self.assertTrue(res["completed"])
            obj = res["objects"][layout_key]
            self.assertFalse(obj["evaluated"])
            self.assertEqual(obj["status"], "layout_not_applicable")
            self.assertIn("layout_not_applicable", obj["reason"])
            self.assertFalse(obj["checkpoint"]["checkpoint_saved"])
            self.assertEqual(res["coverage_summary"]["evaluated_count"], 0)
            self.assertEqual(
                res["coverage_summary"]["checkpoint_saved_count"], 0)
            self.assertEqual(
                res["coverage_summary"]["status_counts"],
                {"layout_not_applicable": 1})
            self.assertEqual(evaluator.n_fits, 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

class TestMinimalArtifactStorage(unittest.TestCase):
    def test_queue_low_disk_keeps_pending_without_launching(self):
        from domainbed.scripts import run_tactile_stage1_stage2_formal as runner
        with tempfile.TemporaryDirectory() as tmp:
            args = SimpleNamespace(
                split_dir=None, gpus="4", datasets=["TactileSelfAction"],
                folds=None, skip_completed=True, min_free_gb=50.)
            with mock.patch.object(runner, "_project_root", return_value=tmp), \
                    mock.patch.object(runner, "_stage_roots", return_value=(tmp, tmp)), \
                    mock.patch.object(runner, "_cache_root", return_value=tmp), \
                    mock.patch.object(F, "_split_binding_info", return_value={"n_folds": 2}), \
                    mock.patch.object(runner, "_task_completed", return_value=False), \
                    mock.patch.object(runner.shutil, "disk_usage", return_value=SimpleNamespace(free=0)), \
                    mock.patch.object(runner.subprocess, "Popen") as launch, \
                    mock.patch("builtins.print"):
                with self.assertRaises(SystemExit) as raised:
                    runner.cmd_run_sweep(args)
                self.assertEqual(raised.exception.code, 2)
                launch.assert_not_called()
            final = F._read_json(os.path.join(tmp, "logs", "queue", "queue_final.json"))
            self.assertEqual(final["status"], "paused_low_disk")
            self.assertEqual(len(final["pending"]), 2)
            self.assertEqual(final["n_failed_final"], 0)

    def test_new_version_checkpoint_can_load_without_probe_weights(self):
        records = _records()
        protocol = EV.build_task_loso_protocol(
            records, held_out_subject="S3", val_fraction=0.25, seed=0)
        items = {r["instance_id"]: {"array": np.array([r["label"], 1.], dtype=np.float32)}
                 for r in records}
        result = EV.evaluate_branch_on_protocol(
            protocol, items, class_names=["walk", "run"],
            branch_spec={"structure": "lowdim", "template": "LowDimEncoder",
                         "shape": [2], "time_axis": False, "binary": False},
            encoder_config=F.encoder_config_for_version("per_timestep_128_v1"),
            readout_config={"steps": 1, "mlp_steps": 1, "eval_every": 1,
                            "nonlinear_readout": True, "seed": 0},
            return_objects=True)
        self.assertTrue(result["evaluated"])
        with tempfile.TemporaryDirectory() as tmp:
            idx = F.save_branch_checkpoint(result, tmp, {
                "split_hash": "test", "task_card_sha256": "card",
                "train_indices_hash": "train", "val_indices_hash": "val",
                "test_indices_hash": "test", "seed": 0})
            self.assertFalse(idx["probe_checkpoints_retained"])
            self.assertTrue(os.path.exists(os.path.join(tmp, "encoder.pt")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "readout_linear.pt")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "readout_mlp.pt")))
            check = F.validate_checkpoint_dir(tmp)
            self.assertTrue(check["valid"], check["errors"])

    def test_result_json_keeps_metrics_without_feature_vectors(self):
        obj = {"loss": 0.123, "completed": True, "summary": {
            "embedding_standardization": {
                "mean": [2.0] * 131072, "std": [3.0] * 131072,
                "source": "train"}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "result.json")
            F._write_json(path, obj)
            saved = F._read_json(path)
            self.assertEqual(saved["loss"], obj["loss"])
            self.assertTrue(saved["completed"])
            self.assertLess(os.path.getsize(path), 2048)
            meta = saved["summary"]["embedding_standardization"]
            self.assertEqual(meta["embedding_dim"], 131072)
            self.assertEqual(meta["source"], "train")
            self.assertNotIn("mean", meta)
            self.assertEqual(len(obj["summary"]["embedding_standardization"]["mean"]), 131072)
            with mock.patch.object(F.os, "replace", side_effect=OSError(28, "full")):
                with self.assertRaises(OSError):
                    F._write_json(path, {"loss": 999})
            self.assertEqual(F._read_json(path), saved)
            self.assertFalse(os.path.exists(path + ".tmp"))


if __name__ == "__main__":
    unittest.main()
