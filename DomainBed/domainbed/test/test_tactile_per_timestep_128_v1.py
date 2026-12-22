"""Acceptance tests for representation_version=per_timestep_128_v1.

Covers the implementable cases of the information-space acceptance table:
128-channel temporal interface, structure adaptation, backbone/decoder shape,
no input bypass, training budget, fidelity/degeneracy diagnostics,
train-mean self-recovery baseline, joint concat reference, legacy/new version
isolation, fitting boundary, PCA95 boundary and heterogeneous-dim CKA.
"""
from __future__ import annotations

import copy
import inspect
import json
import math
import unittest
from unittest import mock

import numpy as np
import torch

from domainbed import emg_sequence_info_space as IS
from domainbed import tactile_sequence_component_encoders as ENC
from domainbed import tactile_stage1_stage2_analysis as A
from domainbed import tactile_stage1_stage2_formal as F
from domainbed import tactile_stage2_evaluation as EV
from domainbed import tactile_sequence_component_eval as CEV


def _small_cfg(**over):
    cfg = ENC.per_timestep_128_v1_config({
        "max_epochs": 2,
        "batch_size": 2,
        "early_stop_patience": 20,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "adamw",
    })
    cfg.update(over)
    return cfg


def _template(cid, out_cfg, kind, policy, shape):
    return ENC.infer_component_encoder_template(
        cid, {"output_config": out_cfg, "kind": kind}, policy, shape)


class TestPerTimestep128InterfaceAndBackbone(unittest.TestCase):
    def test_config_defaults(self):
        cfg = ENC.per_timestep_128_v1_config()
        self.assertEqual(cfg["representation_version"],
                         "per_timestep_128_v1")
        self.assertEqual(cfg["analysis_view"], "ordered_flatten")
        self.assertEqual(cfg["optimizer"], "adamw")
        self.assertEqual(float(cfg["lr"]), 1e-3)
        self.assertEqual(float(cfg["weight_decay"]), 1e-4)
        self.assertEqual(int(cfg["batch_size"]), 16)
        self.assertEqual(int(cfg["max_epochs"]), 200)
        self.assertEqual(int(cfg["early_stop_patience"]), 20)
        self.assertEqual(int(cfg["seed"]), 0)
        self.assertEqual(float(cfg["grad_clip"]), 5.0)
        self.assertEqual(cfg["feature_channels"], 128)
        self.assertEqual(cfg["spatial_channels_1"], 32)
        self.assertEqual(cfg["spatial_channels_2"], 64)
        self.assertEqual(cfg["temporal_num_blocks"], 6)
        self.assertEqual(cfg["temporal_kernel"], 5)
        self.assertEqual(cfg["temporal_dilations"],
                         [1, 2, 4, 8, 16, 32])
        self.assertEqual(cfg["temporal_convs_per_block"], 2)
        self.assertEqual(cfg["temporal_stride"], 1)
        self.assertEqual(cfg["decoder_hidden"], 64)
        self.assertNotIn("decoder_init_len", cfg)
        self.assertNotIn("latent_dim", cfg)
        self.assertEqual(cfg["normalize_per_instance_or_time"], False)

    def test_internal_normalization_registration(self):
        cfg = ENC.per_timestep_128_v1_config()
        self.assertEqual(cfg["internal_normalization"], "GroupNorm")
        self.assertEqual(cfg["internal_normalization_scope"],
                         "encoder_decoder_internal_layer_only")
        self.assertFalse(
            cfg["internal_normalization_is_stage2_explicit_scale_removal"])
        reg = ENC.INTERNAL_NORMALIZATION_REGISTRATION
        self.assertEqual(reg["module_type"], "torch.nn.GroupNorm")
        self.assertFalse(reg["is_stage2_explicit_scale_removal"])
        self.assertFalse(reg["is_input_preprocessing"])
        enc = ENC.build_encoder_model(
            "SpatioTemporalEncoder", (16, 2, 4, 12), cfg)
        gn = [m for m in enc.modules()
              if isinstance(m, torch.nn.GroupNorm)]
        self.assertGreater(len(gn), 0)
        rng = np.random.RandomState(0)
        T = 6
        Xtr = [rng.randn(T, 2).astype(np.float32) for _ in range(6)]
        Xva = [rng.randn(T, 2).astype(np.float32) for _ in range(3)]
        ti = _template("spatial.load_total", "time_curve", "continuous",
                       "continuous_fft_resample", (T, 2))
        f = ENC.fit_component_encoder(
            Xtr, [None] * 6, Xva, [None] * 3, ti,
            _small_cfg(max_epochs=2, batch_size=3), seed=0, device="cpu")
        summ = f.summary()
        self.assertIn("internal_normalization", summ)
        self.assertEqual(summ["internal_normalization"]["module_type"],
                         "torch.nn.GroupNorm")
        self.assertFalse(
            summ["internal_normalization"][
                "is_stage2_explicit_scale_removal"])

    def test_spatiotemporal_interface_backbone_decoder(self):
        T = 7  # odd length check
        shape = (T, 2, 4, 6)
        cfg = _small_cfg()
        model = ENC.SpatioTemporalEncoder128(shape, **cfg)
        self.assertEqual(model.spatial_layout, "spatial_cnn")
        self.assertEqual(model.spatial_channels_1, 32)
        self.assertEqual(model.spatial_channels_2, 64)
        convs = [m for m in model.spatial if isinstance(m, torch.nn.Conv2d)]
        self.assertEqual([c.out_channels for c in convs], [32, 64])
        self.assertFalse(any(isinstance(m, torch.nn.AdaptiveAvgPool2d)
                             for m in model.modules()))
        self.assertEqual(len(model.tcn.blocks), 6)
        self.assertEqual(model.tcn.dilations, [1, 2, 4, 8, 16, 32])
        for blk, dil in zip(model.tcn.blocks, [1, 2, 4, 8, 16, 32]):
            self.assertEqual(blk.conv1.kernel_size, (5,))
            self.assertEqual(blk.conv1.dilation, (dil,))
            self.assertEqual(blk.conv1.stride, (1,))
            self.assertEqual(blk.conv1.padding, (2 * dil,))
            self.assertEqual(blk.conv2.kernel_size, (5,))
            self.assertEqual(blk.conv2.dilation, (dil,))
            self.assertEqual(blk.conv2.stride, (1,))
        self.assertEqual(model.dec_temporal[0].stride, (1,))
        self.assertEqual(model.dec_temporal[0].out_channels, 64)
        self.assertIsInstance(model.dec_head, torch.nn.Linear)
        self.assertFalse(hasattr(model, "decoder_init_len"))
        self.assertFalse(any(isinstance(m, torch.nn.AdaptiveAvgPool2d)
                             for m in model.modules()))
        x = torch.randn(2, T, 2, 4, 6)
        with torch.no_grad():
            z = model.encode(x)
            out = model.decode(z)
        self.assertEqual(tuple(z.shape), (2, T, 128))
        self.assertEqual(tuple(out.shape), (2, T, 2, 4, 6))
        # no interpolation-based decoder path
        with mock.patch("torch.nn.functional.interpolate",
                        side_effect=AssertionError("interpolate used")):
            with torch.no_grad():
                out2 = model.decode(z)
        self.assertEqual(tuple(out2.shape), (2, T, 2, 4, 6))
        sig = inspect.signature(model.decode)
        self.assertEqual(list(sig.parameters.keys()), ["z"])

    def test_time_curve_interface_backbone_decoder(self):
        T = 7
        shape = (T, 3)
        cfg = _small_cfg()
        model = ENC.TimeCurveEncoder128(shape, **cfg)
        self.assertEqual(model.channel_proj.in_features, 3)
        self.assertEqual(model.channel_proj.out_features, 128)
        self.assertEqual(len(model.tcn.blocks), 6)
        self.assertEqual(model.tcn.dilations, [1, 2, 4, 8, 16, 32])
        self.assertEqual(model.temporal_stride, 1)
        self.assertFalse(hasattr(model, "decoder_init_len"))
        x = torch.randn(2, T, 3)
        with torch.no_grad():
            z = model.encode(x)
            out = model.decode(z)
        self.assertEqual(tuple(z.shape), (2, T, 128))
        self.assertEqual(tuple(out.shape), (2, T, 3))
        with mock.patch("torch.nn.functional.interpolate",
                        side_effect=AssertionError("interpolate used")):
            with torch.no_grad():
                self.assertEqual(tuple(model.decode(z).shape), (2, T, 3))

    def test_structure_adaptation_per_layout_and_lowdim_identity(self):
        # SelfAction/MovePort regular spatial layouts
        ti_sa = _template("field.load", "spatiotemporal_field", "continuous",
                          "continuous_fft_resample", (1024, 2, 4, 12))
        ti_mp = _template("field.load", "spatiotemporal_field", "continuous",
                          "continuous_fft_resample", (1024, 2, 11, 31))
        ti_up = _template("field.load", "spatiotemporal_field", "continuous",
                          "continuous_fft_resample", (1024, 2, 1, 16))
        self.assertEqual(ti_sa["spatial_layout"], "spatial_cnn")
        self.assertEqual(ti_mp["spatial_layout"], "spatial_cnn")
        # UnderPressure sparse 16-cell layout uses vector adaptation, no 2D
        # interpolation.
        self.assertEqual(ti_up["spatial_layout"], "sensor_vector")
        m_up = ENC.SpatioTemporalEncoder128(
            (8, 2, 1, 16), **_small_cfg())
        self.assertIsNone(m_up.spatial)
        x_up = torch.randn(2, 8, 2, 1, 16)
        with torch.no_grad():
            z_up = m_up.encode(x_up)
            r_up = m_up.decode(z_up)
        self.assertEqual(tuple(z_up.shape), (2, 8, 128))
        self.assertEqual(tuple(r_up.shape), (2, 8, 2, 1, 16))
        # static field -> [B,128]
        ti_st = _template("time.field_mean", "static_field", "continuous",
                          "static_or_lowdim_no_temporal_expansion",
                          (2, 4, 12))
        m_st = ENC.StaticFieldEncoder128(ti_st["input_shape"], **_small_cfg())
        with torch.no_grad():
            z_st = m_st.encode(torch.randn(3, 2, 4, 12))
            r_st = m_st.decode(z_st)
        self.assertEqual(tuple(z_st.shape), (3, 128))
        self.assertEqual(tuple(r_st.shape), (3, 2, 4, 12))
        self.assertFalse(any(isinstance(m, torch.nn.AdaptiveAvgPool2d)
                             for m in m_st.modules()))
        # UnderPressure static uses sensor_vector
        ti_st_up = _template("time.field_mean", "static_field", "continuous",
                             "static_or_lowdim_no_temporal_expansion",
                             (2, 1, 16))
        self.assertEqual(ti_st_up["spatial_layout"], "sensor_vector")
        # lowdim identity retention, no parameters, no time expansion
        ti_ld = _template("time.contact_duration_foot", "low_dim",
                          "continuous",
                          "static_or_lowdim_no_temporal_expansion", (3,))
        tr = [np.asarray([1.0, 2.0, 3.0], np.float32),
              np.asarray([4.0, 5.0, 6.0], np.float32)]
        va = [np.asarray([7.0, 8.0, 9.0], np.float32)]
        f = ENC.fit_component_encoder(
            tr, [None, None], va, [None], ti_ld, _small_cfg(),
            seed=0, device="cpu")
        self.assertTrue(f.identity_retain)
        self.assertEqual(f.n_parameters, 0)
        z = f.encode_batch(tr)
        np.testing.assert_array_equal(z, np.asarray(tr))
        self.assertEqual(f.summary()["latent_shape"], [3])
        self.assertEqual(f.summary()["feature_width"], 3)
        self.assertEqual(f.encode_latent_batch(tr).shape, (2, 3))
        # time series analysis view is ordered flatten [B, T*128]
        ti_tc = _template("spatial.load_total", "time_curve", "continuous",
                          "continuous_fft_resample", (8, 2))
        m_tc = ENC.TimeCurveEncoder128(ti_tc["input_shape"], **_small_cfg())
        with torch.no_grad():
            z_tc = m_tc.encode(torch.randn(2, 8, 2))
        self.assertEqual(tuple(z_tc.shape), (2, 8, 128))
        flat = ENC.ordered_flatten_latent(z_tc, "TimeCurveEncoder")
        self.assertEqual(tuple(flat.shape), (2, 8 * 128))

    def test_no_input_bypass_and_signed_output(self):
        T, shape = 6, (6, 2, 3, 4)
        model = ENC.SpatioTemporalEncoder128(shape, **_small_cfg())
        x1 = torch.randn(2, T, 2, 3, 4)
        with torch.no_grad():
            z = model.encode(x1)
            r_from_z = model.decode(z)
            _, r_forward = model(x1)
        self.assertTrue(torch.allclose(r_from_z, r_forward))
        # changing the original input with fixed Z cannot change decode output
        x2 = x1 + 3.0
        with torch.no_grad():
            z2 = model.encode(x2)
            r_fixed_z = model.decode(z)
        self.assertTrue(torch.allclose(r_from_z, r_fixed_z))
        self.assertFalse(torch.allclose(z, z2))
        # decoder has no reference to input x; final head is a linear layer
        self.assertIsInstance(model.dec_head, torch.nn.Linear)
        with torch.no_grad():
            # signed output is allowed (no forced non-negativity)
            out = model.decode(torch.randn(4, T, 128) * 5.0)
        self.assertLess(float(out.min()), 0.0)
        # decoder has no input bypass attributes / only takes z
        self.assertFalse(any(k in ("input", "x", "skip_input")
                             for k in model._parameters.keys()))

    def test_binary_output_logits_bce(self):
        shape = (4, 2)
        ti = ENC.infer_component_encoder_template(
            "event.foot_contact_state",
            {"output_config": "time_curve", "kind": "binary"},
            "binary_nearest_native", shape)
        self.assertTrue(ti["is_binary"])
        x = [np.zeros(shape, np.float32),
             np.ones(shape, np.float32)]
        x[0][:, 0] = 1.0
        cfg = _small_cfg(max_epochs=1, batch_size=2)
        f = ENC.fit_component_encoder(x, [None, None], x, [None, None], ti,
                                      cfg, seed=0, device="cpu")
        pred, logits = f.reconstruct_batch(x)
        self.assertIsNotNone(logits)
        self.assertTrue(np.all(pred >= 0.0) and np.all(pred <= 1.0))
        self.assertFalse(np.allclose(pred, logits))
        m = f.reconstruction_metrics(x)
        self.assertEqual(m["loss_type"], "bce_with_logits")
        self.assertIsNotNone(m["bce_with_logits"])


class TestPerTimestep128TrainingAndFidelity(unittest.TestCase):
    def test_training_budget_full_pass_and_actual_steps(self):
        rng = np.random.RandomState(0)
        T, C = 4, 2
        n_tr, n_va = 10, 3
        Xtr = [rng.randn(T, C).astype(np.float32) for _ in range(n_tr)]
        Xva = [rng.randn(T, C).astype(np.float32) for _ in range(n_va)]
        ti = _template("spatial.load_total", "time_curve", "continuous",
                       "continuous_fft_resample", (T, C))
        cfg = _small_cfg(max_epochs=5, batch_size=4,
                         early_stop_patience=20, max_steps_per_epoch=0)
        f = ENC.fit_component_encoder(
            Xtr, [None] * n_tr, Xva, [None] * n_va, ti, cfg,
            seed=0, device="cpu")
        s = f.summary()
        self.assertEqual(s["max_epochs"], 5)
        self.assertEqual(s["actual_epochs"], 5)
        # full pass: ceil(10/4) == 3 updates per epoch, no 12-step cap
        self.assertEqual(s["actual_updates"], 15)
        self.assertEqual([h["steps"] for h in f.history], [3] * 5)
        self.assertEqual(s["optimizer"], "adamw")
        self.assertEqual(float(s["learning_rate"]), 1e-3)
        self.assertEqual(float(s["weight_decay"]), 1e-4)
        self.assertEqual(s["batch_size"], 4)
        self.assertEqual(s["selection_metric"],
                         "source_val_reconstruction_loss")
        self.assertGreaterEqual(f.best_epoch, 1)
        self.assertLessEqual(f.best_epoch, 5)
        # early stopping with patience
        cfg2 = _small_cfg(max_epochs=50, batch_size=4, lr=1e-12,
                          early_stop_patience=1)
        f2 = ENC.fit_component_encoder(
            Xtr, [None] * n_tr, Xva, [None] * n_va, ti, cfg2,
            seed=0, device="cpu")
        self.assertLess(f2.actual_epochs, 50)
        self.assertGreaterEqual(f2.actual_epochs, 2)
        self.assertLessEqual(f2.best_epoch, f2.actual_epochs)

    def test_self_recovery_baseline_negative_zero_and_train_only(self):
        # train targets with missing element in some rows
        train_x = np.asarray([[1.0, 2.0], [3.0, 2.0], [5.0, 2.0]],
                             dtype=np.float32)
        train_mask = np.asarray([[True, True], [True, False], [True, True],
                                 ], dtype=bool)
        # train mean for col0=3, col1=2; use direct function
        base = ENC.fit_train_mean_baseline(train_x, train_mask, (2,))
        np.testing.assert_allclose(base["mean"], [3.0, 2.0])
        self.assertEqual(base["fitted_on"], "source_train_only")
        # validation target: train-mean prediction gives S == 0
        val_x = np.asarray([[4.0, 5.0], [2.0, 1.0]], dtype=np.float32)
        pred_mean = np.broadcast_to(base["mean"][None, :], val_x.shape)
        st0 = ENC._self_recovery_stats(
            pred_mean, val_x, None, base)
        self.assertAlmostEqual(st0["self_recovery_S"], 0.0, places=8)
        self.assertEqual(st0["self_recovery_status"], "ok")
        # perfect prediction S == 1
        st1 = ENC._self_recovery_stats(val_x, val_x, None, base)
        self.assertAlmostEqual(st1["self_recovery_S"], 1.0, places=8)
        # worse-than-baseline prediction keeps negative S
        pred_bad = pred_mean + 10.0
        stbad = ENC._self_recovery_stats(pred_bad, val_x, None, base)
        self.assertLess(stbad["self_recovery_S"], 0.0)
        self.assertTrue(np.isfinite(stbad["self_recovery_S"]))
        # baseline depends on train only: changing val/test cannot alter it
        base_after = ENC.fit_train_mean_baseline(train_x, train_mask, (2,))
        np.testing.assert_allclose(base_after["mean"], base["mean"])
        # zero baseline is not estimable, not silently 0
        ztrain = np.zeros_like(train_x)
        zbase = ENC.fit_train_mean_baseline(ztrain, None, (2,))
        zval = np.zeros_like(val_x)
        stz = ENC._self_recovery_stats(
            np.zeros_like(zval), zval, None, zbase)
        self.assertIsNone(stz["self_recovery_S"])
        self.assertEqual(stz["self_recovery_status"], "not_estimable")
        self.assertIn("zero_train_mean_baseline_mse",
                      stz["self_recovery_reason"])
        # empty valid support -> not estimable
        empty_mask = np.zeros_like(train_mask)
        ebase = ENC.fit_train_mean_baseline(train_x, empty_mask, (2,))
        ste = ENC._self_recovery_stats(val_x, val_x, None, ebase)
        self.assertIsNone(ste["self_recovery_S"])
        self.assertEqual(ste["self_recovery_status"], "not_estimable")

    def test_fidelity_diagnostics_variance_rank_and_records(self):
        # constant latent stays constant, no forced variance
        Zconst = np.ones((8, 4, 128), dtype=np.float32)
        d0 = ENC.representation_diagnostics(Zconst, "TimeCurveEncoder")
        self.assertEqual(d0["sample_variance_mean"], 0.0)
        self.assertEqual(d0["temporal_variance_mean"], 0.0)
        self.assertEqual(d0["effective_rank"], 0.0)
        self.assertEqual(d0["effective_rank_status"], "constant")
        # varying instances with shared temporal pattern: sample variance and
        # temporal variance both reported separately
        rng = np.random.RandomState(0)
        T = 6
        pattern = np.sin(np.linspace(0, 2 * np.pi, T))[None, :, None]
        Zvar = (pattern + rng.randn(8, T, 128) * 0.1).astype(np.float32)
        d1 = ENC.representation_diagnostics(Zvar, "TimeCurveEncoder")
        self.assertGreater(d1["sample_variance_mean"], 0.0)
        self.assertGreater(d1["temporal_variance_mean"], 0.0)
        self.assertGreater(d1["sample_distance_mean"], 0.0)
        self.assertGreater(d1["effective_rank"], 1.0)
        self.assertLessEqual(d1["effective_rank"], 8.0)
        self.assertNotEqual(d1["sample_distance_space"], None)
        # fit a tiny model and verify required summary fields exist
        Xtr = [rng.randn(T, 2).astype(np.float32) for _ in range(6)]
        Xva = [rng.randn(T, 2).astype(np.float32) for _ in range(3)]
        ti = _template("spatial.load_total", "time_curve", "continuous",
                       "continuous_fft_resample", (T, 2))
        f = ENC.fit_component_encoder(
            Xtr, [None] * 6, Xva, [None] * 3, ti,
            _small_cfg(max_epochs=3, batch_size=3),
            seed=0, device="cpu")
        s = f.summary()
        for k in ("representation_version", "encoder_template", "input_shape",
                  "latent_shape", "feature_width", "time_axis",
                  "analysis_view", "target_shape", "model_visible_inputs",
                  "numerical_preprocess_reference", "config_hash",
                  "optimizer", "learning_rate", "weight_decay",
                  "batch_size", "max_epochs", "actual_epochs",
                  "actual_updates", "best_epoch", "selection_metric",
                  "self_reconstruction_train", "self_reconstruction_val",
                  "representation_variance", "effective_rank",
                  "fidelity_status", "fidelity_reason"):
            self.assertIn(k, s)
        self.assertEqual(s["latent_shape"], [T, 128])
        self.assertEqual(s["feature_width"], 128)
        self.assertEqual(s["analysis_view"], "ordered_flatten")
        self.assertEqual(s["self_reconstruction_train"]["self_recovery_status"],
                         "ok")
        self.assertIn("self_recovery_S",
                      s["self_reconstruction_train"])
        self.assertIn("fidelity_status", s)
        # encoded analysis view is ordered flatten
        z = f.encode_batch(Xva)
        self.assertEqual(z.shape, (3, T * 128))
        # constant target object: S not estimable, constant not forced
        Xc = [np.ones((T, 2), np.float32) for _ in range(3)]
        fc = ENC.fit_component_encoder(
            Xc, [None] * 3, Xc, [None] * 3, ti,
            _small_cfg(max_epochs=1, batch_size=3), seed=0, device="cpu")
        mc = fc.reconstruction_metrics(Xc)
        self.assertIsNone(mc["self_recovery_S"])
        self.assertEqual(mc["self_recovery_status"], "not_estimable")


class TestJointConcatAndVersionIsolation(unittest.TestCase):
    def _fake_branch_res(self, emb_by_side, feature_width):
        ids = {s: list(emb_by_side[s].keys()) for s in emb_by_side}
        n_train = len(ids["train"])
        return {
            "branch": "theta",
            "status": "evaluated",
            "evaluated": True,
            "representation_version": "per_timestep_128_v1",
            "analysis_view": "ordered_flatten",
            "encoder_template": "LowDimEncoder",
            "input_shape": [feature_width],
            "latent_shape": [feature_width],
            "feature_width": feature_width,
            "target_shape": [feature_width],
            "time_axis": False,
            "model_visible_inputs": {"input_tensor": "adapted"},
            "numerical_preprocess_reference": {"mode": "raw"},
            "config_hash": "cfg",
            "instance_ids": ids,
            "n_train": n_train,
            "n_val": len(ids["val"]),
            "n_test": len(ids["test"]),
            "_artifacts": {
                "embeddings": {
                    s: np.stack([emb_by_side[s][i] for i in ids[s]], axis=0)
                    for s in ids},
                "predictions": {
                    s: {"instance_ids": ids[s]} for s in ids},
            },
        }

    def test_joint_concat_reference_no_joint_encoder(self):
        rng = np.random.RandomState(0)
        n = {"train": 8, "val": 4, "test": 4}
        recs = []
        for side in ("train", "val", "test"):
            for i in range(n[side]):
                recs.append({
                    "instance_id": f"{side}_{i}",
                    "subject": "S1",
                    "class_name": "walk" if i % 2 == 0 else "run",
                    "label": i % 2,
                    "recording_id": f"{side}_r{i}",
                    "split_group": f"{side}_r{i}",
                })
        task = {
            "protocol": "task_loso",
            "target": "Y",
            "status": "sufficient",
            "classes": ["walk", "run"],
            "splits": {
                side: {"instance_ids": [f"{side}_{i}"
                                        for i in range(n[side])]}
                for side in ("train", "val", "test")},
            "label_by_instance_id": {r["instance_id"]: r["label"]
                                     for r in recs},
        }
        theta = {}
        r = {}
        for side in ("train", "val", "test"):
            theta[side] = {f"{side}_{i}": rng.randn(3).astype(np.float32)
                           for i in range(n[side])}
            r[side] = {f"{side}_{i}": rng.randn(5).astype(np.float32)
                       for i in range(n[side])}
        t_res = self._fake_branch_res(theta, 3)
        r_res = self._fake_branch_res(r, 5)
        common = {s: [f"{s}_{i}" for i in range(n[s])]
                  for s in ("train", "val", "test")}
        out = EV.evaluate_joint_concat_branch(
            task, t_res, r_res, common_ids_by_side=common,
            target_kind="classification",
            labels_by_id=task["label_by_instance_id"],
            class_names=task["classes"],
            readout_config={"steps": 3, "mlp_steps": 3, "eval_every": 3,
                            "nonlinear_readout": True, "mlp_hidden": 4,
                            "seed": 0},
            device="cpu", seed=0, return_objects=True)
        self.assertTrue(out["evaluated"])
        self.assertEqual(out["joint_reference"], "concat(Z_theta,Z_R)")
        self.assertFalse(out["joint_encoder_trained"])
        self.assertEqual(out["theta_embedding_dim"], 3)
        self.assertEqual(out["R_embedding_dim"], 5)
        self.assertEqual(out["joint_embedding_dim"], 8)
        expected = np.concatenate([
            np.stack([theta["train"][i] for i in common["train"]], axis=0),
            np.stack([r["train"][i] for i in common["train"]], axis=0),
        ], axis=1)
        np.testing.assert_allclose(
            out["_artifacts"]["embeddings"]["train"], expected)
        # joint readout input dim documented in readout summary
        self.assertEqual(
            out["readout"]["linear"]["summary"]["embedding_dim"], 8)
        self.assertIsNone(out["_artifacts"]["encoder"]["state_dict"])
        self.assertTrue(out["_artifacts"]["encoder"]["identity_retain"])
        # legacy branch cannot be used as concat reference
        old = copy.deepcopy(t_res)
        old["representation_version"] = None
        with self.assertRaises(ValueError):
            EV.evaluate_joint_concat_branch(
                task, old, r_res, common_ids_by_side=common,
                target_kind="classification",
                labels_by_id=task["label_by_instance_id"],
                class_names=task["classes"],
                readout_config={"steps": 1, "nonlinear_readout": False},
                device="cpu", seed=0)

    def test_legacy_new_version_isolation(self):
        new_meta = {
            "representation_version": "per_timestep_128_v1",
            "encoder_template": "TimeCurveEncoder",
            "input_shape": [1024, 2],
            "latent_shape": [1024, 128],
            "feature_width": 128,
            "time_axis": True,
            "analysis_view": "ordered_flatten",
            "target_shape": [1024, 2],
            "model_visible_inputs": {"input_tensor": "adapted"},
            "numerical_preprocess_reference": {"mode": "scalar"},
            "train_indices_hash": "th",
            "config_hash": "ch",
        }
        ok = ENC.validate_representation_record(
            new_meta, expected_version="per_timestep_128_v1",
            expected_latent_shape=[1024, 128],
            expected_analysis_view="ordered_flatten",
            expected_feature_width=128)
        self.assertTrue(ok["valid"], ok["errors"])
        # old global 8-dim record rejected for new version
        old = {"latent_dim": 8, "analysis_view": "legacy_global_latent_vector"}
        bad = ENC.validate_representation_record(
            old, expected_version="per_timestep_128_v1")
        self.assertFalse(bad["valid"])
        # latent_shape / analysis_view mismatch rejected even if dim same
        wrong_shape = dict(new_meta, latent_shape=[128])
        self.assertFalse(ENC.validate_representation_record(
            wrong_shape, expected_version="per_timestep_128_v1",
            expected_latent_shape=[1024, 128])["valid"])
        wrong_view = dict(new_meta, analysis_view="global_mean")
        self.assertFalse(ENC.validate_representation_record(
            wrong_view, expected_version="per_timestep_128_v1",
            expected_analysis_view="ordered_flatten")["valid"])
        # bundle check rejects mixing new features with legacy PCA/quantizer
        legacy_pca = {"representation_version": None,
                      "analysis_view": "legacy_global_latent_vector"}
        mix = F.validate_feature_version_bundle(
            new_meta, analysis_meta=legacy_pca,
            expected_version="per_timestep_128_v1")
        self.assertFalse(mix["valid"])
        # analysis helper rejects train indices hash mismatch and mixing
        pca_meta = dict(new_meta, artifact_type="pca",
                        train_indices_hash="different")
        bundle = A.validate_analysis_bundle(
            new_meta, pca_meta=pca_meta,
            expected_version="per_timestep_128_v1",
            expected_latent_shape=[1024, 128],
            expected_instance_ids_hash="th")
        self.assertFalse(bundle["valid"])
        self.assertTrue(any("train_indices_hash" in e
                            for e in bundle["errors"]))
        pca_ok = dict(new_meta, artifact_type="pca")
        bundle_ok = A.validate_analysis_bundle(
            new_meta, pca_meta=pca_ok,
            expected_version="per_timestep_128_v1",
            expected_latent_shape=[1024, 128],
            expected_instance_ids_hash="th")
        self.assertTrue(bundle_ok["valid"], bundle_ok["errors"])


class TestAnalysisBoundaries(unittest.TestCase):
    def test_fitting_boundary_test_data_cannot_change_pca_or_quantizer(self):
        rng = np.random.RandomState(0)
        train = rng.randn(20, 5).astype(np.float64)
        test_a = rng.randn(5, 5).astype(np.float64)
        test_b = test_a + 100.0
        pca = IS.fit_pca_full_svd(train)
        km_a = IS.fit_kmeans_pca95(pca, train, k=3, seed=0)
        before_mean = pca["mean"].copy()
        before_comp = pca["components"].copy()
        before_d95 = pca["d95"]
        centers = np.asarray(km_a["cluster_centers_pca95"]).copy()
        # transform test data (different test values never refit PCA/kmeans)
        _ = IS.predict_kmeans(km_a, pca, test_a)
        _ = IS.predict_kmeans(km_a, pca, test_b)
        np.testing.assert_array_equal(pca["mean"], before_mean)
        np.testing.assert_array_equal(pca["components"], before_comp)
        self.assertEqual(pca["d95"], before_d95)
        np.testing.assert_array_equal(
            np.asarray(km_a["cluster_centers_pca95"]), centers)
        # refitting on the same train gives identical boundaries
        km_b = IS.fit_kmeans_pca95(IS.fit_pca_full_svd(train), train, k=3,
                                   seed=0)
        np.testing.assert_allclose(
            np.asarray(km_b["cluster_centers_pca95"]), centers)

    def test_pca95_boundary_exact_and_high_dim_sample_gram(self):
        # construct orthogonal columns with variance ratios 0.95 / 0.05
        n = 4
        c1 = np.asarray([1.0, -1.0, 1.0, -1.0])
        c2 = np.asarray([1.0, 1.0, -1.0, -1.0])
        c1 = c1 / np.linalg.norm(c1)
        c2 = c2 / np.linalg.norm(c2)
        X = np.stack([c1 * math.sqrt(0.95), c2 * math.sqrt(0.05)], axis=1)
        pca = IS.fit_pca_full_svd(X)
        self.assertEqual(pca["status"], "ok")
        self.assertEqual(pca["d95"], 1)
        # 3-dim exact 0.95 at dimension 2
        c3 = np.asarray([1.0, -1.0, -1.0, 1.0])
        c3 = c3 / np.linalg.norm(c3)
        X2 = np.stack([c1 * math.sqrt(0.6), c2 * math.sqrt(0.35),
                       c3 * math.sqrt(0.05)], axis=1)
        pca2 = IS.fit_pca_full_svd(X2)
        self.assertEqual(pca2["d95"], 2)
        # high-dim path uses sample Gram equivalent to full SVD
        rng = np.random.RandomState(1)
        small_n, p = 4, 5000
        Xh = rng.randn(small_n, p).astype(np.float32)
        pca_h = IS.fit_pca_full_svd(Xh)
        self.assertEqual(pca_h["status"], "ok")
        self.assertEqual(pca_h["pca_mode"], "sample_gram")
        # compare explained variance ratios to direct SVD on centered X
        Xc = Xh.astype(np.float64) - Xh.astype(np.float64).mean(axis=0)
        S = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
        ev = S ** 2 / (small_n - 1)
        ref_ratio = ev / ev.sum()
        np.testing.assert_allclose(pca_h["explained_variance_ratio"],
                                   ref_ratio, rtol=1e-4, atol=1e-6)
        Z = IS.transform_pca(pca_h, Xh)
        self.assertEqual(Z.shape[0], small_n)
        self.assertGreaterEqual(Z.shape[1], pca_h["d95"])
        # kmeans on PCA95 works with high-dim features
        km = IS.fit_kmeans_pca95(pca_h, Xh, k=2, seed=0)
        self.assertEqual(km["status"], "ok")
        self.assertLessEqual(km["pca_dim_used"], Z.shape[1])

    def test_heterogeneous_dim_cka_alignment(self):
        rng = np.random.RandomState(0)
        n = 12
        A_mat = rng.randn(n, 3)
        q, _ = np.linalg.qr(rng.randn(3, 3))
        B_mat = np.concatenate(
            [A_mat @ q, 1e-3 * rng.randn(n, 4)], axis=1)
        c1 = A.linear_cka(A_mat, B_mat)
        c2 = A.linear_cka(B_mat, A_mat)
        self.assertIsNotNone(c1)
        self.assertAlmostEqual(c1, c2, places=8)
        self.assertGreater(c1, 0.95)
        self.assertLessEqual(c1, 1.0 + 1e-8)
        # independent PCA per object with different feature widths
        p1 = IS.fit_pca_full_svd(A_mat)
        p2 = IS.fit_pca_full_svd(B_mat)
        self.assertEqual(p1["status"], "ok")
        self.assertEqual(p2["status"], "ok")
        self.assertEqual(p1["components"].shape[1], 3)
        self.assertEqual(p2["components"].shape[1], 7)
        # CKA on ID-aligned subsets: ordering both by same ids gives same CKA
        ids = [f"id{i}" for i in range(n)]
        order = np.argsort([hash(i) for i in ids])
        c3 = A.linear_cka(A_mat[order], B_mat[order])
        self.assertAlmostEqual(c1, c3, places=8)

    def test_readout_records_parameter_count(self):
        rng = np.random.RandomState(0)
        Ztr = rng.randn(8, 6)
        Zva = rng.randn(4, 6)
        Zte = rng.randn(4, 6)
        ytr = np.asarray([0, 1] * 4)
        yva = np.asarray([0, 1] * 2)
        yte = np.asarray([0, 1] * 2)
        res = CEV.fit_readout(
            Ztr, ytr, Zva, yva, Zte, yte, ["a", "b"],
            config={"steps": 2, "lr": 0.01, "weight_decay": 0.0,
                    "eval_every": 2, "mlp_steps": 2},
            device="cpu", seed=0, arch="linear")
        self.assertEqual(res["summary"]["embedding_dim"], 6)
        self.assertEqual(res["summary"]["n_parameters"], 6 * 2 + 2)
        resm = CEV.fit_readout(
            Ztr, ytr, Zva, yva, Zte, yte, ["a", "b"],
            config={"steps": 2, "mlp_steps": 2, "mlp_hidden": 4,
                    "lr": 0.01, "weight_decay": 0.0, "eval_every": 2},
            device="cpu", seed=0, arch="mlp")
        expected = 6 * 4 + 4 + 4 * 2 + 2
        self.assertEqual(resm["summary"]["n_parameters"], expected)


if __name__ == "__main__":
    unittest.main()
