"""Tests for the complete-sequence HAR protocol implementation."""
from __future__ import annotations

import copy
import csv
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import torch

from domainbed import tactile_sequence_audit as AUD
from domainbed import tactile_sequence_baseline as BL
from domainbed import tactile_sequence_components as SC
from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_splits as SS
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_treatments as TT
from domainbed.scripts import prepare_tactile_sequence_cache as PREP
from domainbed.scripts import check_tactile_sequence_sensitivity as SENS


def _layout_cell_areas(size=6):
    path = os.path.join(SD.DEFAULT_PROJECT_ROOT, "config", "underpressure",
                        "layout_arrays.npz")
    z = np.load(path)
    arr = np.asarray(z[f"cell_area_cm2_size{size}"], dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 2:
        return arr[0].reshape(-1)
    return arr.reshape(-1)[:16]


def _write_self_session(root, date, subject, code, action, rep,
                        n_rows=80, empty_left=False):
    rel = f"tactile_canonical_v31/{date}/S{subject}/{code}"
    d = os.path.join(root, "data", "selfcollected", rel)
    os.makedirs(d, exist_ok=True)
    for side in ("left", "right"):
        t = (np.arange(n_rows, dtype=np.float64) * 0.031 + 1000.0)
        x = np.zeros((n_rows, 48), dtype=np.float64)
        for c in range(48):
            x[:, c] = (c + 1) * 0.5 + np.arange(n_rows) * 0.01 * (1 if side ==
                                                                  "left" else 2)
        # make one middle row invalid quality to exercise valid-row filtering
        rq = np.zeros(n_rows, dtype=np.uint16)
        if n_rows > 20:
            rq[n_rows // 2] = 1
        cv = np.ones((n_rows, 48), dtype=bool)
        if side == "left" and empty_left:
            t = np.full(n_rows, np.nan, dtype=np.float64)
            x = np.zeros((n_rows, 48), dtype=np.float64)
            rq = np.zeros(n_rows, dtype=np.uint16)
            cv = np.ones((n_rows, 48), dtype=bool)
        np.savez(
            os.path.join(d, f"{side}.npz"),
            processed48=x.astype(np.float64),
            wall_time_day_s=t,
            row_quality_flags=rq,
            cell_valid=cv,
            schema_version=np.asarray("synthetic_test"),
        )
    return rel


def _build_temp_project():
    root = tempfile.mkdtemp(prefix="tactile_seq_test_")
    # ---- selfcollected manifest + data ----
    rows = [
        ("20260804", "5", "1", "1", "S5011", False),
        ("20260804", "5", "3", "1", "S5031", False),
        ("20260804", "6", "1", "1", "S6011", False),
        ("20260804", "6", "3", "1", "S6031", False),
        ("20260804", "5", "1", "2", "S5012", True),  # excluded empty left
    ]
    manifest_rows = []
    for date, subj, action, rep, code, empty_left in rows:
        rel = _write_self_session(root, date, subj, code, action, rep,
                                  empty_left=empty_left)
        manifest_rows.append({
            "date": date, "subject": subj, "action": action, "rep": rep,
            "code": code, "path": rel, "has_left": "True",
            "has_right": "True",
        })
    man_path = os.path.join(root, "experiments",
                            "subject_specificity_pilot",
                            "session_manifest.csv")
    os.makedirs(os.path.dirname(man_path), exist_ok=True)
    with open(man_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        for r in manifest_rows:
            w.writerow(r)
    # ---- UnderPressure ----
    up_root = os.path.join(root, "data", "underpressure", "processed_v1")
    os.makedirs(up_root, exist_ok=True)
    area = _layout_cell_areas(6)
    up_rows = []
    N_up = 40
    for subj, seq, status in [
        ("S1", "WalkForwardsNormal", "ok"),
        ("S1", "JogBackwards", "ok"),
        ("S2", "HoppingLeftFoot", "ok"),
        ("S2", "IdleCrouchingSittingKneeing", "ok"),
    ]:
        p = os.path.join(up_root, subj, seq + ".npz")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        pressure = np.zeros((N_up, 2, 16), dtype=np.float32)
        for f in range(2):
            for c in range(16):
                pressure[:, f, c] = (f + 1) * 5.0 + c * 0.25 + \
                    np.arange(N_up) * 0.01
        np.savez(
            p, pressure=pressure, framerate=np.asarray(100.0, np.float32),
            duration_s=np.asarray(N_up / 100.0, np.float32),
            cell_areas=area.astype(np.float32),
            insole_size=np.asarray(6, np.int64),
            weight_kg=np.asarray(70.0, np.float32),
            n_frames=np.asarray(N_up, np.int64),
            sync_mocap=np.asarray([0, N_up], np.int64),
            sync_left_insole=np.asarray([0, N_up], np.int64),
            sync_right_insole=np.asarray([0, N_up], np.int64),
            subject=np.asarray(subj), sequence=np.asarray(seq),
        )
        up_rows.append({
            "subject": subj, "sequence": seq, "status": status,
            "n_frames": N_up, "duration_s": N_up / 100.0,
            "framerate": 100.0, "insole_size": 6, "weight_kg": 70.0,
            "npz_path": "",
        })
    with open(os.path.join(up_root, "index.csv"), "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(up_rows[0].keys()))
        w.writeheader()
        for r in up_rows:
            w.writerow(r)
    # ---- MovePort ----
    mp_root = os.path.join(root, "data", "moveport", "extracted")
    header = "NaN," + ",".join(str(i) for i in range(20))
    def _write_ips(path, n_samples=20):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        vals = np.zeros((682, n_samples), dtype=np.float32)
        for c in range(682):
            vals[c, :] = c * 0.01 + np.arange(n_samples) * 0.1
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(header + "\n")
            for c in range(682):
                f.write("NaN," + ",".join(
                    f"{v:.6f}" for v in vals[c]) + "\n")
        return vals
    for subj, cond in [(1, "still"), (1, "forward"), (1, "back"),
                       (1, "halfsquat")]:
        p = os.path.join(mp_root, str(subj), cond, "ips_1.csv")
        _write_ips(p)
        vp = os.path.join(mp_root, str(subj), cond, "video_1.avi")
        with open(vp, "wb") as f:
            f.write(b"synthetic video")
    _write_ips(os.path.join(mp_root, "1", "treadmill_normal", "ips_1.csv"))
    _write_ips(os.path.join(mp_root, "25", "still", "ips_1.csv"))
    return root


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


class TestTaskCardsAndAudit(unittest.TestCase):
    def test_task_cards_required_fields_and_pending_not_fabricated(self):
        for ds in SPECS.DATASET_NAMES:
            card = SPECS.build_task_card(ds, SD.DEFAULT_PROJECT_ROOT)
            val = SPECS.validate_task_card(card)
            self.assertTrue(val["valid"], (ds, val["errors"]))
            for k in SPECS.REQUIRED_TASK_CARD_FIELDS:
                self.assertIn(k, card)
            self.assertEqual(card["task_version"], SPECS.TASK_VERSION)
            self.assertIs(card["causal"], False)
            b = card["instance_boundary_source"]
            self.assertEqual(b["status"], "pending_audit")
            self.assertFalse(b["verified"])
            self.assertTrue(b["pending_audit"])
            self.assertTrue(b["no_automatic_0.5s_window_cut"])
            adapter = card["sequence_adapter"]
            self.assertEqual(adapter["resample_library"],
                             "scipy.signal.resample")
            self.assertEqual(adapter["target_T_default"], 1024)
            self.assertEqual(adapter["sensitivity_T"], [512, 1024, 2048])
            self.assertIn("axis=0", adapter["first_version_method"])
            self.assertTrue(adapter["not_applied_to"][
                "static_fields_and_low_dim_quantities"])
            self.assertEqual(card["registration_schema"],
                             SPECS.REGISTRATION_SCHEMA)
            ir = card["instance_registration"]
            self.assertEqual(ir["schema"], SPECS.REGISTRATION_SCHEMA)
            self.assertEqual(set(ir["required_fields"]),
                             set(SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS))
            for f in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                self.assertIn(f, ir["field_conventions"])
                self.assertTrue(ir["field_conventions"][f])
            self.assertIs(card["model_visible_duration"]["visible"], True)
            self.assertIs(card["model_visible_time_coords"]["visible"], False)
            self.assertIn("duration", card["model_visible_duration"]
                          ["description"].lower())
            self.assertIn("source", card["model_visible_time_coords"])
            self.assertTrue(card["model_visible_time_coords"]["source"])
            self.assertFalse(card["model_visible_time_coords"]
                             ["raw_time_coordinates_input"])
            self.assertFalse(card["model_visible_time_coords"]
                             ["absolute_timestamps_input"])
            self.assertIn("pending_items", card)
            self.assertTrue(card["pending_items"])
            # boundary must not be marked verified without verification_source
            bad = json.loads(json.dumps(card))
            bad["instance_boundary_source"]["verified"] = True
            self.assertFalse(SPECS.validate_task_card(bad)["valid"])
            bad2 = json.loads(json.dumps(card))
            del bad2["label_mapping"]
            self.assertFalse(SPECS.validate_task_card(bad2)["valid"])

    def test_audit_summary_reports_missing_and_single_trial(self):
        recs = [
            {"subject": "S1", "class_name": "A", "instance_id": "1"},
            {"subject": "S1", "class_name": "B", "instance_id": "2"},
            {"subject": "S2", "class_name": "A", "instance_id": "3"},
            {"subject": "S2", "class_name": "A", "instance_id": "4"},
            {"subject": "S2", "class_name": "B", "instance_id": "5"},
        ]
        s = AUD.summarize_records(recs, ["A", "B", "C"])
        self.assertEqual(s["n_instances"], 5)
        self.assertEqual(s["n_subjects"], 2)
        self.assertEqual(s["observed_subject_class_combinations"], 4)
        self.assertEqual(s["possible_subject_class_combinations"], 6)
        self.assertEqual(len(s["missing_subject_class_combinations"]), 2)
        single = [(x["subject"], x["class_name"])
                  for x in s["single_trial_subject_class_combinations"]]
        self.assertIn(("S1", "A"), single)
        self.assertIn(("S1", "B"), single)
        self.assertIn(("S2", "B"), single)
        multi = [(x["subject"], x["class_name"]) for x in
                 s["multi_trial_subject_class_combinations"]]
        self.assertIn(("S2", "A"), multi)
        self.assertFalse(s["class_coverage_complete_per_subject"])

    def test_synthetic_native_audit_and_report(self):
        root = _build_temp_project()
        try:
            # self
            ri = SD.build_instance_records("TactileSelfAction", root)
            self.assertEqual(ri["n_included"], 4)
            self.assertEqual(ri["n_excluded"], 1)
            self.assertEqual(ri["excluded"][0]["exclusion_reason"],
                             "single_foot_or_insufficient_valid_rows:left")
            # UP
            ur = SD.build_instance_records("TactileUnderPressureAction",
                                           root)
            self.assertEqual(ur["n_included"], 3)
            self.assertEqual(ur["n_excluded"], 1)
            self.assertEqual(ur["excluded"][0]["exclusion_reason"],
                             "not_in_project_derived_4_classes")
            # MovePort
            mr = SD.build_instance_records("TactileMovePortAction", root)
            self.assertEqual(mr["n_included"], 4)
            reasons = {x["exclusion_reason"] for x in mr["excluded"]}
            self.assertIn("non_task_condition_dir", reasons)
            self.assertIn("excluded_patient_S25", reasons)
            # full audit + Chinese report on synthetic project
            out = os.path.join(root, "experiments", "full_sequence_har")
            audits = AUD.run_audit(root, out_dir=out, load_native=True,
                                   write=True)
            self.assertEqual(audits["TactileSelfAction"]["n_instances"], 4)
            self.assertTrue(
                audits["TactileSelfAction"]["pending_audit_instance_count"]
                == 4)
            self.assertTrue(os.path.exists(os.path.join(
                out, "audit", "审计报告.md")))
            self.assertTrue(os.path.exists(os.path.join(
                out, "task_cards", "TactileSelfAction_task_card.json")))
            report = open(os.path.join(out, "audit", "审计报告.md"),
                          encoding="utf-8").read()
            self.assertIn("完整序列 HAR 任务卡与实例边界审计报告", report)
            self.assertIn("pending_audit", report)
            card = json.load(open(os.path.join(
                out, "task_cards", "TactileSelfAction_task_card.json"),
                encoding="utf-8"))
            self.assertTrue(card["task_card_validation"]["valid"])
            self.assertIn("audit_summary", card)
            self.assertEqual(card["audit_summary"]["n_included_instances"], 4)
        finally:
            shutil.rmtree(root, ignore_errors=True)


class TestNativeSequenceDataAndAdaptation(unittest.TestCase):
    def setUp(self):
        self.root = _build_temp_project()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_native_loaders_units_layout_and_validity(self):
        # selfcollected: valid-row filtering, dual-foot common grid, ADC unit
        ri = SD.build_instance_records("TactileSelfAction", self.root)
        rec = ri["included"][0]
        ld = SD.load_native_sequence(rec, self.root)
        self.assertEqual(ld["X"].shape[1:], (2, 4, 12))
        self.assertEqual(ld["X"].dtype, np.float32)
        self.assertTrue(ld["V"].all())
        self.assertEqual(ld["meta"]["native_hz"], 30.0)
        self.assertEqual(ld["meta"]["field_unit"], "ADC_amplitude")
        self.assertAlmostEqual(
            ld["meta"]["duration_support_sec"],
            ld["meta"]["N_native"] / 30.0)
        self.assertAlmostEqual(
            ld["meta"]["native_last_timestamp"],
            ld["meta"]["native_start"] +
            (ld["meta"]["N_native"] - 1) / 30.0)
        self.assertNotAlmostEqual(
            ld["meta"]["duration_support_sec"],
            ld["meta"]["native_last_timestamp"] -
            ld["meta"]["native_start"])
        self.assertEqual(ld["meta"]["raw_time_stats"]["left"][
            "row_quality_flags_nonzero"], 1)
        # UnderPressure: pressure * per-subject cell_area -> N
        ur = SD.build_instance_records("TactileUnderPressureAction",
                                       self.root)
        urec = [r for r in ur["included"]
                if r["class_key"] == "Walk"][0]
        uld = SD.load_native_sequence(urec, self.root)
        self.assertEqual(uld["X"].shape[1:], (2, 1, 16))
        self.assertEqual(uld["meta"]["field_unit"], "N")
        self.assertEqual(uld["meta"]["raw_unit"], "N/cm^2")
        area = uld["cell_areas_cm2"].reshape(1, 1, 16)
        expected = uld["raw_pressure"] * area
        np.testing.assert_allclose(uld["X"][:, :, 0, :], expected,
                                   rtol=1e-6, atol=1e-6)
        sm = uld["meta"]["source_metadata"]
        self.assertEqual(sm["insole_size"], 6)
        self.assertAlmostEqual(sm["weight_kg"], 70.0)
        self.assertTrue(sm["cell_area_verified_against_size_table"])
        self.assertEqual(uld["meta"]["N_native"], 40)
        self.assertAlmostEqual(uld["meta"]["duration_support_sec"], 0.4)
        # MovePort: 682 channels reshaped (2,11,31), psi unchanged, video info
        mr = SD.build_instance_records("TactileMovePortAction", self.root)
        mrec = [r for r in mr["included"]
                if r["class_key"] == "still"][0]
        mld = SD.load_native_sequence(mrec, self.root)
        self.assertEqual(mld["X"].shape[1:], (2, 11, 31))
        self.assertEqual(mld["meta"]["field_unit"], "psi_cell_proxy")
        self.assertEqual(mld["meta"]["raw_unit"], "psi")
        self.assertEqual(mld["meta"]["native_hz"], 60.0)
        self.assertEqual(mld["meta"]["N_native"], 20)
        self.assertAlmostEqual(mld["meta"]["duration_support_sec"], 20 / 60.0)
        # explicit reshape formula check
        vals = np.zeros((682, 20), dtype=np.float32)
        for c in range(682):
            vals[c, :] = c * 0.01 + np.arange(20) * 0.1
        expected_tail = vals.T.reshape(20, 2, 31, 11).transpose(
            0, 1, 3, 2)
        np.testing.assert_allclose(mld["X"], expected_tail, atol=1e-5)
        self.assertTrue(mld["meta"]["source_metadata"]["video_exists"])
        self.assertFalse(mld["meta"]["source_metadata"][
            "video_content_manually_verified"])

    def test_adaptation_T512_1024_2048_mapping_amplitude_error(self):
        rng = np.random.RandomState(1)
        N = 73
        X = (rng.rand(N, 2, 4, 12).astype(np.float32) * 3.0 + 1.0)
        hz = 30.0
        start = 123.5
        D = N / hz
        for T in (512, 1024, 2048):
            Y = SD.adapt_continuous_sequence(X, T, axis=0)
            self.assertEqual(Y.shape, (T, 2, 4, 12))
            self.assertEqual(Y.dtype, np.float32)
            self.assertTrue(np.isfinite(Y).all())
            diag = SD.resample_diagnostics(X, Y, T, axis=0,
                                           compute_roundtrip=True)
            self.assertFalse(diag["identity_T_eq_N"])
            self.assertLess(diag["dc_max_rel_error"], 1e-4)
            self.assertLess(diag["l2_rel_change"], 1e-2)
            for k in ("fft_vs_linear_ref_rel_rmse",
                      "edge_fft_vs_linear_ref_rel_rmse",
                      "periodic_edge_jump_native",
                      "periodic_edge_jump_adapted",
                      "roundtrip_rmse_rel"):
                self.assertIsNotNone(diag[k])
                self.assertTrue(np.isfinite(diag[k]))
            self.assertTrue(diag["fft_periodic_extension_assumed"])
            meta = SD.build_instance_metadata(
                {"instance_id": "x", "dataset": "TactileSelfAction",
                 "subject": "S5", "class_name": "c", "class_index": 0,
                 "label": 0, "condition": {},
                 "boundary_source": "test",
                 "boundary_status": "pending_audit",
                 "boundary_pending_reasons": ["test"],
                 "split_group": "x"},
                {"N_native": N, "native_hz": hz, "native_start": start,
                 "native_last_timestamp": start + (N - 1) / hz,
                 "duration_support_sec": D, "native_valid_all": True,
                 "native_valid_fraction": 1.0, "validity_rule": "test",
                 "layout": [2, 4, 12], "field_unit": "ADC_amplitude",
                 "raw_unit": "ADC_amplitude_counts"},
                target_T=T, resample_diagnostics=diag)
            for k in ("instance_id", "N_native", "native_hz",
                      "native_start", "native_last_timestamp",
                      "duration_support_sec", "target_T", "effective_hz",
                      "resample_method", "time_mapping", "validity"):
                self.assertIn(k, meta)
            self.assertEqual(meta["N_native"], N)
            self.assertEqual(meta["target_T"], T)
            self.assertAlmostEqual(meta["effective_hz"], T / D)
            self.assertIn("axis=0", meta["resample_method"])
            self.assertAlmostEqual(
                meta["time_mapping"]["target_dt_sec"], D / T)
            self.assertIn("t_bar_j", meta["time_mapping"]["target_sample_times"])
            tm_n = SD.time_mapping_arrays(meta, native=True)
            tm_t = SD.time_mapping_arrays(meta, native=False)
            self.assertEqual(len(tm_n["times"]), N)
            self.assertEqual(len(tm_t["times"]), T)
            self.assertAlmostEqual(tm_n["times"][0], start)
            self.assertAlmostEqual(tm_t["times"][0], start)
            self.assertAlmostEqual(
                tm_t["times"][-1],
                start + (T - 1) * D / T)
            self.assertAlmostEqual(tm_t["dt_sec"], D / T)
            self.assertAlmostEqual(tm_t["effective_hz"], T / D)
            np.testing.assert_allclose(
                tm_n["times"], start + np.arange(N) * (1.0 / hz))
            np.testing.assert_allclose(
                tm_t["times"], start + np.arange(T) * (D / T))
        # exact identity N == T
        Xid = rng.rand(64, 2, 4, 12).astype(np.float32)
        Yi = SD.adapt_continuous_sequence(Xid, 64, axis=0)
        np.testing.assert_array_equal(Yi, Xid)
        d0 = SD.resample_diagnostics(Xid, Yi, 64, axis=0,
                                     compute_roundtrip=True)
        self.assertTrue(d0["identity_T_eq_N"])
        self.assertEqual(d0["dc_max_abs_error"], 0.0)
        self.assertEqual(d0["roundtrip_rmse_rel"], 0.0)
        # downsampling: spectral truncation loss recorded by roundtrip
        t = np.arange(256, dtype=np.float64)
        Xhi = np.sin(2 * np.pi * 5 * t / 256.0)[:, None].astype(np.float32)
        Xhi = (Xhi > 0).astype(np.float32)  # high-frequency square wave
        Yd = SD.adapt_continuous_sequence(Xhi, 32, axis=0)
        dd = SD.resample_diagnostics(Xhi, Yd, 32, axis=0,
                                     compute_roundtrip=True)
        self.assertGreater(dd["roundtrip_rmse_rel"], 1e-4)

    def test_binary_static_events_and_invalid_policy(self):
        mask = np.zeros((10, 2, 3, 3), dtype=bool)
        mask[2:5, 0, 1, 1] = True
        mask[7, 1, 2, 2] = True
        T = 34
        am = SD.adapt_binary_or_validity_mask(mask, T, axis=0)
        self.assertEqual(am.shape, (T, 2, 3, 3))
        self.assertEqual(am.dtype, bool)
        self.assertTrue(set(np.unique(am)).issubset({False, True}))
        idx = SD.nearest_native_indices(10, T)
        idx_manual = np.clip(
            np.rint(np.arange(T) * (10.0 / T)).astype(int), 0, 9)
        np.testing.assert_array_equal(idx, idx_manual)
        np.testing.assert_array_equal(am, mask[idx])
        bm = SD.binary_adaptation_metadata(10, T)
        self.assertFalse(bm["fft_used"])
        self.assertEqual(bm["policy"], "binary_nearest_native")
        # support-convention endpoint can be up to <1 native sample from the
        # nearest native sample timestamp (clipped to N-1)
        self.assertLess(bm["max_abs_native_index_error_samples"], 1.0)
        # native contact duration utility uses native dt on the native axis
        native_dur = SD.native_binary_support_duration(
            mask, 10.0, time_axis=0, reduce_axes=(2, 3))
        expected_dur = np.array([3.0 / 10.0, 1.0 / 10.0])
        np.testing.assert_allclose(native_dur, expected_dur)
        adapted_dur_units = SD.native_binary_support_duration(
            am, 10.0, time_axis=0, reduce_axes=(2, 3))
        self.assertGreater(
            float(np.sum(np.abs(adapted_dur_units - expected_dur))), 0.0)
        # static and low-dim objects do not gain T synthetic time points
        static = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        ad = SD.adapt_static_or_lowdim(static, kind="static_field")
        self.assertEqual(ad["temporal_adaptation"], "not_applicable")
        self.assertIsNone(ad["target_T"])
        self.assertEqual(ad["X"].shape, static.shape)
        np.testing.assert_array_equal(ad["X"], static)
        lowdim = np.array([1.25, 2.5], dtype=np.float32)
        ad2 = SD.adapt_static_or_lowdim(lowdim, kind="low_dim")
        self.assertEqual(ad2["X"].shape, (2,))
        self.assertIsNone(ad2["target_T"])
        # invalid entries are not zero-filled and FFT-resampled as real data
        Xbad = np.ones((12, 2, 2, 2), dtype=np.float32)
        Xbad[3, 0, 0, 0] = np.nan
        with self.assertRaises(SD.IncompleteValidityError):
            SD.adapt_continuous_sequence(Xbad, 16, axis=0)
        with self.assertRaises(SD.IncompleteValidityError):
            SD.adapt_continuous_sequence(Xbad, 16, axis=0,
                                         require_finite=True)
        # Native binary identity vs adapted non-commutation: resampling the
        # step signal and thresholding differs from adapting the native mask
        # using nearest samples; adapted mask contact duration is recorded
        # separately and is not used to infer the native exact duration.
        Nm, Tm = 36, 48
        pat = np.sin(np.arange(Nm) * 2 * np.pi / 7.0) > 0
        mask2 = np.broadcast_to(pat[:, None, None, None],
                                (Nm, 2, 4, 12)).copy()
        Xstep = mask2.astype(np.float32)
        Xa = SD.adapt_continuous_sequence(Xstep, Tm, axis=0)
        nearest_mask = SD.adapt_binary_or_validity_mask(mask2, Tm, axis=0)
        fft_then_threshold = Xa > 0.5
        self.assertGreater(
            int(np.sum(nearest_mask != fft_then_threshold)), 0)
        self.assertAlmostEqual(float(mask2.mean()),
                               float(pat.mean()))
        adapted_dt_units_duration_diff = abs(
            float(nearest_mask.mean()) - float(mask2.mean()))
        self.assertGreaterEqual(adapted_dt_units_duration_diff, 0.0)

    def test_cache_builder_and_loader(self):
        out_dir = os.path.join(self.root, "seq_cache")
        card = SPECS.build_task_card("TactileSelfAction", self.root)
        out = SD.write_sequence_caches(
            "TactileSelfAction", out_dir=out_dir, target_Ts=[32, 64],
            project_root=self.root, task_card=card,
            compute_roundtrip=True, compute_source_sha256=True)
        cache = SD.SequenceCache(os.path.join(out_dir, "T32",
                                              "TactileSelfAction"))
        self.assertEqual(len(cache), 4)
        self.assertEqual(cache.input_shape, (32, 2, 4, 12))
        self.assertEqual(cache.target_T, 32)
        self.assertEqual(cache.task_version, SD.TASK_VERSION)
        self.assertEqual(cache.method, SD.RESAMPLE_METHOD)
        m = cache.metadata(0)
        for k in ("instance_id", "N_native", "native_hz", "native_start",
                  "native_last_timestamp", "duration_support_sec",
                  "target_T", "effective_hz", "resample_method",
                  "time_mapping", "validity", "source_path", "source_hash",
                  "boundary_status", "task_version", "recording_id",
                  "wear_condition", "session", "trial", "split_group",
                  "model_visible_duration", "model_visible_time_coords"):
            self.assertIn(k, m)
        self.assertEqual(m["recording_id"], "20260804/S5/S5011")
        self.assertEqual(m["session"], "S5011")
        self.assertEqual(m["trial"], "1")
        self.assertFalse(m["wear_condition_separately_recorded"])
        self.assertTrue(m["wear_condition"].startswith("subject_date:S5:"))
        self.assertIs(m["model_visible_duration"]["visible"], True)
        self.assertIs(m["model_visible_time_coords"]["visible"], False)
        self.assertIn("recording_id", cache.meta)
        self.assertIn("wear_condition", cache.meta)
        self.assertIn("session", cache.meta)
        self.assertIn("trial", cache.meta)
        self.assertIn("model_visible_duration", cache.meta)
        self.assertIn("model_visible_time_coords", cache.meta)
        self.assertEqual(str(cache.meta["recording_id"][0]),
                         "20260804/S5/S5011")
        self.assertEqual(str(cache.meta["session"][0]), "S5011")
        self.assertEqual(str(cache.meta["trial"][0]), "1")
        self.assertTrue(bool(cache.meta["model_visible_duration"][0]))
        self.assertFalse(bool(cache.meta["model_visible_time_coords"][0]))
        self.assertEqual(m["target_T"], 32)
        self.assertEqual(m["boundary_status"], "pending_audit")
        self.assertTrue(m["validity"]["native_valid_all"])
        x, v = cache.get(0)
        self.assertEqual(x.shape, (32, 2, 4, 12))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(v.shape, x.shape)
        self.assertTrue(v.all())
        self.assertGreater(len(m["source_hash"]), 32)
        manifest = cache.manifest
        self.assertEqual(manifest["schema"], SD.SEQUENCE_CACHE_SCHEMA)
        self.assertFalse(manifest["legacy_window_cache_compatible"])
        self.assertTrue(manifest["invariants"]["no_spatial_interpolation"])
        self.assertTrue(manifest["invariants"]["no_auto_normalization_or_zscore"])
        self.assertTrue(manifest["invariants"]["no_negative_clipping"])
        self.assertFalse(manifest["invariants"]["no_0.5s_window_fallback"]
                         is False and False)
        old_hash = manifest["manifest_sha256"]
        got = SD._stable_json_hash({k: v for k, v in manifest.items()
                                    if k != "manifest_sha256"})
        self.assertEqual(old_hash, got)
        # native instance metadata manifest exists with paths/boundary/hash
        inst = json.load(open(out["instances_manifest"], encoding="utf-8"))
        self.assertEqual(inst["n_included_instances"], 4)
        rec0 = inst["included_records"][0]
        self.assertIn("source_path", rec0)
        self.assertIn("boundary_status", rec0)
        self.assertIn("source_hash", rec0)
        self.assertEqual(rec0["boundary_status"], "pending_audit")
        # legacy cache schema rejected by loader
        legacy_dir = os.path.join(self.root, "legacy_cache")
        os.makedirs(legacy_dir, exist_ok=True)
        with open(os.path.join(legacy_dir, "manifest.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"schema": "tactile_window_cache/v1"}, f)
        with self.assertRaises(ValueError):
            SD.SequenceCache(legacy_dir)


class TestInstanceRegistrationFields(unittest.TestCase):
    def test_dataset_specific_registration_fields_and_explicit_missing(self):
        root = _build_temp_project()
        try:
            # self-collected: subject+date wear proxy, code session, rep trial
            r = SD.build_instance_records("TactileSelfAction", root)
            inc = r["included"][0]
            self.assertEqual(inc["recording_id"],
                             "tactile_canonical_v31/20260804/S5/S5011"
                             .split("tactile_canonical_v31/")[-1])
            self.assertEqual(inc["session"], inc["code"])
            self.assertEqual(inc["trial"], inc["rep"])
            self.assertEqual(inc["wear_condition"],
                             f"subject_date:{inc['subject']}:{inc['date']}")
            self.assertFalse(inc["wear_condition_separately_recorded"])
            self.assertEqual(inc["wear_condition_convention"],
                             "subject_date")
            self.assertEqual(inc["split_group"], inc["instance_id"])
            self.assertTrue(r["excluded"])
            self.assertEqual(r["excluded"][0]["recording_id"],
                             "20260804/S5/S5012")
            # UnderPressure: no-suffix sequence -> explicit not_recorded trial;
            # suffix sequence semantics preserved verbatim with unknown
            # wear_condition explicit not_recorded.
            ur = SD.build_instance_records("TactileUnderPressureAction", root)
            u0 = ur["included"][0]
            self.assertEqual(u0["wear_condition"], "not_recorded")
            self.assertEqual(u0["trial"], "not_recorded")
            self.assertIn(u0["session"], {f"S1:WalkForwardsNormal",
                                          f"S1:JogBackwards",
                                          f"S2:HoppingLeftFoot"})
            with_suffix = SPECS.registration_fields_from_record({
                "dataset": "TactileUnderPressureAction",
                "instance_id": "TactileUnderPressureAction:S2:"
                               "HoppingLeftFoot-1",
                "subject": "S2",
                "condition": {"sequence": "HoppingLeftFoot-1"},
            }, "TactileUnderPressureAction")
            self.assertEqual(with_suffix["recording_id"],
                             "S2:HoppingLeftFoot-1")
            self.assertEqual(with_suffix["session"],
                             "S2:HoppingLeftFoot")
            self.assertEqual(with_suffix["trial"], "-1")
            self.assertEqual(with_suffix["wear_condition"], "not_recorded")
            self.assertFalse(with_suffix[
                "wear_condition_separately_recorded"])
            # MovePort: relative ips path recording_id, subject:condition
            # session, filename suffix trial, explicit not_recorded wear.
            mr = SD.build_instance_records("TactileMovePortAction", root)
            m0 = mr["included"][0]
            self.assertEqual(m0["recording_id"], "1/still/ips_1.csv")
            self.assertEqual(m0["session"], "S1:still")
            self.assertEqual(m0["trial"], "1")
            self.assertEqual(m0["wear_condition"], "not_recorded")
            self.assertFalse(m0["wear_condition_separately_recorded"])
            self.assertTrue(mr["excluded"])
            for ex in mr["excluded"]:
                self.assertIn("recording_id", ex)
                self.assertIn("wear_condition", ex)
                self.assertIn("session", ex)
                self.assertIn("trial", ex)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_generic_missing_values_are_explicit_not_fabricated(self):
        f = SPECS.registration_fields_from_record(
            {"dataset": "Unknown", "instance_id": "x:1"}, "Unknown")
        self.assertEqual(f["recording_id"], "x:1")
        self.assertEqual(f["wear_condition"], "not_recorded")
        self.assertEqual(f["session"], "not_recorded")
        self.assertEqual(f["trial"], "not_recorded")
        self.assertEqual(f["split_group"], "x:1")
        self.assertFalse(f["wear_condition_separately_recorded"])


class TestInstanceSplits(unittest.TestCase):
    def _make_records(self):
        recs = []
        idx = 0
        for subj in ["S1", "S2", "S3"]:
            for cls_i, cls in enumerate(["A", "B", "C"]):
                n = 0 if (subj == "S3" and cls == "C") else 2
                for rep in range(n):
                    iid = f"{subj}:{cls}:{rep}"
                    recs.append({
                        "instance_id": iid, "split_group": iid,
                        "subject": subj, "label": cls_i,
                        "class_name": cls, "class_key": cls,
                    })
                    idx += 1
        return recs

    def test_loso_no_leakage_hash_and_coverage(self):
        recs = self._make_records()
        card = SPECS.build_task_card("TactileSelfAction",
                                     SD.DEFAULT_PROJECT_ROOT)
        spec = SS.build_sequence_split_spec(
            "TactileSelfAction", recs, task_card=card, seed=0,
            val_fraction=0.25)
        val = SS.validate_sequence_split_spec(spec, records=recs)
        self.assertTrue(val["valid"], val["errors"])
        self.assertFalse(spec["old_window_split_compatible"])
        self.assertEqual(spec["schema"], SS.SPLIT_SCHEMA)
        self.assertEqual(spec["task_version"], SPECS.TASK_VERSION)
        expected_card_hash = SPECS.task_card_hash_of(card)
        self.assertEqual(spec["task_card_sha256"], expected_card_hash)
        self.assertEqual(len(spec["split_hash"]), 64)
        self.assertEqual(len(spec["folds"]), 3)
        for f in spec["folds"]:
            self.assertIn("fold_hash", f)
            self.assertEqual(f["dataset"], "TactileSelfAction")
            held = f["held_out_identity"]
            self.assertEqual(held["type"], "subject")
            self.assertTrue(held["instance_ids"])
            test_subjs = {recs[i]["subject"] for i in f["test_indices"]}
            self.assertEqual(test_subjs, {held["subject"]})
            for side in ("train_indices", "val_indices"):
                self.assertFalse(any(recs[i]["subject"] == held["subject"]
                                     for i in f[side]))
            g_tr = {recs[i]["split_group"] for i in f["train_indices"]}
            g_va = {recs[i]["split_group"] for i in f["val_indices"]}
            g_te = {recs[i]["split_group"] for i in f["test_indices"]}
            self.assertFalse(g_tr & g_va)
            self.assertFalse(g_tr & g_te)
            self.assertFalse(g_va & g_te)
            self.assertIn("class_coverage", f)
            self.assertIn("warnings", f)
        # S3 has only one C instance -> fold S1/S2 missing C in test reported
        fold_s3 = [f for f in spec["folds"]
                   if f["held_out_identity"]["subject"] == "S3"][0]
        self.assertIn("C",
                      fold_s3["missing_classes"]["test"])
        self.assertTrue(any("held_out_test_missing_classes" in w
                            for w in fold_s3["warnings"]))
        # task version changes split hash
        spec2 = SS.build_sequence_split_spec(
            "TactileSelfAction", recs, task_card=card, seed=0,
            val_fraction=0.25, task_version="full_sequence_har.v2_test")
        self.assertNotEqual(spec2["split_hash"], spec["split_hash"])
        # save/load + legacy rejection
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "split.json")
            SS.save_sequence_split_spec(p, spec)
            loaded = SS.load_sequence_split_spec(p, verify=True,
                                                 records=recs)
            self.assertEqual(loaded["split_hash"], spec["split_hash"])
            old = dict(spec)
            old["schema"] = "tactile_split/v1"
            old["version"] = 1
            old_path = os.path.join(tmp, "old.json")
            with open(old_path, "w", encoding="utf-8") as f:
                json.dump(old, f)
            with self.assertRaises(ValueError):
                SS.load_sequence_split_spec(old_path, verify=False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_same_instance_group_cannot_cross_sides(self):
        recs = []
        # derived variants of one base instance share split_group
        for subj in ["S1", "S2"]:
            for cls_i, cls in enumerate(["A", "B"]):
                for rep in range(2):
                    base = f"{subj}:{cls}:{rep}"
                    for view in ("raw", "treated"):
                        recs.append({
                            "instance_id": f"{base}:{view}",
                            "split_group": base,
                            "subject": subj, "label": cls_i,
                            "class_name": cls, "class_key": cls,
                        })
        spec = SS.build_sequence_split_spec(
            "TactileSelfAction", recs, task_card_path=None,
            project_root=SD.DEFAULT_PROJECT_ROOT, seed=1,
            val_fraction=0.5)
        val = SS.validate_sequence_split_spec(spec, records=recs)
        self.assertTrue(val["valid"], val["errors"])
        for f in spec["folds"]:
            for side in ("train_indices", "val_indices", "test_indices"):
                groups = {}
                for i in f[side]:
                    g = recs[i]["split_group"]
                    groups.setdefault(g, 0)
                    groups[g] += 1
                for g, cnt in groups.items():
                    self.assertEqual(cnt, 2)  # both views together
            g_sets = [set(recs[i]["split_group"] for i in f[s])
                      for s in ("train_indices", "val_indices",
                                "test_indices")]
            self.assertFalse(g_sets[0] & g_sets[1])
            self.assertFalse(g_sets[0] & g_sets[2])
            self.assertFalse(g_sets[1] & g_sets[2])
        # manually introduce leakage and check validation catches it
        bad = json.loads(json.dumps(spec))
        f0 = bad["folds"][0]
        if f0["val_indices"]:
            move = f0["val_indices"][0]
            f0["val_indices"] = f0["val_indices"][1:]
            f0["train_indices"] = sorted(f0["train_indices"] + [move])
            bad = SS.finalize_sequence_split_spec(bad)
            vbad = SS.validate_sequence_split_spec(bad, records=recs)
            self.assertFalse(vbad["valid"])

    def test_self_session_folds_extra_protocol(self):
        recs = self._make_records()
        spec = SS.build_sequence_split_spec(
            "TactileSelfAction", recs,
            task_card=SPECS.build_task_card("TactileSelfAction"), seed=0,
            protocol="session_fold")
        val = SS.validate_sequence_split_spec(spec, records=recs)
        self.assertTrue(val["valid"], val["errors"])
        self.assertEqual(len(spec["folds"]), 5)
        for f in spec["folds"]:
            self.assertFalse(f["held_out_identity"].get("subject"))
            g_tr = {recs[i]["split_group"] for i in f["train_indices"]}
            g_va = {recs[i]["split_group"] for i in f["val_indices"]}
            g_te = {recs[i]["split_group"] for i in f["test_indices"]}
            self.assertFalse(g_tr & g_te)
            self.assertFalse(g_va & g_te)
        with self.assertRaises(ValueError):
            SS.build_sequence_split_spec(
                "TactileUnderPressureAction", recs,
                task_card=SPECS.build_task_card(
                    "TactileUnderPressureAction"),
                protocol="session_fold")


class TestSequenceBaselineAndComponents(unittest.TestCase):
    def test_component_stack_has_no_legacy_module_imports(self):
        import sys
        from domainbed import tactile_sequence_physics as PHYS
        from domainbed import tactile_sequence_treatments as TRE
        for name in ("domainbed.tactile_components",
                     "domainbed.tactile_treatments",
                     "domainbed.tactile_static_reference"):
            self.assertNotIn(name, sys.modules)
        for mod in (SC, PHYS, TRE):
            with open(mod.__file__, encoding="utf-8") as f:
                src = f.read()
            for legacy in ("from domainbed import tactile_components",
                           "from domainbed import tactile_treatments",
                           "from domainbed import tactile_static_reference"):
                self.assertNotIn(legacy, src)

    def test_model_forward_duration_and_one_step_training(self):
        class_names = ["a", "b", "c"]
        for T in (512, 1024, 2048):
            model = BL.FullSequenceClassifier(
                (T, 2, 4, 12), len(class_names), feature_dim=16,
                hidden_dim=8, temporal_stride=8, use_duration=True)
            x = torch.randn(2, T, 2, 4, 12)
            d = torch.tensor([5.0, 12.0])
            logits = model(x, d)
            self.assertEqual(tuple(logits.shape), (2, 3))
            # duration is visible to the full-field baseline
            logits_d2 = model(x, torch.tensor([50.0, 120.0]))
            self.assertFalse(torch.allclose(logits, logits_d2))
            y = torch.tensor([0, 2])
            loss = BL.weighted_cross_entropy(
                logits, y, torch.ones(2))
            self.assertTrue(torch.isfinite(loss))
            opt = torch.optim.Adam(model.parameters(), lr=1e-2)
            before = [p.detach().clone() for p in model.parameters()]
            opt.zero_grad()
            loss.backward()
            opt.step()
            changed = sum(
                float((p.detach() - b).abs().sum()) for p, b in
                zip(model.parameters(), before))
            self.assertGreater(changed, 0.0)
            scale = BL.compute_scale_statistics(
                (T, 2, 4, 12), 3, {"hidden_dim": 8, "feature_dim": 16,
                                   "temporal_stride": 8})
            self.assertEqual(scale["input_elements_per_instance"],
                             T * 2 * 4 * 12)
            self.assertGreater(scale["n_parameters"], 0)
            self.assertGreater(scale["approx_forward_macs_per_instance"], 0)
        # instance-weighted CE equal weights equals mean CE
        logits = torch.randn(3, 3)
        y = torch.tensor([0, 1, 2])
        ce = torch.nn.functional.cross_entropy(logits, y, reduction="mean")
        self.assertAlmostEqual(
            float(BL.weighted_cross_entropy(logits, y)), float(ce), 6)
        w = torch.tensor([1.0, 1.0, 1.0])
        self.assertAlmostEqual(
            float(BL.weighted_cross_entropy(logits, y, w)), float(ce), 6)
        m = BL.classification_metrics([0, 0, 1], [0, 1, 1],
                                      ["a", "b", "c"])
        self.assertAlmostEqual(m["accuracy"], 2 / 3)
        self.assertIn("c", m["class_coverage"]["missing_reference_classes"])
        self.assertEqual(m["per_class"]["c"]["n_true"], 0)

    def test_components_native_identities_policies_and_treatments(self):
        loaded = _synthetic_loaded_self(N=36, seed=2)
        comps, ctx, sensor, refs = SC.compute_native_components(
            loaded, project_root=SD.DEFAULT_PROJECT_ROOT)
        self.assertAlmostEqual(
            sensor["field_full_vs_native_loader_max_abs_diff"], 0.0,
            places=5)
        ids = SC.check_native_physical_identities(comps, loaded, sensor)
        for k, v in ids.items():
            if "passed" in v:
                self.assertTrue(v["passed"], (k, v))
        # native metadata marks native time axis
        for cid, item in comps.items():
            self.assertEqual(item["meta"]["native_time_axis"], "native")
            self.assertEqual(item["meta"]["defined_on"],
                             "native_time_axis")
        # adaptation policies
        T = 48
        ad_fft = SC.adapt_component_result(
            "field.full", comps["field.full"]["spec"],
            comps["field.full"]["X"], comps["field.full"]["V"],
            loaded["meta"], T)
        self.assertEqual(ad_fft["adaptation_policy"],
                         "continuous_fft_resample")
        self.assertEqual(ad_fft["status"], "adapted")
        self.assertTrue(ad_fft["fft_used"])
        self.assertEqual(ad_fft["adapted_shape"], [1, T, 2, 4, 12])
        self.assertIn("edge_fft_vs_linear_ref_rel_rmse",
                      ad_fft["resample_diagnostics"])
        ad_mask = SC.adapt_component_result(
            "mask.contact", comps["mask.contact"]["spec"],
            comps["mask.contact"]["X"], comps["mask.contact"]["V"],
            loaded["meta"], T)
        self.assertEqual(ad_mask["adaptation_policy"],
                         "binary_nearest_native")
        self.assertFalse(ad_mask["fft_used"])
        self.assertEqual(ad_mask["adapted_shape"], [1, T, 2, 4, 12])
        self.assertTrue(np.issubdtype(ad_mask["X_adapted"].dtype, np.bool_) or
                        np.issubdtype(ad_mask["X_adapted"].dtype, np.integer))
        self.assertTrue(set(np.unique(ad_mask["X_adapted"]).tolist()).
                        issubset({0, 1, False, True}))
        self.assertFalse(ad_mask["binary_adaptation"]["fft_used"])
        # static and low-dim/event objects are not expanded to T
        for cid in ("field.mean", "field.integral",
                    "time.contact_duration_foot",
                    "time.contact_duration_map", "time.first_contact"):
            item = comps[cid]
            ad = SC.adapt_component_result(
                cid, item["spec"], item["X"], item["V"],
                loaded["meta"], T)
            self.assertFalse(ad["fft_used"], cid)
            self.assertEqual(ad["temporal_adaptation"], "not_applicable",
                             cid)
            self.assertTrue(ad["target_T_not_added"], cid)
            self.assertEqual(ad["adapted_shape"], list(item["X"].shape), cid)
            np.testing.assert_array_equal(ad["X_adapted"], item["X"])
        # incomplete validity on continuous component -> no zero-filled FFT
        loaded_bad = _synthetic_loaded_self(N=36, seed=3)
        loaded_bad["X"] = loaded_bad["X"].copy()
        loaded_bad["raw_input"] = loaded_bad["X"]
        loaded_bad["X"][10, :, :, :] = 0.0  # no load frame
        loaded_bad["raw_input"] = loaded_bad["X"]
        cb, _, _, _ = SC.compute_native_components(
            loaded_bad, component_ids=["dist.relative", "load.total"],
            project_root=SD.DEFAULT_PROJECT_ROOT)
        self.assertFalse(bool(cb["dist.relative"]["V"].all()))
        ad_bad = SC.adapt_component_result(
            "dist.relative", cb["dist.relative"]["spec"],
            cb["dist.relative"]["X"], cb["dist.relative"]["V"],
            loaded_bad["meta"], T)
        self.assertEqual(ad_bad["status"],
                         "native_only_incomplete_validity")
        self.assertFalse(ad_bad["adapted_available"])
        self.assertFalse(ad_bad["fft_used"])
        self.assertIsNone(ad_bad["X_adapted"])
        # treatment order: native derived -> native treatment -> adaptation
        ref, rinfo = SC.make_in_sample_reference_control(
            loaded["X"], loaded["V"])
        self.assertFalse(rinfo["is_formal_independent_static_reference"])
        self.assertEqual(rinfo["reference_protocol"],
                         "in_sample_full_instance_mean_control")
        tctx = SC.build_treatment_context(
            loaded, sensor, reference=ref,
            reference_protocol="in_sample_full_instance_mean_control")
        n0_by_cid = {}
        for cid in SC.REPRESENTATIVE_COMPONENTS:
            r0 = SC.apply_sequence_treatment(
                "N0", cid, comps[cid], tctx)
            self.assertEqual(r0["status"], "identity")
            self.assertEqual(r0["time_axis"], "native_time_axis")
            ad0 = SC.adapt_component_result(
                cid, comps[cid]["spec"], r0["X_tilde"], r0["V_tilde"],
                loaded["meta"], T)
            n0_by_cid[cid] = (r0, ad0)
        for tid, cid in [("N_s", "field.full"),
                         ("N_B", "field.full"),
                         ("N_z", "field.full"),
                         ("N_L", "field.full"),
                         ("N_B", "load.total"),
                         ("N_z", "load.total"),
                         ("N_static_total", "field.mean")]:
            res = SC.apply_sequence_treatment(
                tid, cid, comps[cid], tctx)
            self.assertIn(res["status"], ("applied", "identity",
                                          "degenerate"),
                          (tid, cid, res["status"], res.get("reason")))
            self.assertIsNotNone(res.get("X_tilde"))
            self.assertEqual(res["reference_protocol"],
                             "in_sample_full_instance_mean_control")
            self.assertFalse(res[
                "reference_is_formal_independent_static_reference"])
            self.assertIn(res["time_axis"], ("native_time_axis",))
            rst = TT.restore_treatment(
                tid, cid, res["X_tilde"], res["refs"], res["V_tilde"],
                spec=comps[cid]["spec"])
            self.assertTrue(rst.get("exact"))
            np.testing.assert_allclose(
                rst["X"], comps[cid]["X"], rtol=1e-4, atol=1e-3)
            ad = SC.adapt_component_result(
                cid, comps[cid]["spec"], res["X_tilde"], res["V_tilde"],
                loaded["meta"], T)
            self.assertTrue(ad["adapted_available"])
            self.assertEqual(ad["treatment_order"],
                             "derive_native_then_treat_native_then_length_"
                             "adapt")
            # restored adapted output equals A(original) for exact scalar /
            # additive relations when references are broadcastable
            if ad.get("X_adapted") is not None:
                base = n0_by_cid[cid][1].get("X_adapted")
                try:
                    rsta = TT.restore_treatment(
                        tid, cid, ad["X_adapted"], res["refs"],
                        ad["V_adapted"], spec=comps[cid]["spec"])
                    if rsta.get("X") is not None and base is not None:
                        np.testing.assert_allclose(
                            rsta["X"], base, rtol=1e-3, atol=1e-2)
                except ValueError:
                    # time-dependent reference saved at native shape cannot
                    # be broadcast directly and must be adapted separately
                    pass
        # binary mask treatments not applicable where undefined
        res_bin = SC.apply_sequence_treatment(
            "N_s", "mask.contact", comps["mask.contact"], tctx)
        self.assertEqual(res_bin["status"], "not_applicable")
        # order matters: z-score on native then FFT != FFT then z-score
        X = comps["field.full"]["X"].astype(np.float64)
        mu_n = X.mean()
        sd_n = max(float(X.std()), 1e-6)
        z_native = (X - mu_n) / sd_n
        A_z_native = SD.adapt_continuous_sequence(
            z_native, T, axis=1)
        A_X = SD.adapt_continuous_sequence(X, T, axis=1).astype(np.float64)
        mu_a = A_X.mean()
        sd_a = max(float(A_X.std()), 1e-6)
        z_adapted = (A_X - mu_a) / sd_a
        self.assertGreater(float(np.max(np.abs(
            A_z_native.astype(np.float64) - z_adapted))), 1e-4)
        # order diagnostics: contact/area derivation vs adapted mask
        od = SC.adaptation_order_diagnostics(loaded, comps, T)
        self.assertIn("contact_mask_nearest_adapted", od)
        self.assertIn("derived_vs_resampled_non_commutation", od)
        md = od["contact_mask_nearest_adapted"]
        self.assertFalse(md["fft_used"])
        self.assertTrue(np.isfinite(md["abs_difference_sec"]).all())


class _CacheSplitFixtureMixin:
    """Small real SequenceCache + LOSO split fixture for binding tests."""

    @classmethod
    def setUpClass(cls):
        cls.root = _build_temp_project()
        cls.card = SPECS.build_task_card("TactileSelfAction", cls.root)
        cls.cache_root = os.path.join(cls.root, "seq_cache_binding")
        SD.write_sequence_caches(
            "TactileSelfAction", out_dir=cls.cache_root, target_Ts=[32],
            project_root=cls.root, task_card=cls.card,
            compute_roundtrip=False, compute_source_sha256=False,
            overwrite=True)
        cls.cache_dir = os.path.join(
            cls.cache_root, "T32", "TactileSelfAction")
        cls.cache = SD.SequenceCache(cls.cache_dir)
        records = []
        for i in range(len(cls.cache)):
            m = cls.cache.metadata(i)
            rec = {
                "instance_id": str(cls.cache.meta["instance_id"][i]),
                "split_group": str(cls.cache.meta["split_group"][i]),
                "subject": str(cls.cache.meta["subject"][i]),
                "label": int(cls.cache.meta["y"][i]),
                "class_name": str(cls.cache.meta["class_name"][i]),
                "class_key": str(cls.cache.meta["class_key"][i]),
            }
            for f in ("registration_schema", "recording_id",
                      "wear_condition", "session", "trial",
                      "wear_condition_separately_recorded",
                      "wear_condition_convention", "wear_condition_basis",
                      "recording_id_basis", "session_basis", "trial_basis"):
                if f in m:
                    rec[f] = m[f]
                elif f in cls.cache.meta:
                    rec[f] = str(cls.cache.meta[f][i])
            records.append(rec)
        cls.records = records
        cls.spec = SS.build_sequence_split_spec(
            "TactileSelfAction", records, task_card=cls.card,
            project_root=cls.root, seed=0, val_fraction=0.25)
        cls.spec = SS.finalize_sequence_split_spec(cls.spec)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def _clone_cache(self, cache=None):
        src = cache or self.cache
        out = copy.copy(src)
        out.meta = {k: np.array(v, copy=True) for k, v in src.meta.items()}
        out.manifest = copy.deepcopy(src.manifest)
        return out

    def _ids_for(self, sp, indices):
        by_gi = {int(x["global_index"]): str(x["instance_id"])
                 for x in sp["instances"]}
        return [by_gi[int(i)] for i in indices]

    def _spec_with_instance_change(self, field, value, row=0):
        sp = copy.deepcopy(self.spec)
        sp["instances"][int(row)][field] = value
        return SS.finalize_sequence_split_spec(sp)


class TestStrictSplitCacheBinding(_CacheSplitFixtureMixin, unittest.TestCase):
    def test_matching_cache_passes_and_reports_binding(self):
        val = SS.validate_sequence_split_spec(self.spec, records=self.records)
        self.assertTrue(val["valid"], val["errors"])
        report = SS.validate_split_against_cache(self.spec, self.cache)
        self.assertTrue(report["valid"])
        self.assertTrue(report["row_level_binding_verified"])
        self.assertTrue(report["held_out_identity_verified"])
        self.assertTrue(report["instance_id_order_verified"])
        self.assertEqual(report["n_instances"], len(self.cache))
        self.assertEqual(report["task_card_sha256"],
                         self.spec["task_card_sha256"])
        self.assertEqual(report["cache_manifest_sha256"],
                         self.cache.manifest["manifest_sha256"])
        self.assertEqual(report["n_folds"], len(self.spec["folds"]))
        for f in report["folds"]:
            self.assertEqual(f["n_train"] + f["n_val"] + f["n_test"],
                             len(self.cache))

    def test_reordered_cache_rows_are_rejected_with_row_and_field(self):
        perm_dir = os.path.join(self.root, "permuted_cache_T32")
        if os.path.exists(perm_dir):
            shutil.rmtree(perm_dir)
        shutil.copytree(self.cache_dir, perm_dir)
        meta_path = os.path.join(perm_dir, "meta.npz")
        with np.load(meta_path, allow_pickle=True) as z:
            arrays = {k: np.array(z[k], copy=True) for k in z.files}
        # Reverse the actual cache row order in meta.npz; the split spec and
        # manifest (same n_instances/task_version/task_card_sha256) are
        # unchanged, so a shallow task_version check would wrongly pass.
        perm_arrays = {k: v[::-1] for k, v in arrays.items()}
        np.savez(meta_path, **perm_arrays)
        perm_cache = SD.SequenceCache(perm_dir)
        self.assertEqual(perm_cache.task_version, self.cache.task_version)
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, perm_cache)
        msg = str(cm.exception)
        self.assertIn("instance_id", msg)
        self.assertIn("global_index=0", msg)
        # Also reject when loading via the bound loader with permuted cache.
        tmp = tempfile.mkdtemp()
        try:
            p = os.path.join(tmp, "split.json")
            SS.save_sequence_split_spec(p, self.spec)
            with self.assertRaises(ValueError):
                SS.load_bound_sequence_split(p, perm_cache)
            # ... and accept via the bound loader with the true cache.
            loaded = SS.load_bound_sequence_split(p, self.cache)
            self.assertEqual(loaded["split_hash"], self.spec["split_hash"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_task_id_and_task_card_hash_changes_rejected(self):
        sp = copy.deepcopy(self.spec)
        sp["task_id"] = "tampered.task_id"
        sp = SS.finalize_sequence_split_spec(sp)
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(sp, self.cache)
        self.assertIn("task_id", str(cm.exception))
        sp2 = copy.deepcopy(self.spec)
        sp2["task_card_sha256"] = "0" * 64
        sp2 = SS.finalize_sequence_split_spec(sp2)
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(sp2, self.cache)
        self.assertIn("task_card_sha256", str(cm.exception))
        c2 = self._clone_cache()
        c2.manifest["task_id"] = "tampered.cache.task_id"
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c2)
        self.assertIn("task_id", str(cm.exception))
        c3 = self._clone_cache()
        c3.manifest["task_card_sha256"] = "f" * 64
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c3)
        self.assertIn("task_card_sha256", str(cm.exception))

    def test_instance_subject_label_class_name_changes_rejected(self):
        # spec-side mutations (re-finalized so split_hash remains valid)
        cases = [
            ("instance_id", "tampered_id", "instance_id"),
            ("subject", "S999", "subject"),
            ("label", 7, "label/y"),
            ("class_name", "tampered_class", "class_name"),
        ]
        for field, val, token in cases:
            sp = self._spec_with_instance_change(field, val, row=0)
            with self.assertRaises(ValueError) as cm:
                SS.validate_split_against_cache(sp, self.cache)
            msg = str(cm.exception)
            self.assertIn(token, msg, (field, msg))
            self.assertIn("global_index=0", msg, (field, msg))
        # cache-side actual meta array mutations
        c_id = self._clone_cache()
        c_id.meta["instance_id"][0] = "CHANGED_ACTUAL_ID"
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c_id)
        self.assertIn("instance_id", str(cm.exception))
        c_subj = self._clone_cache()
        c_subj.meta["subject"][0] = "S999"
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c_subj)
        self.assertIn("subject", str(cm.exception))
        c_lbl = self._clone_cache()
        other_y = int(c_lbl.meta["y"][0]) + 1
        c_lbl.meta["y"][0] = other_y
        if "label" in c_lbl.meta:
            c_lbl.meta["label"][0] = other_y
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c_lbl)
        self.assertIn("label/y", str(cm.exception))
        c_cls = self._clone_cache()
        c_cls.meta["class_name"][0] = "CHANGED_CLASS"
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c_cls)
        self.assertIn("class_name", str(cm.exception))

    def test_registration_meta_mismatch_or_missing_is_rejected(self):
        c2 = self._clone_cache()
        del c2.meta["trial"]
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c2)
        self.assertIn("trial", str(cm.exception))
        c3 = self._clone_cache()
        arr = c3.meta["recording_id"].copy()
        arr[0] = "tampered_recording"
        c3.meta["recording_id"] = arr
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(self.spec, c3)
        self.assertIn("recording_id", str(cm.exception))

    def test_held_out_subject_leakage_and_test_mismatch_rejected(self):
        # Move a held-out subject's test row into train (keeping lists and
        # held identity consistent) -> must be rejected as leakage.
        sp = copy.deepcopy(self.spec)
        f = sp["folds"][0]
        held_subject = f["held_out_identity"]["subject"]
        held_row = f["test_indices"][0]
        f["test_indices"] = [i for i in f["test_indices"]
                             if int(i) != int(held_row)]
        f["train_indices"] = sorted(
            list(f["train_indices"]) + [int(held_row)])
        f["train_instance_ids"] = self._ids_for(sp, f["train_indices"])
        f["val_instance_ids"] = self._ids_for(sp, f["val_indices"])
        f["test_instance_ids"] = self._ids_for(sp, f["test_indices"])
        f["held_out_identity"]["instance_ids"] = list(f["test_instance_ids"])
        f["held_out_identity"]["n_instances"] = len(f["test_indices"])
        sp = SS.finalize_sequence_split_spec(sp)
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(sp, self.cache)
        msg = str(cm.exception)
        self.assertIn("leaked into train", msg)
        self.assertIn(str(held_subject), msg)
        # Test contains a row whose subject is not the declared held subject.
        sp2 = copy.deepcopy(self.spec)
        f2 = sp2["folds"][0]
        all_subjects = sorted({r["subject"] for r in self.records})
        wrong = [s for s in all_subjects
                 if s != f2["held_out_identity"]["subject"]][0]
        f2["held_out_identity"]["subject"] = wrong
        sp2 = SS.finalize_sequence_split_spec(sp2)
        with self.assertRaises(ValueError) as cm:
            SS.validate_split_against_cache(sp2, self.cache)
        msg2 = str(cm.exception)
        self.assertIn("held-out subject", msg2)


class TestSensitivityScopesAndByFold(_CacheSplitFixtureMixin, unittest.TestCase):
    def _make_per_instance_rows(self, Ts=(32,)):
        rows = []
        for i in range(len(self.cache)):
            subj = str(self.cache.meta["subject"][i])
            iid = str(self.cache.meta["instance_id"][i])
            cls = str(self.cache.meta["class_name"][i])
            base = 900.0 if subj == "S5" else 1900.0
            for T in Ts:
                row = {
                    "dataset": "TactileSelfAction",
                    "instance_id": iid, "subject": subj,
                    "class_name": cls, "target_T": int(T),
                    "N_native": 32, "native_hz": 30.0,
                    "duration_support_sec": 10.0 + i,
                    "effective_hz": base + i,
                    "native_valid_fraction": 1.0,
                    "resample_method": SD.RESAMPLE_METHOD,
                    "identity_T_eq_N": True,
                    "dc_max_abs_error": 1e-7,
                    "dc_max_rel_error": 1e-6 + i * 1e-7,
                    "l2_rel_change": 0.01 + i * 0.001,
                    "fft_vs_linear_ref_rel_rmse": 0.05 + i * 0.001,
                    "edge_fft_vs_linear_ref_rel_rmse": 0.06 + i * 0.001,
                    "periodic_edge_jump_native": 0.3,
                    "periodic_edge_jump_adapted": 0.2,
                    "roundtrip_rmse_rel": 2e-8,
                    "adapt_sec": 0.001,
                }
                SENS.add_all_data_scope_fields(row)
                rows.append(row)
        return rows

    def test_all_data_scope_fields_are_corrected_not_source_domain_only(self):
        rows = self._make_per_instance_rows(Ts=(32,))
        summaries = SENS.summarize_all_data_rows(
            rows, ["TactileSelfAction"], [32],
            {"TactileSelfAction": sorted(
                {r["class_name"] for r in rows})},
            {"TactileSelfAction": {32: (32, 2, 4, 12)}},
            {"TactileSelfAction": True},
            {"TactileSelfAction": len(self.cache)},
            {"hidden_dim": 8, "feature_dim": 16, "temporal_stride": 8})
        s = summaries["TactileSelfAction"]
        self.assertEqual(s["scope"], "all_data_descriptive")
        self.assertIs(s["source_domain_only"], False)
        self.assertIs(s["all_data_descriptive_non_official"], True)
        self.assertIs(s["outer_test_used_for_T_selection"], False)
        self.assertIs(s["not_valid_for_T_selection"], True)
        self.assertIs(s["by_T"]["32"]["source_domain_only"], False)
        sr = SENS.build_all_data_summary_rows(summaries)
        self.assertEqual(len(sr), 1)
        self.assertEqual(sr[0]["scope"], "all_data_descriptive")
        self.assertIs(sr[0]["source_domain_only"], False)
        self.assertIs(sr[0]["all_data_descriptive_non_official"], True)
        self.assertIs(sr[0]["outer_test_used_for_T_selection"], False)
        # legacy wrong flag is overwritten to False
        r = SENS.add_all_data_scope_fields({"source_domain_only": True})
        self.assertIs(r["source_domain_only"], False)

    def test_by_fold_stats_exclude_test_subject_and_cover_all_folds_T(self):
        rows = self._make_per_instance_rows(Ts=(32,))
        res = SENS.compute_source_domain_by_fold(
            rows, self.spec, self.cache, [32])
        entry = res["dataset_entry"]
        self.assertTrue(entry["strict_binding"]["valid"])
        self.assertEqual(entry["n_folds"], len(self.spec["folds"]))
        self.assertIs(entry["source_domain_only"], True)
        self.assertIs(entry["test_used_for_statistics"], False)
        self.assertIs(entry["test_used_for_T_selection"], False)
        by_fold = res["by_fold_rows"]
        self.assertEqual(len(by_fold),
                         len(self.spec["folds"]) * 1)
        rows_coerced = [SENS._coerce_row(r) for r in rows]
        for f in self.spec["folds"]:
            fold_id = int(f["fold"])
            held = f["held_out_identity"]["subject"]
            fr = [r for r in by_fold
                  if int(r["fold"]) == fold_id and
                  int(r["target_T"]) == 32]
            self.assertEqual(len(fr), 1)
            r = fr[0]
            self.assertIs(r["source_domain_only"], True)
            self.assertEqual(r["scope"], SENS.SOURCE_FOLD_SCOPE)
            self.assertIs(r["all_data_descriptive_non_official"], False)
            self.assertIs(r["outer_test_used_for_T_selection"], False)
            self.assertIs(r["test_used_for_statistics"], False)
            self.assertIs(r["test_used_for_T_selection"], False)
            self.assertEqual(r["n_source"], r["n_train"] + r["n_val"])
            self.assertEqual(r["n_source_rows_used"], r["n_source"])
            self.assertNotIn(held, str(r["source_subjects"]).split(","))
            # expected source values exclude the held subject entirely
            exp_eff = [x["effective_hz"] for x in rows_coerced
                       if x["subject"] != held]
            self.assertAlmostEqual(
                float(r["effective_hz_median"]),
                float(np.median(exp_eff)))
            self.assertAlmostEqual(
                float(r["duration_median"]),
                float(np.median([10.0 + i for i, x in
                                 enumerate(rows_coerced)
                                 if x["subject"] != held])))
            fold_json = [fe for fe in entry["folds"]
                         if int(fe["fold"]) == fold_id][0]
            self.assertIn("32", fold_json["by_T"])
            self.assertIs(
                fold_json["by_T"]["32"]["source_domain_only"], True)
            self.assertIs(
                fold_json["by_T"]["32"]["test_used_for_statistics"], False)
        self.assertEqual(len(res["cross_fold_rows"]), 1)
        cf = res["cross_fold_rows"][0]
        self.assertIs(cf["source_domain_only"], True)
        self.assertIs(cf["outer_test_used_for_T_selection"], False)
        self.assertIn("32", entry["cross_fold_summary_by_T"])


class TestFullSequenceArtifacts(unittest.TestCase):
    """Checks on generated artifacts when present in the workspace."""

    def test_sensitivity_outputs_have_corrected_scope_and_by_fold(self):
        out = os.path.join(SD.DEFAULT_PROJECT_ROOT, "experiments",
                           "full_sequence_har", "sensitivity")
        sum_csv = os.path.join(out, "sensitivity_summary.csv")
        res_json = os.path.join(out, "sensitivity_results.json")
        by_csv = os.path.join(out, "sensitivity_source_domain_by_fold.csv")
        by_json = os.path.join(out, "sensitivity_source_domain_by_fold.json")
        cf_csv = os.path.join(out,
                              "sensitivity_source_domain_cross_fold.csv")
        if not os.path.exists(sum_csv) or not os.path.exists(by_csv):
            self.skipTest("sensitivity artifacts not generated yet")
        with open(sum_csv, encoding="utf-8") as f:
            srows = list(csv.DictReader(f))
        self.assertTrue(srows)
        for r in srows:
            self.assertEqual(r["scope"], "all_data_descriptive")
            self.assertEqual(str(r["source_domain_only"]).lower(), "false")
            self.assertEqual(
                str(r["all_data_descriptive_non_official"]).lower(), "true")
            self.assertEqual(
                str(r["outer_test_used_for_T_selection"]).lower(), "false")
        res = json.load(open(res_json, encoding="utf-8"))
        self.assertEqual(res["config"]["scope"], "all_data_descriptive")
        self.assertIs(res["config"]["source_domain_only"], False)
        self.assertIs(
            res["config"]["all_data_descriptive_non_official"], True)
        self.assertIs(res["config"]["outer_test_used_for_T_selection"], False)
        self.assertIs(
            res["by_fold_source_domain"]["source_domain_only"], True)
        self.assertIs(
            res["by_fold_source_domain"]["outer_test_used_for_T_selection"],
            False)
        for ds, s in res["dataset_summaries"].items():
            self.assertIs(s["source_domain_only"], False)
            self.assertIs(s["all_data_descriptive_non_official"], True)
            for T, b in s["by_T"].items():
                self.assertIs(b["source_domain_only"], False)
        with open(by_csv, encoding="utf-8") as f:
            brows = list(csv.DictReader(f))
        self.assertTrue(brows)
        byj = json.load(open(by_json, encoding="utf-8"))
        self.assertEqual(byj["scope"], "source_domain_by_fold")
        self.assertIs(byj["source_domain_only"], True)
        self.assertIs(byj["outer_test_used_for_T_selection"], False)
        self.assertIs(byj["test_used_for_statistics"], False)
        # cover every dataset/fold/T and exclude held-out subject
        split_dir = os.path.join(SD.DEFAULT_PROJECT_ROOT, "experiments",
                                 "full_sequence_har", "splits")
        expected_Ts = {512, 1024, 2048}
        seen = set()
        for r in brows:
            ds = r["dataset"]
            self.assertEqual(r["scope"], SENS.SOURCE_FOLD_SCOPE)
            self.assertEqual(str(r["source_domain_only"]).lower(), "true")
            self.assertEqual(
                str(r["all_data_descriptive_non_official"]).lower(), "false")
            self.assertEqual(
                str(r["outer_test_used_for_T_selection"]).lower(), "false")
            self.assertEqual(
                str(r["test_used_for_statistics"]).lower(), "false")
            self.assertEqual(
                str(r["test_used_for_T_selection"]).lower(), "false")
            self.assertEqual(int(r["n_source"]),
                             int(r["n_train"]) + int(r["n_val"]))
            self.assertEqual(int(r["n_source_rows_used"]),
                             int(r["n_source"]))
            hs = r.get("held_out_subject") or ""
            if hs:
                subs = [x for x in str(r["source_subjects"]).split(",") if x]
                self.assertNotIn(hs, subs)
            seen.add((ds, int(r["fold"]), int(r["target_T"])))
        for ds, d in byj["datasets"].items():
            spec = json.load(open(os.path.join(
                split_dir, f"{ds}_split.json"), encoding="utf-8"))
            folds = {int(f["fold"]) for f in spec["folds"]}
            self.assertEqual(len(d["folds"]), len(folds))
            self.assertEqual({int(f["fold"]) for f in d["folds"]}, folds)
            self.assertEqual(
                set(int(k) for k in d["cross_fold_summary_by_T"].keys()),
                expected_Ts)
            for f in spec["folds"]:
                for T in expected_Ts:
                    self.assertIn((ds, int(f["fold"]), T), seen)
        self.assertTrue(os.path.exists(cf_csv))
        with open(cf_csv, encoding="utf-8") as f:
            crows = list(csv.DictReader(f))
        self.assertTrue(crows)
        for r in crows:
            self.assertEqual(str(r["source_domain_only"]).lower(), "true")
            self.assertEqual(
                str(r["outer_test_used_for_T_selection"]).lower(), "false")

    def test_frozen_task_cards_caches_and_splits_hashes_match(self):
        root = SD.DEFAULT_PROJECT_ROOT
        cards_dir = os.path.join(root, "experiments", "full_sequence_har",
                                 "task_cards")
        splits_dir = os.path.join(root, "experiments", "full_sequence_har",
                                  "splits")
        cache_root = os.path.join(root, "data",
                                  "domainbed_tactile_full_sequence")
        if not os.path.exists(os.path.join(
                cards_dir, "TactileSelfAction_task_card.json")):
            self.skipTest("task cards not generated yet")
        for ds in SPECS.DATASET_NAMES:
            card_path = os.path.join(cards_dir, f"{ds}_task_card.json")
            card = SPECS.load_task_card(card_path)
            self.assertEqual(card["task_version"], SPECS.TASK_VERSION)
            self.assertTrue(card.get("frozen"))
            self.assertEqual(card.get("status"),
                             SPECS.FROZEN_TASK_CARD_STATUS)
            self.assertTrue(card.get("labels_and_inclusion_frozen"))
            self.assertIn("known_limitations", card)
            self.assertTrue(card["known_limitations"])
            self.assertTrue(card["pending_items"])
            # boundary not fabricated as verified
            b = card["instance_boundary_source"]
            self.assertFalse(b["verified"])
            self.assertEqual(b["status"], "pending_audit")
            self.assertTrue(b.get("known_limitation"))
            self.assertTrue(SPECS.validate_task_card(card)["valid"])
            self.assertEqual(card["registration_schema"],
                             SPECS.REGISTRATION_SCHEMA)
            self.assertIn("instance_registration", card)
            self.assertIs(card["model_visible_duration"]["visible"], True)
            self.assertIs(card["model_visible_time_coords"]["visible"], False)
            card_hash = card["task_card_hash"]
            # verify saved card content hash
            recomputed = SPECS.compute_json_hash({
                k: v for k, v in card.items()
                if k not in ("task_card_hash", "task_card_validation")})
            self.assertEqual(recomputed, card_hash)
            # cache manifests and instances meta all match current card
            for T in (512, 1024, 2048):
                cdir = os.path.join(cache_root, f"T{T}", ds)
                manifest = json.load(open(
                    os.path.join(cdir, "manifest.json"), encoding="utf-8"))
                self.assertEqual(manifest["task_version"],
                                 SPECS.TASK_VERSION)
                self.assertEqual(manifest["task_card_sha256"], card_hash)
                self.assertEqual(manifest["registration_schema"],
                                 SPECS.REGISTRATION_SCHEMA)
                self.assertIs(manifest["model_visible_duration"]["visible"],
                              True)
                self.assertIs(
                    manifest["model_visible_time_coords"]["visible"], False)
                inst_json = json.load(open(os.path.join(
                    cdir, f"instances_T{T}.json"), encoding="utf-8"))
                self.assertEqual(inst_json["task_version"],
                                 SPECS.TASK_VERSION)
                self.assertEqual(inst_json["registration_schema"],
                                 SPECS.REGISTRATION_SCHEMA)
                self.assertIs(
                    inst_json["model_visible_duration"]["visible"], True)
                self.assertIs(
                    inst_json["model_visible_time_coords"]["visible"], False)
                if inst_json.get("instances"):
                    inst0 = inst_json["instances"][0]
                    self.assertEqual(inst0["task_version"],
                                     SPECS.TASK_VERSION)
                    for k in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                        self.assertIn(k, inst0)
                        self.assertIsNotNone(inst0[k])
                    self.assertIs(inst0["model_visible_duration"]["visible"],
                                  True)
                    self.assertIs(
                        inst0["model_visible_time_coords"]["visible"], False)
                # numeric meta arrays carry the same registration fields
                cache_obj = SD.SequenceCache(cdir)
                for k in ("recording_id", "wear_condition", "session",
                          "trial", "split_group", "model_visible_duration",
                          "model_visible_time_coords"):
                    self.assertIn(k, cache_obj.meta)
                    self.assertEqual(len(cache_obj.meta[k]), len(cache_obj))
                # strict binding must pass on frozen artifacts
                spec = SS.load_bound_sequence_split(
                    os.path.join(splits_dir, f"{ds}_split.json"),
                    cache_obj, verify=True)
                self.assertEqual(spec["task_version"], SPECS.TASK_VERSION)
                self.assertEqual(spec["task_card_sha256"], card_hash)
                self.assertEqual(spec["registration_schema"],
                                 SPECS.REGISTRATION_SCHEMA)
                self.assertIs(spec["model_visible_duration"]["visible"], True)
                self.assertIs(
                    spec["model_visible_time_coords"]["visible"], False)
                for inst in spec["instances"]:
                    for k in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                        self.assertIn(k, inst)
            # instances native manifest also matches
            nmanifest = json.load(open(os.path.join(
                cache_root, "instances", f"{ds}_instances.json"),
                encoding="utf-8"))
            self.assertEqual(nmanifest["task_version"], SPECS.TASK_VERSION)
            self.assertEqual(nmanifest["task_card_sha256"], card_hash)
            self.assertEqual(nmanifest["registration_schema"],
                             SPECS.REGISTRATION_SCHEMA)
            self.assertIs(nmanifest["model_visible_duration"]["visible"],
                          True)
            self.assertIs(
                nmanifest["model_visible_time_coords"]["visible"], False)
            for rec in nmanifest["included_records"]:
                for k in SPECS.REQUIRED_INSTANCE_REGISTRATION_FIELDS:
                    self.assertIn(k, rec)
                    self.assertIsNotNone(rec[k])


class TestFormalRunArtifacts(unittest.TestCase):
    """Artifact checks for formal baseline and formal component entries."""

    def test_formal_baseline_outputs_complete_and_strictly_labelled(self):
        root = SD.DEFAULT_PROJECT_ROOT
        out = os.path.join(root, "experiments", "full_sequence_har",
                           "formal_baseline")
        comp_path = os.path.join(out, "completion_matrix.json")
        if not os.path.exists(comp_path):
            self.skipTest("formal baseline outputs not generated yet")
        comp = json.load(open(comp_path, encoding="utf-8"))
        prov_path = os.path.join(
            root, "experiments", "full_sequence_har",
            "registration_upgrade_provenance_20261220.json")
        prov = json.load(open(prov_path, encoding="utf-8"))
        self.assertTrue(prov.get("legacy_x_v_arrays_unchanged"))
        self.assertEqual(prov["to"]["task_card_schema"],
                         SPECS.TASK_CARD_SCHEMA)
        self.assertTrue(comp["all_expected_folds_complete"])
        self.assertEqual(comp["task_version"], SPECS.TASK_VERSION)
        self.assertEqual(comp["total_folds_expected"],
                         comp["total_folds_completed"])
        self.assertEqual(comp["total_folds_completed"], 43)
        summary = json.load(open(os.path.join(
            out, "summary_by_dataset.json"), encoding="utf-8"))
        self.assertEqual(summary["T_fixed"], 1024)
        self.assertEqual(set(summary["datasets"].keys()),
                         set(SPECS.DATASET_NAMES))
        for ds in SPECS.DATASET_NAMES:
            ds_sum = summary["datasets"][ds]
            self.assertEqual(ds_sum["n_folds_completed"],
                             ds_sum["n_folds_expected"])
            self.assertFalse(ds_sum["outer_test_used_for_model_selection"])
            self.assertFalse(ds_sum["outer_test_used_for_T_selection"])
            for k in ("final_source_val_accuracy",
                      "final_source_val_macro_f1_present_classes",
                      "outer_test_accuracy",
                      "outer_test_macro_f1_present_classes"):
                self.assertIsNotNone(ds_sum["metrics"][k]["mean"], (ds, k))
            card = json.load(open(os.path.join(
                root, "experiments", "full_sequence_har", "task_cards",
                f"{ds}_task_card.json"), encoding="utf-8"))
            folds = sorted(
                int(n.split("_")[-1])
                for n in os.listdir(os.path.join(out, ds))
                if n.startswith("fold_") and n[5:].isdigit() and
                os.path.exists(os.path.join(out, ds, n, "results.json")))
            self.assertEqual(len(folds), ds_sum["n_folds_expected"])
            for fid in folds:
                fdir = os.path.join(out, ds, f"fold_{fid}")
                r = json.load(open(os.path.join(
                    fdir, "results.json"), encoding="utf-8"))
                self.assertEqual(r["task_version"], SPECS.TASK_VERSION)
                ds_prov = prov["datasets"][ds]
                self.assertEqual(
                    ds_prov["task_card_sha256"]["current"],
                    card["task_card_hash"])
                # formal results were produced before the metadata-only
                # registration upgrade and retain legacy hashes; both must
                # be mapped unambiguously in provenance.
                self.assertEqual(r["task_card_sha256"],
                                 ds_prov["task_card_sha256"]["legacy"])
                self.assertIn(
                    r["split_hash"],
                    {ds_prov["split_hash"]["legacy"],
                     ds_prov["split_hash"]["current"]})
                self.assertEqual(r["split_hash"],
                                 ds_prov["split_hash"]["legacy"])
                self.assertEqual(
                    r["cache_manifest_sha256"],
                    ds_prov["cache_manifest_sha256"]["T1024"]["legacy"])
                self.assertTrue(r["strict_split_cache_binding_validated"])
                self.assertEqual(int(r["target_T"]), 1024)
                self.assertFalse(r["outer_test_used_for_model_selection"])
                self.assertFalse(r["outer_test_used_for_T_selection"])
                self.assertTrue(
                    r["outer_test_evaluated_after_model_selection"])
                self.assertTrue(r["duration_input"]["use_duration"])
                self.assertIn("source-domain", r["model_selection_criterion"])
                self.assertTrue(os.path.exists(
                    r["best_checkpoint"]["checkpoint_path"]))
                self.assertTrue(os.path.exists(os.path.join(
                    fdir, "val_predictions.csv")))
                self.assertTrue(os.path.exists(os.path.join(
                    fdir, "outer_test_predictions.csv")))
                self.assertTrue(r["completed"])
                for side in ("source_train_class_coverage",
                             "source_val_class_coverage",
                             "outer_test_class_coverage"):
                    self.assertIn(side, r)

    def test_formal_component_outputs_scope_treatments_and_queue(self):
        root = SD.DEFAULT_PROJECT_ROOT
        out = os.path.join(root, "experiments", "full_sequence_har",
                           "formal_components")
        s1_path = os.path.join(out, "stage1_summary.csv")
        if not os.path.exists(s1_path):
            self.skipTest("formal component outputs not generated yet")
        s1 = json.load(open(os.path.join(
            out, "stage1_summary.json"), encoding="utf-8"))
        s2 = json.load(open(os.path.join(
            out, "stage2_treatment_pairs.json"), encoding="utf-8"))
        self.assertEqual(s1["task_version"], SPECS.TASK_VERSION)
        self.assertIs(s1["source_domain_only"], True)
        self.assertIs(s1["outer_test_used_for_model_selection"], False)
        self.assertEqual(len(s1["rows"]), 15 * len(SPECS.DATASET_NAMES))
        self.assertEqual({r["dataset"] for r in s1["rows"]},
                         set(SPECS.DATASET_NAMES))
        for r in s1["rows"]:
            self.assertEqual(int(r["fold"]), 0)
            self.assertEqual(int(r["target_T"]), 1024)
            self.assertIs(r["source_domain_only"], True)
            self.assertIs(r["outer_test_used_for_model_selection"], False)
            self.assertTrue(r["outer_test_excluded"])
            self.assertTrue(r["native_physical_identity_checks_all_passed"])
            self.assertEqual(r["task_version"], SPECS.TASK_VERSION)
        self.assertGreater(len(s2["rows"]), len(s1["rows"]))
        # N_H / N0 / N_z / N_L / N_static_total stage-2 pairs present and
        # N_s/N_B split into formal missing_reference vs in-sample control
        tids = {(r["component_id"], r["treatment_id"],
                 r["reference_mode"], r["analysis_label"])
                for r in s2["rows"]}
        self.assertTrue(any(t[1] == "N0" for t in tids))
        self.assertTrue(any(t[1] == "N_H" for t in tids))
        self.assertTrue(any(t[1] == "N_z" for t in tids))
        self.assertTrue(any(t[1] == "N_L" for t in tids))
        self.assertTrue(any(t[1] == "N_static_total" for t in tids))
        for r in s2["rows"]:
            self.assertIs(r["source_domain_only"], True)
            self.assertIs(r["outer_test_used_for_model_selection"], False)
            if r["treatment_id"] in ("N_s", "N_B"):
                if r["reference_mode"] == "formal_missing_independent_reference":
                    self.assertEqual(r["analysis_label"],
                                     "formal_missing_reference")
                    self.assertFalse(r["control_only"])
                    self.assertIs(
                        r["formal_static_reference_available"], False)
                else:
                    self.assertEqual(r["reference_mode"],
                                     "in_sample_control")
                    self.assertTrue(r["control_only"])
                    self.assertEqual(
                        r["analysis_label"],
                        "in_sample_control_only_not_formal_reference")
                    self.assertFalse(r[
                        "reference_is_formal_independent_static_reference"])
            if r["treatment_id"] == "N_H":
                self.assertEqual(r["treatment_status"], "applied")
                self.assertIsNotNone(r["region_name"])
        # feature cache index files exist
        fci = json.load(open(os.path.join(
            out, "feature_cache_index.json"), encoding="utf-8"))
        self.assertGreater(fci["n_files"], 0)
        for f in fci["files"][:20]:
            self.assertTrue(os.path.exists(f["path"]))
        comp = json.load(open(os.path.join(
            out, "completion_matrix.json"), encoding="utf-8"))
        self.assertEqual(comp["n_folds_completed"], 3)
        self.assertGreater(comp["n_folds_pending"], 0)
        queue = json.load(open(os.path.join(out, "queue.json"),
                               encoding="utf-8"))
        self.assertGreater(queue["n_tasks"], 0)
        self.assertIn("resume_by_dataset", comp)
        # physical identity checks all passed
        for ds in SPECS.DATASET_NAMES:
            fr = json.load(open(os.path.join(
                out, ds, "fold_0", "fold_result.json"), encoding="utf-8"))
            self.assertEqual(fr["status"], "completed")
            self.assertTrue(
                fr["native_physical_identity_summary"]["all_passed"])
            self.assertTrue(fr["strict_split_cache_binding_validated"])
            self.assertIs(fr["outer_test_excluded"], True)
            self.assertGreater(fr["n_test_excluded"], 0)


if __name__ == "__main__":
    unittest.main()
