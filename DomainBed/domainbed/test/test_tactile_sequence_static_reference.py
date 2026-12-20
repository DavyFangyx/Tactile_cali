"""Tests for complete-sequence static reference extraction and checked mapping."""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from domainbed import tactile_sequence_data as SD
from domainbed import tactile_sequence_specs as SPECS
from domainbed import tactile_sequence_static_reference as SR


def _thresholds(v=2.0, a=50.0, lr=1.0, cop=1.0):
    return {
        "v_rms_rel_cell_per_s": float(v),
        "a_rms_rel_cell_per_s2": float(a),
        "lr_asym_rate_max_per_s": float(lr),
        "cop_speed_max_diag_per_s": float(cop),
    }


def _selection():
    return {
        "scheme": "middle",
        "candidate_duration_sec": 1.0,
        "pre_check_sec": 0.25,
        "post_check_sec": 0.25,
        "step_sec": 0.25,
        "min_valid_fraction": 0.95,
        "require_positive_s": True,
        "require_all_cells_valid": False,
        "scoring": {
            "name": "minimax_normalized_threshold_ratio",
            "formula": "score = max(m_i / threshold_i)",
            "tie_break": "ascending (score, frame_start, frame_end, dataset, "
                         "recording_id, instance_id)",
        },
    }


def _coords_2x4x4():
    yy, xx = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4),
                         indexing="ij")
    c = np.stack([xx, yy], axis=-1)
    return np.stack([c, c], axis=0).astype(np.float64)


def _coords_2x4x12():
    yy, xx = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 12),
                         indexing="ij")
    c = np.stack([xx, yy], axis=-1)
    return np.stack([c, c], axis=0).astype(np.float64)


def _metrics(**overrides):
    m = {
        "s": 100.0,
        "seg_valid_fraction": 1.0,
        "check_valid_fraction": 1.0,
        "all_cells_valid_J": True,
        "v_rms_rel_cell_per_s": 1.0,
        "a_rms_rel_cell_per_s2": 20.0,
        "lr_asym_rate_max_per_s": 0.5,
        "cop_speed_max_diag_per_s": 0.5,
        "frame_start": 0,
        "frame_end": 30,
        "dataset": "Synthetic",
        "recording_id": "recA",
        "instance_id": "recA",
    }
    m.update(overrides)
    return m


def _static_field(T=45, value=2.0, shape=(2, 4, 4)):
    F = np.full((T,) + shape, value, dtype=np.float64)
    V = np.ones(F.shape, dtype=bool)
    return F, V


def _deps(task_hash="task_hash_abc", dataset="TactileSelfAction"):
    return {
        "dependency_schema_version": SR.DEPENDENCY_SCHEMA_VERSION,
        "task_version": SPECS.TASK_VERSION,
        "task_id": "synthetic.task",
        "task_card_path": "/tmp/synthetic_card.json",
        "task_card_sha256": task_hash,
        "task_card_file_sha256": "card_file_sha",
        "instances_manifest_path": "/tmp/synthetic_instances.json",
        "instances_manifest_file_sha256": "inst_manifest_file_sha",
        "instances_manifest_internal_sha256": "inst_manifest_internal_sha",
        "n_instance_rows": 2,
        "instance_row_ids_sha256": "ids_sha",
        "instance_rows_identity_sha256": "identity_sha",
    }


def _inst_row(instance_id, subject, wear=None, native_start=0.0,
              duration=10.0, hz=30.0):
    return {
        "instance_id": instance_id,
        "dataset": "TactileSelfAction",
        "subject": subject,
        "wear_condition": wear,
        "class_name": "test",
        "class_key": "01",
        "class_index": 0,
        "split_group": instance_id,
        "condition": {"subject": subject, "date": wear},
        "native_hz": hz,
        "native_start": native_start,
        "native_last_timestamp": native_start +
        max(0.0, duration - 1.0 / hz),
        "N_native": int(round(duration * hz)),
        "duration_support_sec": duration,
    }


def _ref(ref_id, subject, wear, recording_id, protocol, analysis_role,
         formal=False, valid=True, recording_disjoint=False,
         native_time_start_s=0.0, native_time_end_s=1.0, s=100.0):
    B = np.ones((2, 4, 4), dtype=np.float32) * max(0.1, s / 32.0)
    meta = {
        "reference_id": ref_id,
        "dataset": "TactileSelfReferenceTest",
        "subject": subject,
        "wear_condition": wear,
        "recording_id": recording_id,
        "instance_id": recording_id,
        "reference_protocol": protocol,
        "dataset_scope": "synthetic_scope",
        "analysis_role": analysis_role,
        "formal_independent_reference_eligible": bool(formal),
        "is_formal_independent_static_reference": bool(formal),
        "independent_of_instance": False if protocol ==
        SR.REFERENCE_PROTOCOL_IN_SAMPLE else True,
        "status": "selected",
        "frame_start": 0,
        "frame_end": 30,
        "hz": 30.0,
        "native_time_start_s": native_time_start_s,
        "native_time_end_s": native_time_end_s,
        "s": s,
        "semantic_caveat": None,
    }
    rec = SR.build_reference_object(B, np.ones((2, 4, 4), dtype=bool),
                                    metadata=meta)
    rec["valid"] = bool(valid)
    if not valid:
        rec["status"] = "missing_reference"
        rec["missing_reason"] = "synthetic_invalid"
    return rec


class TestFrozenConfigAndCriteria(unittest.TestCase):
    def test_frozen_middle_config_exact_thresholds_and_provenance(self):
        cfg = SR.load_config()
        self.assertEqual(cfg["selection"]["scheme"], "middle")
        self.assertEqual(cfg["selection"]["candidate_duration_sec"], 1.0)
        self.assertEqual(cfg["selection"]["pre_check_sec"], 0.25)
        self.assertEqual(cfg["selection"]["post_check_sec"], 0.25)
        self.assertEqual(cfg["selection"]["step_sec"], 0.25)
        self.assertEqual(cfg["selection"]["min_valid_fraction"], 0.95)
        self.assertIs(cfg["selection"]["require_positive_s"], True)
        self.assertIs(cfg["selection"]["require_all_cells_valid"], False)
        exp = {
            "TactileSelfAction": (1.97, 74.0, 1.5419, 1.7233),
            "TactileUnderPressureAction": (6.55, 770.2, 4.3423, 8.101),
            "TactileMovePortAction": (1.55, 159.5, 0.2712, 0.1193),
        }
        for ds, (v, a, lr, cop) in exp.items():
            th = cfg["selection"]["thresholds"][ds]
            self.assertEqual(th["v_rms_rel_cell_per_s"], v)
            self.assertEqual(th["a_rms_rel_cell_per_s2"], a)
            self.assertEqual(th["lr_asym_rate_max_per_s"], lr)
            self.assertEqual(th["cop_speed_max_diag_per_s"], cop)
        chk = SR.verify_config_thresholds_against_source(
            cfg, SR.DEFAULT_PROJECT_ROOT)
        self.assertTrue(chk["checked"])
        self.assertTrue(chk["exact_values_matched"])
        scoring = cfg["selection"]["scoring"]
        self.assertEqual(scoring["name"], "minimax_normalized_threshold_ratio")
        self.assertIn("minimax", scoring["formula"].lower())
        self.assertIn("tie_break", scoring["tie_break"].lower())
        self.assertIn("frame_start", scoring["tie_break"])

    def test_all_four_middle_conditions_required(self):
        th = _thresholds()
        m = _metrics()
        ok = SR.score_candidate(m, th, 0.95)
        self.assertTrue(ok["pass_all"])
        self.assertAlmostEqual(ok["score"], 0.5)  # max(1/2,20/50,.5/1,.5/1)

        # any single stability/spatial metric above its threshold rejects
        for key, bad_val, pass_key in [
            ("v_rms_rel_cell_per_s", 2.01, "pass_v_rms"),
            ("a_rms_rel_cell_per_s2", 50.1, "pass_a_rms"),
            ("lr_asym_rate_max_per_s", 1.01, "pass_lr_asym"),
            ("cop_speed_max_diag_per_s", 1.01, "pass_cop_speed"),
        ]:
            r = SR.score_candidate(_metrics(**{key: bad_val}), th, 0.95)
            self.assertFalse(r["pass_all"], key)
            self.assertFalse(r[pass_key], key)
            self.assertTrue(any(key in x for x in r["failure_reasons"]))
            self.assertGreater(r["score"], 1.0)

        # validity / positive s failures also reject
        r = SR.score_candidate(_metrics(seg_valid_fraction=0.9499), th, 0.95)
        self.assertFalse(r["pass_all"])
        r = SR.score_candidate(_metrics(check_valid_fraction=0.9499), th, 0.95)
        self.assertFalse(r["pass_all"])
        r = SR.score_candidate(_metrics(s=0.0), th, 0.95)
        self.assertFalse(r["pass_all"])
        r = SR.score_candidate(_metrics(v_rms_rel_cell_per_s=float("nan")),
                               th, 0.95)
        self.assertFalse(r["pass_all"])

    def test_metric_definitions_exact_simple_field(self):
        hz = 30.0
        F, V = _static_field(T=45, value=2.0)
        coords = _coords_2x4x4()
        spans = SR.foot_spans_from_coords(coords)
        # constant field -> zero velocity/acceleration/asymmetry/COP speed
        m = SR.compute_candidate_metrics(
            F, V, hz, coords, spans, 0, 30, 0, 38)
        self.assertAlmostEqual(m["s"], 2.0 * 32)
        self.assertAlmostEqual(m["v_rms_rel_cell_per_s"], 0.0)
        self.assertAlmostEqual(m["a_rms_rel_cell_per_s2"], 0.0)
        self.assertAlmostEqual(m["lr_asym_rate_max_per_s"], 0.0)
        self.assertAlmostEqual(m["cop_speed_max_diag_per_s"], 0.0)
        self.assertTrue(m["all_cells_valid_J"])
        m2 = SR.compute_candidate_metrics(
            F, V, hz, coords, spans, 0, 15, 0, 20)
        self.assertAlmostEqual(m2["seg_valid_fraction"], 1.0)

    def test_spatial_guard_rejects_low_total_change_high_asymmetry_or_cop(self):
        # Whole-field RMS metrics below threshold, but spatial redistribution
        # guards exceed threshold -> must reject (no total-only shortcut).
        th = _thresholds(v=5.0, a=500.0, lr=1.0, cop=1.0)
        m = _metrics(v_rms_rel_cell_per_s=1.5, a_rms_rel_cell_per_s2=50.0,
                     lr_asym_rate_max_per_s=1.5, cop_speed_max_diag_per_s=0.2)
        r = SR.score_candidate(m, th, 0.95)
        self.assertFalse(r["pass_all"])
        self.assertTrue(r["pass_v_rms"] and r["pass_a_rms"])
        self.assertFalse(r["pass_lr_asym"])
        m2 = _metrics(v_rms_rel_cell_per_s=1.5, a_rms_rel_cell_per_s2=50.0,
                      lr_asym_rate_max_per_s=0.2, cop_speed_max_diag_per_s=1.5)
        r2 = SR.score_candidate(m2, th, 0.95)
        self.assertFalse(r2["pass_all"])
        self.assertTrue(r2["pass_v_rms"] and r2["pass_a_rms"])
        self.assertFalse(r2["pass_cop_speed"])
        # End-to-end synthetic time series: constant total load, slow-left-
        # right redistribution -> whole-field v/a below custom thresholds but
        # lr_asym_rate above spatial guard rejects all candidates.
        hz = 30.0
        T = 60
        coords = _coords_2x4x4()
        spans = SR.foot_spans_from_coords(coords)
        F = np.zeros((T, 2, 4, 4), dtype=np.float64)
        eps_per_s = 3.0
        for t in range(T):
            frac = eps_per_s * (t / hz) * 0.5
            F[t, 0] = 1.0 + frac
            F[t, 1] = 1.0 - frac
        V = np.ones_like(F, dtype=bool)
        selection = _selection()
        conf_th = _thresholds(v=3.0, a=100.0, lr=1.0, cop=10.0)
        scan = SR.scan_recording(F, V, hz, coords, spans, conf_th,
                                 selection, meta={"dataset": "Synthetic"})
        self.assertEqual(scan["n_qualifying"], 0)
        self.assertEqual(scan["status"], "missing_reference")
        # Confirm there exists a candidate whose v/a pass but spatial guard
        # fails (so rejection is due to the spatial guard, not v/a).
        found = False
        for r in scan["candidates"]:
            if r["pass_v_rms"] and r["pass_a_rms"] and not r["pass_lr_asym"]:
                found = True
                break
        self.assertTrue(found)

    def test_selection_score_and_tie_break_deterministic(self):
        rows = [
            dict(_metrics(score=0.5, frame_start=100, frame_end=130,
                          recording_id="recB"), pass_all=True,
                 dataset="Synthetic", instance_id="recB"),
            dict(_metrics(score=0.5, frame_start=50, frame_end=80,
                          recording_id="recA"), pass_all=True,
                 dataset="Synthetic", instance_id="recA"),
            dict(_metrics(score=0.5, frame_start=50, frame_end=80,
                          recording_id="recB"), pass_all=True,
                 dataset="Synthetic", instance_id="recB"),
            dict(_metrics(score=0.8, frame_start=0, frame_end=30,
                          recording_id="recA"), pass_all=True,
                 dataset="Synthetic", instance_id="recA"),
        ]
        # same score, earlier frame_start wins; same frame_start -> lexical
        # dataset/recording_id/instance_id wins; score dominates all.
        for order in (rows, list(reversed(rows))):
            best = SR.select_best_candidate(order)
            self.assertEqual(best["frame_start"], 50)
            self.assertEqual(best["recording_id"], "recA")
            self.assertEqual(best["instance_id"], "recA")
        # repeat scan on identical constant field -> same result every run
        F, V = _static_field()
        coords = _coords_2x4x4()
        spans = SR.foot_spans_from_coords(coords)
        th = _thresholds()
        sel = _selection()
        s1 = SR.scan_recording(F, V, 30.0, coords, spans, th, sel,
                               meta={"dataset": "Synthetic"})
        s2 = SR.scan_recording(F, V, 30.0, coords, spans, th, sel,
                               meta={"dataset": "Synthetic"})
        self.assertEqual(s1["best_candidate"]["frame_start"],
                         s2["best_candidate"]["frame_start"])
        self.assertEqual(s1["best_candidate"]["frame_start"], 0)
        self.assertEqual(s1["n_qualifying"], len(s1["candidates"]))
        # exact tie at same score/frame across two recordings picks lexical
        tied = [
            dict(_metrics(score=0.5, frame_start=30, frame_end=60,
                          recording_id="recZ"), pass_all=True,
                 dataset="Synthetic", instance_id="recZ"),
            dict(_metrics(score=0.5, frame_start=30, frame_end=60,
                          recording_id="recA"), pass_all=True,
                 dataset="Synthetic", instance_id="recA"),
        ]
        self.assertEqual(SR.select_best_candidate(tied)["recording_id"],
                         "recA")
        self.assertEqual(SR.select_best_candidate(list(reversed(tied)))[
            "recording_id"], "recA")

    def test_missing_reference_no_permissive_or_borrowing(self):
        # No qualifying candidate under middle thresholds -> missing_reference,
        # even if a looser threshold could pass; selector never has hidden
        # thresholds/fallback.
        hz = 30.0
        T = 60
        coords = _coords_2x4x4()
        spans = SR.foot_spans_from_coords(coords)
        rng = np.random.RandomState(4)
        F = (rng.rand(T, 2, 4, 4) * 100.0).astype(np.float64)
        V = np.ones_like(F, dtype=bool)
        th = _thresholds(v=0.001, a=0.001, lr=0.001, cop=0.001)
        scan = SR.scan_recording(F, V, hz, coords, spans, th, _selection(),
                                 meta={"dataset": "Synthetic"})
        self.assertEqual(scan["status"], "missing_reference")
        self.assertIsNone(scan["best_candidate"])
        self.assertIn("no_qualifying_candidate", scan["missing_reason"])
        # Source candidate below a relaxed threshold does not leak in: only
        # the supplied thresholds were used; no loose/permissive keys exist.
        cfg = SR.load_config()
        self.assertEqual(set(cfg["selection"]["thresholds"]["TactileSelfAction"]),
                         set(SR.REQUIRED_THRESHOLD_KEYS))
        # Binding: S2 has no reference and must stay missing, never borrow S1.
        deps = _deps()
        rows = [_inst_row("inst:S1", "S1", "d1"),
                _inst_row("inst:S2", "S2", "d1")]
        ref = _ref("ref_S1", "S1", "d1", "recSrc", SR.REFERENCE_PROTOCOL_IN_SAMPLE,
                   "in_sample_control")
        mp = SR.build_checked_reference_mapping([ref], rows, "TactileSelfAction",
                                                deps)
        by_id = {r["instance_id"]: r for r in mp["rows"]}
        self.assertTrue(by_id["inst:S1"]["mapped"])
        self.assertEqual(by_id["inst:S2"]["status"], "missing_reference")
        self.assertIsNone(by_id["inst:S2"]["reference_id"])
        self.assertEqual(by_id["inst:S2"]["missing_reason"],
                         "no_reference_for_subject")
        self.assertFalse(by_id["inst:S2"]["usable_for_formal_n_s_n_b"])
        ref_res, info = SR.resolve_checked_mapping_row(
            mp, [ref], "inst:S2", usage="in_sample_control")
        self.assertIsNone(ref_res)
        self.assertFalse(info["usable"])


class TestSelfLoaderStrictGapMask(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="seq_ref_test_")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_self(self, gap_rows=None):
        d = os.path.join(self.root, "data", "selfcollected",
                         "tactile_canonical_v31", "20260101", "S5", "S5011")
        os.makedirs(d, exist_ok=True)
        n_rows = 120
        for side in ("left", "right"):
            t = np.arange(n_rows, dtype=np.float64) * 0.031 + 1000.0
            rq = np.zeros(n_rows, dtype=np.uint16)
            cv = np.ones((n_rows, 48), dtype=bool)
            x = np.ones((n_rows, 48), dtype=np.float64)
            keep = np.ones(n_rows, dtype=bool)
            if gap_rows:
                keep[gap_rows[0]:gap_rows[1]] = False
            t = t[keep]
            x = x[keep]
            rq = rq[keep]
            cv = cv[keep]
            np.savez(os.path.join(d, side + ".npz"),
                     processed48=x, wall_time_day_s=t,
                     row_quality_flags=rq, cell_valid=cv)
        return {
            "dataset": "TactileSelfAction",
            "instance_id": "TactileSelfAction:S5:20260101:S5011",
            "source_path": os.path.join(d, "left.npz"),
            "subject": "S5",
            "condition": {"date": "20260101", "action": "01"},
        }

    def test_loader_invalidates_long_gap_and_preserves_protocol_mask(self):
        # Drop rows 40..52 -> bracketing timestamp gap ~13*0.031=0.403s > 0.15s
        rec = self._write_self(gap_rows=(40, 52))
        ld = SD.load_native_sequence(rec, self.root)
        V = ld["V"]
        Vp = ld["V_protocol"]
        self.assertEqual(V.shape, Vp.shape)
        self.assertTrue(Vp.all())  # legacy protocol mask preserved/all-valid
        self.assertFalse(V.any() and V.all())
        self.assertGreater(float((~V).mean()), 0.0)
        invalid_frames = ~V.reshape(V.shape[0], -1).any(axis=1)
        self.assertGreater(int(invalid_frames.sum()), 0)
        meta = ld["meta"]
        self.assertAlmostEqual(meta["native_valid_fraction"], float(V.mean()))
        self.assertAlmostEqual(meta["protocol_valid_fraction"], float(Vp.mean()))
        self.assertFalse(meta["native_valid_all"])
        self.assertTrue(meta["protocol_valid_all"])
        self.assertIn("strict_gap_validity", meta)
        self.assertEqual(meta["strict_gap_validity"]["max_interp_gap_sec"],
                         SD.SELF_MAX_INTERP_GAP_SEC)
        # A candidate spanning the >0.15 s gap fails validity on strict mask.
        coords = _coords_2x4x12()
        spans = SR.foot_spans_from_coords(coords)
        # Find grid frame index near the middle gap (~row 40 -> idx 40)
        gap_frame = 40
        hz = 30.0
        L = 30
        pre = 8
        post = 8
        T = V.shape[0]
        s = max(0, gap_frame - L // 2)
        e = min(T, s + L)
        c0, c1 = max(0, s - pre), min(T, e + post)
        m = SR.compute_candidate_metrics(ld["X"], V, hz, coords, spans,
                                         s, e, c0, c1)
        self.assertLess(m["seg_valid_fraction"], 0.95)
        self.assertLess(m["check_valid_fraction"], 0.95)
        m_proto = SR.compute_candidate_metrics(ld["X"], Vp, hz, coords, spans,
                                               s, e, c0, c1)
        self.assertGreaterEqual(m_proto["seg_valid_fraction"], 0.95)
        # Regular (no >0.15 s gap) synthetic session remains all valid.
        rec2 = self._write_self(gap_rows=None)
        ld2 = SD.load_native_sequence(rec2, self.root)
        self.assertTrue(ld2["V"].all())
        self.assertTrue(ld2["meta"]["native_valid_all"])
        np.testing.assert_allclose(ld2["V"].astype(int),
                                   ld2["V_protocol"].astype(int))


class TestCheckedMappingAndLeakRules(unittest.TestCase):
    def test_overlap_marked_in_sample_control_independent_false(self):
        deps = _deps()
        rows = [_inst_row("inst:A01", "S1", "d1", native_start=100.0,
                          duration=10.0)]
        ref = _ref("ref_A01", "S1", "d1", "inst:A01",
                   SR.REFERENCE_PROTOCOL_IN_SAMPLE, "in_sample_control",
                   native_time_start_s=100.0, native_time_end_s=101.0)
        mp = SR.build_checked_reference_mapping([ref], rows, "TactileSelfAction",
                                                deps)
        r = mp["rows"][0]
        self.assertEqual(r["overlap_status"], "overlap")
        self.assertTrue(r["overlap_of_interval"])
        self.assertEqual(r["status"], "mapped_in_sample_control_overlap")
        self.assertEqual(r["reference_protocol_effective"],
                         SR.REFERENCE_PROTOCOL_IN_SAMPLE)
        self.assertIs(r["independent_of_instance"], False)
        self.assertIs(r["usable_for_in_sample_control"], True)
        self.assertIs(r["usable_for_formal_n_s_n_b"], False)
        self.assertIs(r["mapped"], True)
        # Independent protocol overlapping the same instance must never be
        # mapped as independent.
        ref_ind = _ref("ref_ind_overlap", "S1", "d1", "inst:A01",
                       SR.REFERENCE_PROTOCOL_INDEPENDENT_FORMAL,
                       "independent_static_reference", formal=True,
                       native_time_start_s=100.0, native_time_end_s=101.0)
        mp2 = SR.build_checked_reference_mapping([ref_ind], rows,
                                                 "TactileSelfAction", deps)
        r2 = mp2["rows"][0]
        self.assertEqual(r2["status"], "overlap_excluded")
        self.assertIs(r2["mapped"], False)
        self.assertIs(r2["independent_of_instance"], False)
        self.assertIs(r2["usable_for_formal_n_s_n_b"], False)
        self.assertEqual(r2["overlap_status"], "overlap")

    def test_nonoverlap_independent_mapping_subject_wear_binding(self):
        deps = _deps()
        rows = [
            _inst_row("inst:S1_d1", "S1", "d1"),
            _inst_row("inst:S1_d2", "S1", "d2"),
            _inst_row("inst:S2_d1", "S2", "d1"),
        ]
        ref = _ref("ref_idle_S1", "S1", "d1", "excluded_recording_S1",
                   SR.REFERENCE_PROTOCOL_INDEPENDENT_FORMAL,
                   "independent_static_reference", formal=True,
                   recording_disjoint=True,
                   native_time_start_s=0.0, native_time_end_s=1.0)
        mp = SR.build_checked_reference_mapping([ref], rows, "TactileSelfAction",
                                                deps)
        by_id = {r["instance_id"]: r for r in mp["rows"]}
        r = by_id["inst:S1_d1"]
        self.assertEqual(r["status"], "mapped_independent_reference")
        self.assertEqual(r["overlap_status"], "non_overlap_verified")
        self.assertIs(r["independent_of_instance"], True)
        self.assertIs(r["formal_independent_reference_eligible"], True)
        self.assertIs(r["usable_for_formal_n_s_n_b"], True)
        self.assertIs(r["mapped"], True)
        # wrong wear or subject: never broadcast
        for iid, reason in [("inst:S1_d2", "no_reference_matching_wear_condition"),
                            ("inst:S2_d1", "no_reference_for_subject")]:
            rr = by_id[iid]
            self.assertEqual(rr["status"], "missing_reference")
            self.assertIn(reason, rr["missing_reason"])
            self.assertIsNone(rr["reference_id"])
            self.assertIs(rr["mapped"], False)
        # diagnostic independent protocol maps as diagnostic, not formal
        ref_diag = _ref("ref_diag_S1", "S1", "d1", "excluded_idle_S1",
                        SR.REFERENCE_PROTOCOL_INDEPENDENT_DIAGNOSTIC,
                        "diagnostic_independent_recording_fact",
                        formal=False, recording_disjoint=True,
                        native_time_start_s=0.0, native_time_end_s=1.0)
        mp3 = SR.build_checked_reference_mapping([ref_diag], rows,
                                                 "TactileSelfAction", deps)
        r3 = {x["instance_id"]: x for x in mp3["rows"]}["inst:S1_d1"]
        self.assertEqual(
            r3["status"],
            "mapped_diagnostic_independent_recording_semantics_unverified")
        self.assertIs(r3["independent_of_instance"], True)
        self.assertIs(r3["usable_for_formal_n_s_n_b"], False)
        self.assertIs(r3["usable_for_in_sample_control"], False)

    def test_in_sample_nonoverlap_still_same_har_not_independent(self):
        deps = _deps()
        rows = [_inst_row("inst:walk_S1", "S1", "d1")]
        ref = _ref("ref_action01_S1", "S1", "d1", "inst:action01_S1",
                   SR.REFERENCE_PROTOCOL_IN_SAMPLE, "in_sample_control")
        mp = SR.build_checked_reference_mapping([ref], rows, "TactileSelfAction",
                                                deps)
        r = mp["rows"][0]
        self.assertEqual(r["status"], "mapped_in_sample_control_nonoverlap")
        self.assertTrue(r["overlap_verified"])
        self.assertIs(r["overlap_of_interval"], False)
        # protocol/dataset scope: in-sample control remains independent=false
        self.assertIs(r["independent_of_instance"], False)
        self.assertIs(r["formal_independent_reference_eligible"], False)
        self.assertIs(r["usable_for_formal_n_s_n_b"], False)
        self.assertIs(r["usable_for_in_sample_control"], True)

    def test_checked_mapping_dependency_row_order_task_hash_validation(self):
        deps = _deps()
        rows = [_inst_row("inst:A", "S1", "d1"),
                _inst_row("inst:B", "S1", "d1"),
                _inst_row("inst:C", "S2", "d1")]
        ref = _ref("ref_S1", "S1", "d1", "inst:A",
                   SR.REFERENCE_PROTOCOL_IN_SAMPLE, "in_sample_control")
        mp = SR.build_checked_reference_mapping([ref], rows,
                                                "TactileSelfAction", deps)
        SR.validate_checked_reference_mapping(
            mp, references=[ref], current_dependencies=deps,
            instance_rows=rows)
        self.assertTrue(SR.validate_checked_reference_mapping(
            mp, references=[ref]))
        # old window mapping schema/version rejected
        bad = copy.deepcopy(mp)
        bad["schema"] = "legacy_checked_mapping"
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(bad)
        bad = copy.deepcopy(mp)
        bad["mapping_version"] = 3
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(bad)
        # task hash / task version mutation caught
        bad = copy.deepcopy(mp)
        bad["task_card_sha256"] = "tampered"
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(
                bad, references=[ref], current_dependencies=deps,
                instance_rows=rows)
        bad = copy.deepcopy(mp)
        bad["task_version"] = "full_sequence_har.v1"
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(bad)
        # dependency mutation caught
        bad = copy.deepcopy(mp)
        bad["dependencies"]["instances_manifest_file_sha256"] = "changed"
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(
                bad, references=[ref], current_dependencies=deps)
        # row order mutation caught
        bad = copy.deepcopy(mp)
        bad["rows"] = list(reversed(bad["rows"]))
        for i, r in enumerate(bad["rows"]):
            r["row_index"] = i
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(
                bad, references=[ref], current_dependencies=deps,
                instance_rows=rows)
        # row identity field mutation caught
        bad = copy.deepcopy(mp)
        bad["rows"][0]["native_hz"] = 99.0
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(
                bad, references=[ref], instance_rows=rows)
        # references signature mismatch caught
        other_ref = _ref("ref_S1", "S1", "d1", "inst:A",
                         SR.REFERENCE_PROTOCOL_IN_SAMPLE,
                         "in_sample_control", s=200.0)
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(mp, references=[other_ref])
        # unmapped row without missing reason rejected
        bad = copy.deepcopy(mp)
        bad["rows"][2]["missing_reason"] = None
        bad["rows"][2]["reason"] = None
        bad["rows"][2]["status"] = "missing_reference"
        with self.assertRaises(ValueError):
            SR.validate_checked_reference_mapping(bad)

    def test_target_reference_leak_rules(self):
        target_ref = _ref("ref_S1", "S1", "d1", "rec_A",
                          SR.REFERENCE_PROTOCOL_INDEPENDENT_FORMAL,
                          "independent_static_reference", formal=True)
        in_sample_ref = _ref("ref_ins", "S1", "d1", "rec_A",
                             SR.REFERENCE_PROTOCOL_IN_SAMPLE,
                             "in_sample_control")
        # Direct LOSO provides no target-subject independent reference.
        meta = SR.reference_setting_metadata(
            target_ref, test_subject="S1", test_wear_condition="d1",
            protocol_setting=SR.SETTING_DIRECT_LOSO)
        self.assertEqual(meta["setting"], SR.SETTING_DIRECT_LOSO)
        self.assertIs(meta["target_reference_allowed"], False)
        self.assertIs(meta["usable_as_input_parameter"], False)
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                target_ref, test_subject="S1", test_wear_condition="d1",
                purpose="formal_independent",
                protocol_setting=SR.SETTING_DIRECT_LOSO)
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                target_ref, test_subject="S1", purpose="training",
                protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)
        # Target reference may only be used for explicit separate input/
        # formal setting, never training/encoder/selection; in-sample control
        # never counts as formal independent reference.
        meta2 = SR.reference_setting_metadata(
            target_ref, test_subject="S1", test_wear_condition="d1",
            protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)
        self.assertEqual(meta2["setting"], SR.SETTING_WITH_TARGET_REFERENCE)
        self.assertIs(meta2["formal_independent_usable"], True)
        self.assertTrue(SR.validate_no_target_reference_leak(
            target_ref, test_subject="S1", test_wear_condition="d1",
            purpose="formal_independent",
            protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE))
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                in_sample_ref, test_subject="S1", test_wear_condition="d1",
                purpose="formal_independent",
                protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)
        # wear mismatch / broadcast rejected
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                target_ref, test_subject="S1", test_wear_condition="d2",
                purpose="formal_independent",
                protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                target_ref, test_subject="S2", test_wear_condition="d1",
                purpose="formal_independent",
                protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)
        for p in ("training", "encoder", "selection"):
            with self.assertRaises(ValueError):
                SR.validate_no_target_reference_leak(
                    target_ref, test_subject="S1", purpose=p,
                    protocol_setting=SR.SETTING_WITH_TARGET_REFERENCE)


class TestReferenceRecordAndBundle(unittest.TestCase):
    def test_selected_record_b_s_bundle_and_scopes(self):
        coords = _coords_2x4x4()
        spans = SR.foot_spans_from_coords(coords)
        cfg = SR.load_config()
        th = _thresholds()
        F, V = _static_field(T=60, value=3.0)
        scan = SR.scan_recording(
            F, V, 30.0, coords, spans, th, _selection(),
            meta={"dataset": "Synthetic", "subject": "S1",
                  "wear_condition": "d1", "recording_id": "rec1",
                  "instance_id": "rec1", "native_hz": 30.0,
                  "native_start": 0.0, "native_last_timestamp": 59 / 30.0,
                  "duration_support_sec": 2.0, "N_native": 60,
                  "layout": [2, 4, 4], "field_unit": "unit",
                  "is_task_instance": True, "task_version": SPECS.TASK_VERSION,
                  "task_card_sha256": "hash", "source_group": "synthetic"})
        self.assertEqual(scan["status"], "selected")
        sel = dict(scan["best_candidate"])
        sel["n_candidates_recording"] = scan["n_candidates"]
        sel["n_qualifying_candidates_recording"] = scan["n_qualifying"]
        sel["n_qualifying_candidates_group"] = scan["n_qualifying"]
        rmeta = {
            "dataset": "Synthetic", "instance_id": "rec1",
            "recording_id": "rec1", "subject": "S1", "wear_condition": "d1",
            "group_key": "S1|d1", "condition": {"subject": "S1", "date": "d1"},
            "class_name": "stand", "class_key": "01", "class_index": 0,
            "is_task_instance": True, "exclusion_reason": None,
            "source_path": "/tmp/fake.npz", "source_files": [],
            "split_group": "rec1", "task_version": SPECS.TASK_VERSION,
            "task_card_sha256": "hash", "source_group": "synthetic",
            "reference_relation": "task_instance_in_sample",
            "native_hz": 30.0, "native_start": 0.0,
            "native_last_timestamp": 59 / 30.0, "N_native": 60,
            "duration_support_sec": 2.0, "layout": [2, 4, 4],
            "field_unit": "unit", "raw_unit": "unit",
            "area_conversion": "uniform proxy",
            "recording_disjoint_from_har_task_instances": False,
            "strict_gap_mask_used": False, "max_interp_gap_sec": None,
            "semantic_caveat": "synthetic caveat",
        }
        scope_cfg = {
            "reference_protocol": SR.REFERENCE_PROTOCOL_IN_SAMPLE,
            "dataset_scope": "synthetic_in_sample_only",
            "analysis_role": "in_sample_control",
            "independent_of_instance": False,
            "formal_independent_reference_eligible": False,
            "semantic_caveat": "synthetic caveat",
        }
        rec = SR.build_selected_reference_record(
            sel, F, V, rmeta, scope_cfg, th, cfg["selection"], cfg=cfg,
            coords=coords, group_info={"group_key": "S1|d1"},
            cfg_sha256="cfgsha", reference_id="ref:S1:d1")
        self.assertTrue(rec["valid"])
        self.assertEqual(rec["reference_protocol"],
                         SR.REFERENCE_PROTOCOL_IN_SAMPLE)
        self.assertIs(rec["is_formal_independent_static_reference"], False)
        self.assertIs(rec["formal_independent_reference_eligible"], False)
        self.assertEqual(rec["status"], "selected_in_sample_control")
        self.assertAlmostEqual(rec["s"], float(np.sum(rec["B"])))
        self.assertAlmostEqual(rec["s"], 3.0 * 32)
        self.assertEqual(rec["s_left"], 3.0 * 16)
        self.assertEqual(rec["B"].shape, (2, 4, 4))
        self.assertTrue(rec["V_B"].all())
        self.assertEqual(rec["source"]["task_version"], SPECS.TASK_VERSION)
        self.assertEqual(rec["source"]["task_card_sha256"], "hash")
        self.assertIn("selection", rec)
        self.assertIn("metrics", rec["selection"])
        tmp = tempfile.mkdtemp(prefix="seq_ref_bundle_")
        try:
            jp, npzp = SR.save_reference_bundle(
                os.path.join(tmp, "bundle"), [rec],
                schema_extra={"dataset_scope": "synthetic_in_sample_only"})
            refs2, payload = SR.load_reference_bundle(jp)
            self.assertEqual(payload["n_references"], 1)
            self.assertEqual(refs2[0]["reference_id"], "ref:S1:d1")
            np.testing.assert_allclose(refs2[0]["B"], rec["B"])
            self.assertEqual(payload["references_signature"],
                             SR.references_signature([rec]))
            with self.assertRaises(FileNotFoundError):
                SR.load_reference_bundle(os.path.join(tmp, "missing"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_candidate_builder_stays_missing(self):
        with self.assertRaises(ValueError):
            SR.build_selected_reference_record(
                {"pass_all": False, "frame_start": 0, "frame_end": 30},
                np.zeros((40, 2, 4, 4)), np.ones((40, 2, 4, 4), bool),
                {}, {}, _thresholds(), _selection())
        bad = SR.build_reference_object(
            np.zeros((2, 4, 4), dtype=np.float32), metadata={"dataset": "X"})
        self.assertFalse(bad["valid"])
        self.assertTrue(not bad["valid"] and bad["status"] == "missing_reference")


if __name__ == "__main__":
    unittest.main()
