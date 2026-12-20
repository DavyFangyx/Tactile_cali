"""Unit / integration / smoke tests for static references, generic component x
treatment contract, Stage-1 reference-object analysis and Stage-2 comparison."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest

import numpy as np

from domainbed import tactile_components as TC
from domainbed import tactile_static_reference as SR
from domainbed import tactile_treatments as TT
from domainbed import tactile_stage2_pipeline as S2
from domainbed import tactile_reference_analysis as RA
from domainbed.lib import splits
from domainbed.test.test_tactile_components import _make_sensor, _config


def _params(duration=1.0, pre=0.0, post=0.0, step=0.5, rule="first_qualifying",
            stats=None, thresholds=None, min_vf=1.0, require_all=True):
    return {
        "candidate_duration_sec": duration,
        "pre_check_sec": pre,
        "post_check_sec": post,
        "step_sec": step,
        "selection_rule": rule,
        "min_valid_fraction": min_vf,
        "require_positive_s": True,
        "require_all_cells_valid": require_all,
        "stability_stats": list(stats if stats is not None else [
            "max_abs_d1_rel_s", "max_abs_d2_rel_s"]),
        "thresholds": dict(thresholds if thresholds is not None else {
            "max_abs_d1_rel_s": 1e-5, "max_abs_d2_rel_s": 1e-5}),
    }


def _R_qstep(component_id, X, V, spec, ctx, tid, params=None):
    return TT.apply_treatment(tid, component_id, X, V, spec, ctx,
                              params=params, shared_split_id="split-test")


class TestStaticReferenceExtraction(unittest.TestCase):
    def setUp(self):
        self.sensor = _make_sensor(H=4, W=4, hz=10.0, theta=0.5)
        self.sensor["hz"] = 10.0
        rng = np.random.RandomState(3)
        self.B = (rng.rand(2, 4, 4).astype(np.float32) + 0.5)
        self.s = float(self.B.sum())

    def test_explicit_params_required_no_hidden_defaults(self):
        F = np.broadcast_to(self.B[None], (20, 2, 4, 4)).copy()
        V = np.ones_like(F, dtype=bool)
        bad = _params()
        bad["candidate_duration_sec"] = None
        with self.assertRaises(ValueError):
            SR.select_quasi_static_segment(F, V, 10.0, bad)
        p = _params()
        p["thresholds"] = {"max_abs_d1_rel_s": 1e-5}  # missing second stat
        with self.assertRaises(ValueError):
            SR.select_quasi_static_segment(F, V, 10.0, p)
        # diagnostic scan permits unconfigured thresholds but selects nothing
        p2 = _params()
        p2["thresholds"] = {}
        scan = SR.scan_candidate_segments(F, V, 10.0, p2,
                                          require_thresholds=False)
        self.assertEqual(scan["status"], "diagnostic_only")
        self.assertIsNone(scan["B"])
        self.assertIsNone(scan["s"])
        self.assertEqual(scan["n_candidates"], 3)

    def test_stable_segment_selected_and_identities(self):
        rng = np.random.RandomState(4)
        T = 20
        F = np.zeros((T, 2, 4, 4), dtype=np.float32)
        F[:10] = self.B[None]
        F[10:] = rng.rand(10, 2, 4, 4).astype(np.float32) * 5.0
        V = np.ones_like(F, dtype=bool)
        res = SR.select_quasi_static_segment(F, V, 10.0, _params(
            duration=1.0, step=0.5))
        self.assertTrue(res["valid"])
        self.assertEqual(res["status"], "selected")
        self.assertEqual(res["frame_start"], 0)
        self.assertEqual(res["frame_end"], 10)
        np.testing.assert_allclose(res["B"], self.B, atol=1e-6)
        self.assertAlmostEqual(res["s"], self.s, places=5)
        obj = SR.build_reference_object(res["B"], res["V_B"], sensor=self.sensor,
                                        source={"dataset": "syn"},
                                        condition={"subject": "S1"},
                                        hz=10.0,
                                        units={"field": "ADC_amplitude"})
        self.assertTrue(obj["valid"])
        self.assertAlmostEqual(obj["s"], self.s, places=5)
        np.testing.assert_allclose(obj["F_over_s"], self.B / self.s, atol=1e-6)
        # per-foot q_B sums to 1 and geometry matches direct calculation
        self.assertTrue(np.allclose(obj["q_B"].sum(axis=(1, 2)), 1.0,
                                    atol=1e-5))
        coords = self.sensor["coords"]
        c_direct = np.einsum("hw,hwc->c", obj["q_B"][0], coords[0])
        np.testing.assert_allclose(obj["c_B"][0], c_direct, atol=1e-5)
        K_direct = np.einsum("hw,hwc,hwd->cd", obj["q_B"][0],
                             coords[0] - c_direct[None, None, :],
                             coords[0] - c_direct[None, None, :])
        np.testing.assert_allclose(obj["K_B"][0], K_direct, atol=1e-5)
        # post-check range catches instability after J -> no selection
        res2 = SR.select_quasi_static_segment(F, V, 10.0, _params(
            duration=1.0, pre=0.0, post=1.0, step=0.5))
        self.assertFalse(res2["valid"])
        self.assertEqual(res2["status"], "missing_reference")
        self.assertIsNone(res2["B"])
        self.assertIsNone(res2["s"])

    def test_missing_reference_never_zero_filled(self):
        rng = np.random.RandomState(5)
        F = rng.rand(20, 2, 4, 4).astype(np.float32) * 10.0
        F[:, 0] *= (1.0 + np.arange(20)[:, None, None] * 0.1)
        V = np.ones_like(F, dtype=bool)
        res = SR.select_quasi_static_segment(F, V, 10.0, _params(
            stats=["max_abs_d1_rel_s", "max_abs_d2_rel_s"],
            thresholds={"max_abs_d1_rel_s": 1e-9,
                        "max_abs_d2_rel_s": 1e-9}))
        self.assertFalse(res["valid"])
        self.assertEqual(res["status"], "missing_reference")
        self.assertIsNone(res["B"])
        self.assertIsNone(res["s"])
        self.assertGreater(len(res["candidates"]), 0)
        # zero/nonpositive reference amplitude is missing, not selected
        F0 = np.zeros((10, 2, 4, 4), dtype=np.float32)
        res0 = SR.select_quasi_static_segment(
            F0, np.ones_like(F0, bool), 10.0, _params(duration=1.0))
        self.assertEqual(res0["status"], "missing_reference")
        rec = SR.reference_from_recording(
            F0, np.ones_like(F0, bool), 10.0, _params(duration=1.0),
            recording_id="zero")
        self.assertEqual(rec["status"], "missing_reference")
        self.assertIsNone(rec["B"])
        self.assertIsNone(rec["s"])

    def test_whole_dual_foot_field_diff_not_only_total(self):
        # constant total but redistributes load between left/right feet each
        # frame; a total-only stability check would miss this redistribution
        T = 20
        F = np.zeros((T, 2, 4, 4), dtype=np.float32)
        for t in range(T):
            sgn = 1.0 if t % 2 == 0 else -1.0
            F[t, 0] = self.B[0] * (1.0 + 0.2 * sgn)
            F[t, 1] = self.B[1] * (1.0 - 0.2 * sgn)
        # ensure totals exactly constant
        F[:, 1] = 2.0 * self.B[1][None] - F[:, 0]
        V = np.ones_like(F, dtype=bool)
        m = SR.stability_metrics(F[:10], V[:10], hz=10.0)
        self.assertLess(m["total_max_abs_d1_rel_s"], 1e-6)
        self.assertGreater(m["max_abs_d1_rel_s"], 1e-3)
        self.assertGreater(m["max_abs_d2_rel_s"], 1e-3)
        res = SR.select_quasi_static_segment(
            F, V, 10.0, _params(
                duration=1.0,
                stats=["max_abs_d1_rel_s", "max_abs_d2_rel_s"],
                thresholds={"max_abs_d1_rel_s": 1e-5,
                            "max_abs_d2_rel_s": 1e-5}))
        self.assertEqual(res["status"], "missing_reference")
        # if thresholds only asked about total-only diagnostics, field check
        # is not satisfied unless explicitly configured total_* stat; here we
        # verify whole-field stats are the configured ones
        self.assertIn("total_max_abs_d1_rel_s", m)

    def test_non_overlap_mapping_and_protocol(self):
        rec = {
            "reference_id": "refA", "recording_id": "recA",
            "subject": "S1", "condition": {"subject": "S1"},
            "frame_start": 10, "frame_end": 20, "valid": True, "s": 5.0,
        }
        windows = [
            {"recording_id": "recA", "frame_start": 15, "frame_end": 25},
            {"recording_id": "recA", "frame_start": 20, "frame_end": 30},
            {"recording_id": "recB", "frame_start": 0, "frame_end": 5},
        ]
        chk = SR.check_non_overlap(rec, windows)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["overlapping_window_indices"], [0])
        self.assertEqual(chk["non_overlapping_indices"], [1, 2])
        mp = SR.build_reference_mapping(rec, windows)
        self.assertFalse(mp["mapping"][0]["mapped"])
        self.assertTrue(mp["mapping"][0]["overlaps_reference_fragment"])
        self.assertTrue(mp["mapping"][1]["mapped"])
        self.assertTrue(mp["mapping"][2]["mapped"])
        self.assertEqual(len(mp["mapped_windows"]), 2)
        self.assertIn("not independent static", mp["note"])
        # protocol: target-subject static reference is a separate setting
        meta = SR.reference_setting_metadata(
            rec, test_subject="S1", test_env_name="S1")
        self.assertEqual(meta["setting"], SR.SETTING_WITH_TARGET_REFERENCE)
        self.assertTrue(meta["is_target_subject_reference"])
        self.assertFalse(meta["may_enter_training"])
        self.assertFalse(meta["may_enter_encoder"])
        self.assertFalse(meta["may_enter_selection"])
        self.assertTrue(meta["requires_separate_reporting"])
        meta2 = SR.reference_setting_metadata(
            dict(rec, subject="S2"), test_subject="S1",
            test_env_name="S1")
        self.assertEqual(meta2["setting"], SR.SETTING_DIRECT_LOSO)
        spec = {"envs": [{"env_name": "S1", "in_indices": [0],
                          "out_indices": [1]}]}
        fold = {"fold": 0, "test_env": 0}
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                rec, fold=fold, split_spec=spec, purpose="training")
        with self.assertRaises(ValueError):
            SR.validate_no_target_reference_leak(
                rec, fold=fold, split_spec=spec, purpose="encoder")
        self.assertTrue(SR.validate_no_target_reference_leak(
            rec, fold=fold, split_spec=spec, purpose="input"))

    def test_reference_object_invalid_cases(self):
        with self.assertRaises(ValueError):
            SR.stability_metrics(np.zeros((4, 1, 2, 2)))
        bad = SR.build_reference_object(self.B - 10.0, sensor=self.sensor)
        self.assertFalse(bad["valid"])
        self.assertEqual(bad["status"], "missing_reference")
        self.assertIsNone(bad["B"])
        Vb = np.ones_like(self.B, dtype=bool)
        Vb[0, 0, 0] = False
        bad2 = SR.build_reference_object(self.B, Vb, sensor=self.sensor)
        self.assertEqual(bad2["status"], "missing_reference")

    def test_total_only_config_rejected_and_full_field_required(self):
        F_static = np.broadcast_to(self.B[None],
                                   (20, 2, 4, 4)).copy().astype(np.float32)
        V = np.ones_like(F_static, dtype=bool)
        p_total = _params(
            duration=1.0, step=0.5,
            stats=["total_max_abs_d1_rel_s", "total_max_abs_d2_rel_s"],
            thresholds={"total_max_abs_d1_rel_s": 1e-5,
                        "total_max_abs_d2_rel_s": 1e-5})
        with self.assertRaises(ValueError):
            SR.validate_selection_params(p_total, require_thresholds=True)
        with self.assertRaises(ValueError):
            SR.select_quasi_static_segment(F_static, V, 10.0, p_total)
        with self.assertRaises(ValueError):
            SR.reference_from_recording(F_static, V, 10.0, p_total,
                                        recording_id="total_only")
        # diagnostic-only scan is still explicitly allowed, produces no ref
        diag = SR.scan_candidate_segments(F_static, V, 10.0, p_total,
                                          require_thresholds=False)
        self.assertEqual(diag["status"], "diagnostic_only")
        self.assertIsNone(diag["B"])
        self.assertIsNone(diag["s"])
        # constant total but persistent left/right redistribution: total_*
        # diagnostics are tiny, yet complete whole-field d1+d2 rejects it.
        T = 20
        F = np.zeros((T, 2, 4, 4), dtype=np.float32)
        for t in range(T):
            sgn = 1.0 if t % 2 == 0 else -1.0
            F[t, 0] = self.B[0] * (1.0 + 0.2 * sgn)
            F[t, 1] = self.B[1] * (1.0 - 0.2 * sgn)
        F[:, 1] = 2.0 * self.B[1][None] - F[:, 0]
        Vt = np.ones_like(F, dtype=bool)
        p_full = _params(duration=1.0, step=0.5)
        m = SR.stability_metrics(F[:10], Vt[:10], hz=10.0)
        self.assertLess(m["total_max_abs_d1_rel_s"], 1e-6)
        self.assertGreater(m["max_abs_d1_rel_s"], 1e-3)
        self.assertGreater(m["max_abs_d2_rel_s"], 1e-3)
        res_redist = SR.select_quasi_static_segment(F, Vt, 10.0, p_full)
        self.assertEqual(res_redist["status"], "missing_reference")
        self.assertFalse(res_redist["valid"])
        # genuinely static field passes the same required d1+d2 thresholds
        res_ok = SR.select_quasi_static_segment(F_static, V, 10.0, p_full)
        self.assertTrue(res_ok["valid"])
        self.assertEqual(res_ok["status"], "selected")
        # template config keeps unconfirmed numeric fields null/empty
        cfg = SR.load_reference_config()
        self.assertIsNone(cfg["selection"]["candidate_duration_sec"])
        self.assertEqual(cfg["selection"]["stability_stats"], [])
        self.assertEqual(cfg["selection"]["thresholds"], {})

    def _binding_ref(self, ref_id, subject, wear, recording_id,
                     frame_start=0, frame_end=15, valid=True):
        cond = {"subject": subject}
        if wear is not None:
            cond["date"] = wear
        r = SR.build_reference_object(
            self.B, sensor=self.sensor,
            source={"dataset": "Synthetic"},
            condition=cond, hz=10.0,
            units={"field": "unit", "s": "unit"})
        r.update({
            "reference_id": ref_id,
            "recording_id": recording_id,
            "subject": subject,
            "wear_condition": wear,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "valid": bool(valid) and bool(r.get("valid", False)),
        })
        return r

    def test_strict_subject_wear_binding_no_single_reference_broadcast(self):
        r_s1_d1 = self._binding_ref(
            "ref_S1_d1", "S1", "d1", "S1:20260101:S101")
        r_s1_d2 = self._binding_ref(
            "ref_S1_d2", "S1", "d2", "S1:20260102:S102")
        samples = [
            {"subject": "S1", "wear_condition": "d1",
             "recording_id": "S101", "frame_start": 20, "frame_end": 35},
            {"subject": "S1", "wear_condition": "d2",
             "recording_id": "S102", "frame_start": 20, "frame_end": 35},
            {"subject": "S2", "wear_condition": "d1",
             "recording_id": "S201", "frame_start": 0, "frame_end": 15},
        ]
        mp = SR.bind_references_to_samples([r_s1_d1, r_s1_d2], samples)
        e0, e1, e2 = mp["mapping"]
        self.assertEqual(e0["status"], "mapped")
        self.assertEqual(e0["reference_id"], "ref_S1_d1")
        self.assertTrue(e0["binding_validation"]["ok"])
        self.assertEqual(e1["status"], "mapped")
        self.assertEqual(e1["reference_id"], "ref_S1_d2")
        self.assertTrue(e1["binding_validation"]["ok"])
        self.assertEqual(e2["status"], "missing_reference")
        self.assertIsNone(e2["reference_id"])
        self.assertFalse(e2["mapped"])
        self.assertEqual(mp["n_mapped"], 2)
        # only one reference supplied: never broadcast to other subject/wear
        mp_single = SR.bind_references_to_samples([r_s1_d1], samples)
        s0, s1, s2 = mp_single["mapping"]
        self.assertEqual(s0["status"], "mapped")
        self.assertEqual(s0["reference_id"], "ref_S1_d1")
        self.assertEqual(s1["status"], "missing_reference")
        self.assertFalse(s1["mapped"])
        self.assertEqual(s2["status"], "missing_reference")
        self.assertFalse(s2["mapped"])
        self.assertEqual(mp_single["n_mapped"], 1)
        # explicit wear_condition is never ignored
        self.assertFalse(SR.validate_reference_sample_binding(
            r_s1_d1, "S1", "d2")["ok"])
        # missing wear convention: no-wear ref matches no-wear sample only
        r_nw = self._binding_ref("ref_nw", "S3", None, "rec_nw")
        s_nw = [{"subject": "S3", "wear_condition": None,
                 "recording_id": "rec_nw",
                 "frame_start": 20, "frame_end": 35}]
        self.assertTrue(SR.bind_references_to_samples(
            [r_nw], s_nw)["mapping"][0]["mapped"])
        # sample with explicit wear does not borrow no-wear reference
        s_explicit = [{"subject": "S3", "wear_condition": "d9",
                       "recording_id": "rec_nw",
                       "frame_start": 20, "frame_end": 35}]
        self.assertEqual(SR.bind_references_to_samples(
            [r_nw], s_explicit)["mapping"][0]["status"],
            "missing_reference")
        # sample with no wear does not borrow explicit-wear reference unless
        # its recording identity proves the same recording
        s_nowear = [{"subject": "S1", "wear_condition": None,
                     "recording_id": "rec_other",
                     "frame_start": 20, "frame_end": 35}]
        self.assertEqual(SR.bind_references_to_samples(
            [r_s1_d1], s_nowear)["mapping"][0]["status"],
            "missing_reference")

    def test_normalized_recording_id_overlap_and_unverifiable(self):
        ref = self._binding_ref(
            "ref_self", "S5", "20260804",
            "S5:20260804:S5011", frame_start=0, frame_end=15)
        self.assertEqual(ref["reference_id"], "ref_self")
        windows = [
            {"recording_id": "S5011", "frame_start": 0, "frame_end": 15},
            {"recording_id": "S5011", "frame_start": 15, "frame_end": 30},
            {"recording_id": "S5012", "frame_start": 0, "frame_end": 15},
        ]
        chk = SR.check_non_overlap(ref, windows)
        self.assertFalse(chk["ok"])
        self.assertEqual(chk["overlapping_window_indices"], [0])
        self.assertEqual(chk["non_overlapping_indices"], [1, 2])
        self.assertEqual(chk["unverifiable_indices"], [])
        mp = SR.build_reference_mapping(ref, windows)
        self.assertEqual(mp["mapping"][0]["status"], "overlap_excluded")
        self.assertFalse(mp["mapping"][0]["mapped"])
        self.assertEqual(mp["mapping"][1]["status"], "mapped")
        self.assertTrue(mp["mapping"][1]["mapped"])
        self.assertEqual(mp["mapping"][2]["status"], "mapped")
        self.assertTrue(mp["mapping"][2]["mapped"])
        # normalized identities record code + subject/date
        nr = mp["mapping"][0]["normalized_reference_recording"]
        nw = mp["mapping"][0]["normalized_window_recording"]
        self.assertEqual(nr["code"], "S5011")
        self.assertEqual(nw["code"], "S5011")
        self.assertEqual(nr["subject"], "S5")
        self.assertEqual(nr["date"], "20260804")
        # same recording identical [0,15) interval is rejected even with
        # selfcollected prefixed reference id vs window session code
        same = SR.bind_references_to_samples(
            [ref], [{"subject": "S5", "recording_id": "S5011",
                     "frame_start": 0, "frame_end": 15}])["mapping"][0]
        self.assertEqual(same["status"], "overlap_excluded")
        self.assertFalse(same["mapped"])
        self.assertEqual(same["reference_id"], "ref_self")
        self.assertEqual(same["normalized_reference_recording"]["code"],
                         "S5011")
        self.assertEqual(same["normalized_sample_recording"]["code"],
                         "S5011")
        # truly non-overlapping segment can be mapped; missing wear is
        # derived only from the unique matched recording id
        ok = SR.bind_references_to_samples(
            [ref], [{"subject": "S5", "recording_id": "S5011",
                     "frame_start": 15, "frame_end": 30}])["mapping"][0]
        self.assertEqual(ok["status"], "mapped")
        self.assertTrue(ok["mapped"])
        self.assertEqual(ok["wear_condition"], "20260804")
        self.assertEqual(ok["wear_condition_source"], "matched_recording_id")
        # missing recording key or interval is unverifiable, never assumed
        # non-overlapping by default
        bad_key = SR.bind_references_to_samples(
            [ref], [{"subject": "S5", "wear_condition": "20260804",
                     "recording_id": None,
                     "frame_start": 15, "frame_end": 30}])["mapping"][0]
        self.assertEqual(bad_key["status"], "non_overlap_unverifiable")
        self.assertFalse(bad_key["mapped"])
        bad_int = SR.bind_references_to_samples(
            [ref], [{"subject": "S5", "wear_condition": "20260804",
                     "recording_id": "S5011",
                     "frame_start": None, "frame_end": None}])["mapping"][0]
        self.assertEqual(bad_int["status"], "non_overlap_unverifiable")
        self.assertFalse(bad_int["mapped"])
        # different explicit recording with matching subject/wear is a
        # verified non-overlap mapping
        diff_rec = SR.bind_references_to_samples(
            [ref], [{"subject": "S5", "wear_condition": "20260804",
                     "recording_id": "S5012",
                     "frame_start": None, "frame_end": None}])["mapping"][0]
        self.assertEqual(diff_rec["status"], "mapped")
        self.assertTrue(diff_rec["overlap_verified"])
        self.assertTrue(diff_rec["proven_different_recording"])


class _SyntheticStageBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _config()
        cls.sensor = _make_sensor(H=4, W=4, hz=30.0, theta=0.5)
        cls.sensor["hz"] = 30.0
        rng = np.random.RandomState(0)
        cls.N, cls.T = 4, 6
        X = (rng.rand(cls.N, cls.T, 2, 4, 4).astype(np.float32) + 0.1)
        cls.X_raw = X
        cls.component_ids = [
            "field.full", "load.total", "load.region", "load.peak",
            "field.mean", "field.peak", "field.integral", "field.snapshot",
            "field.diff", "field.rate_max", "field.rate_min", "load.rate",
            "load.region_rate", "mask.contact", "area.contact", "area.rate",
            "contact.centroid", "contact.moment", "dist.relative",
            "dist.region_ratio", "dist.cop", "dist.load_moment",
            "dist.cop_velocity", "dist.rate", "time.first_contact",
            "time.last_contact", "time.peak_time",
            "time.contact_duration_map", "time.peak_time_foot",
            "time.contact_duration_foot", "time.post_contact_peak_region",
            "time.region_load_diff", "bilateral.split", "bilateral.left",
            "bilateral.right", "bilateral.sum", "bilateral.diff",
            "bilateral.asymmetry", "bilateral.event_diff", "norm.weight",
            "norm.frame_total", "norm.region_ratio", "norm.coord_cop",
            "norm.phase_field", "norm.zscore_field"]
        cls.comps, cls.refs = TC.compute_components(
            X, cls.sensor, config=cls.cfg,
            component_ids=cls.component_ids)
        cls.B = (rng.rand(2, 4, 4).astype(np.float32) + 0.5)
        cls.reference = SR.build_reference_object(
            cls.B, sensor=cls.sensor, source={"dataset": "Synthetic",
                                              "unit": "unit"},
            condition={"subject": "S1"}, hz=30.0,
            units={"field": "unit", "s": "unit"})
        cls.region_mask = np.asarray(cls.sensor["region_masks"][0])
        cls.ctx = TT.TreatmentContext(
            sensor=cls.sensor, reference=cls.reference,
            region_mask=cls.region_mask, region_name="r0",
            frame_total_L=cls.comps["load.total"]["X"],
            raw_field_F=cls.comps["field.full"]["X"],
            raw_field_V=cls.comps["field.full"]["V"],
            weight_by_sample=np.array([70.0, 80.0, 90.0, 60.0],
                                      dtype=np.float32),
            weight_unit="N", shared_split_id="split-test",
            dt=1.0 / 30.0, hz=30.0, extra={"T_frames": cls.T})

    def _spec(self, cid):
        return self.comps[cid]["spec"]

    def _assert_contract_meta(self, res, cid, tid):
        self.assertIn(res["status"], TT.STATUSES)
        m = res["meta"]
        for k in ("component_id", "treatment_id", "status", "formula",
                  "params", "reference", "action_axes_broadcast",
                  "output_validity", "removed_quantities", "restore_formula",
                  "restore_exact", "restore_approximately",
                  "applicability_reason", "shared_split_id"):
            self.assertIn(k, m, f"{cid}/{tid} missing meta {k}")
        self.assertEqual(m["component_id"], cid)
        self.assertEqual(m["treatment_id"], tid)
        self.assertEqual(m["status"], res["status"])
        self.assertEqual(m["shared_split_id"], "split-test")
        self.assertIn("exact", res["restore"])
        self.assertIn("approximate", res["restore"])
        if res["status"] in ("not_applicable", "missing_reference"):
            self.assertIsNone(res["X_tilde"])
            self.assertIsNone(res["V_tilde"])
        else:
            self.assertIsNotNone(res["X_tilde"])
            self.assertIsNotNone(res["V_tilde"])
            self.assertEqual(res["X_tilde"].shape, res["V_tilde"].shape)
            self.assertTrue(np.all(res["X_tilde"][~res["V_tilde"]] == 0))


class TestReferenceObjectsAndRegionSplit(_SyntheticStageBase):
    def test_derive_reference_baseline_forms_and_applicability(self):
        T, dt = self.T, 1.0 / 30.0
        B = self.B
        d = TT.derive_reference_component_baseline(
            "field.full", B, None, sensor=self.sensor, T=T, dt=dt)
        self.assertTrue(d["applicable"])
        self.assertEqual(d["b_k"].shape, (T, 2, 4, 4))
        np.testing.assert_allclose(d["b_k"][0], B)
        d = TT.derive_reference_component_baseline(
            "load.total", B, None, sensor=self.sensor, T=T, dt=dt)
        self.assertEqual(d["b_k"].shape, (T, 2))
        np.testing.assert_allclose(d["b_k"][0], B.sum(axis=(1, 2)))
        d = TT.derive_reference_component_baseline(
            "field.integral", B, None, sensor=self.sensor, T=T, dt=dt)
        np.testing.assert_allclose(d["b_k"], B * T * dt, atol=1e-5)
        d = TT.derive_reference_component_baseline(
            "dist.relative", B, None, sensor=self.sensor, T=T, dt=dt)
        q = B / B.sum(axis=(1, 2))[:, None, None]
        np.testing.assert_allclose(d["b_k"][0], q, atol=1e-6)
        d = TT.derive_reference_component_baseline(
            "dist.cop", B, None, sensor=self.sensor, T=T, dt=dt)
        self.assertEqual(d["b_k"].shape, (T, 2, 2))
        np.testing.assert_allclose(d["b_k"][0], self.reference["c_B"],
                                   atol=1e-5)
        d = TT.derive_reference_component_baseline(
            "dist.load_moment", B, None, sensor=self.sensor, T=T, dt=dt)
        self.assertEqual(d["b_k"].shape, (T, 2, 2, 2))
        np.testing.assert_allclose(d["b_k"][0], self.reference["K_B"],
                                   atol=1e-5)
        d = TT.derive_reference_component_baseline(
            "bilateral.left", B, None, sensor=self.sensor, T=T, dt=dt)
        self.assertEqual(d["b_k"].shape, (T, 1))
        np.testing.assert_allclose(d["b_k"][:, 0], B[0].sum())
        d = TT.derive_reference_component_baseline(
            "bilateral.asymmetry", B, None, sensor=self.sensor, T=T, dt=dt)
        s0 = B[0].sum(); s1 = B[1].sum()
        np.testing.assert_allclose(d["b_k"][0, 0], (s0 - s1) / (s0 + s1))
        # no repeated area conversion: B used directly in field units
        self.assertFalse(d["repeats_area_conversion"])
        for cid in ("mask.contact", "time.first_contact", "contact.centroid",
                    "time.contact_duration_map", "area.contact"):
            d = TT.derive_reference_component_baseline(
                cid, B, None, sensor=self.sensor, T=T, dt=dt)
            self.assertFalse(d["applicable"], cid)
            self.assertEqual(d["status"], "not_applicable")
            self.assertIsNone(d["b_k"])

    def test_region_split_identities_and_selection_mask(self):
        F = self.X_raw[0]  # T,2,4,4
        V = np.ones_like(F, dtype=bool)
        V[0, 0, 0, 0] = False
        out = TT.spatial_region_split_field(F, self.region_mask, validity=V)
        np.testing.assert_allclose(out["F_H"] + out["F_notH"], 
                                   np.where(V, F, 0.0), atol=1e-6)
        np.testing.assert_allclose(out["L_H"] + out["L_notH"],
                                   np.where(V, F, 0.0).sum(axis=(-2, -1)),
                                   atol=1e-5)
        self.assertEqual(out["selection_mask"].shape, F.shape)
        self.assertTrue(np.array_equal(out["selection_mask"],
                                       ~out["region_mask"]))
        # intentional selection mask distinct from validity
        self.assertFalse(np.array_equal(out["selection_mask"], V))
        # region_H/notH recovery on component
        res_nh = _R_qstep("field.full", self.comps["field.full"]["X"],
                          self.comps["field.full"]["V"],
                          self._spec("field.full"), self.ctx, "N_H")
        self.assertEqual(res_nh["status"], "applied")
        self.assertIn("X_region_removed", res_nh["removed"])
        self.assertIn("selection_mask", res_nh["refs"])
        self.assertEqual(res_nh["V_tilde"].shape, res_nh["X_tilde"].shape)
        chk = TT.physical_restoration_check(
            res_nh, self.comps["field.full"]["X"],
            self.comps["field.full"]["V"])
        self.assertLess(chk["max_abs_error"], 1e-5)
        self.assertTrue(chk["exact"])

    def test_N_B_baseline_residual_recovery_and_applicability(self):
        cid = "field.full"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        rb = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_B")
        self.assertEqual(rb["status"], "applied")
        self.assertIn("b_k", rb["refs"])
        self.assertIn("baseline_b_k", rb["removed"])
        np.testing.assert_allclose(rb["refs"]["b_k"], 
                                   np.broadcast_to(self.B[None, None],
                                                   X.shape), atol=1e-6)
        # residual can be negative and equals X - b_k
        np.testing.assert_allclose(rb["X_tilde"], X - self.B[None, None],
                                   atol=1e-4)
        self.assertTrue(bool((rb["X_tilde"][rb["V_tilde"]] < 0).any()))
        chk = TT.physical_restoration_check(rb, X, V)
        self.assertTrue(chk["exact"])
        self.assertLess(chk["max_abs_error"], 1e-4)
        # not applicable for binary/event components
        for cid2 in ("mask.contact", "time.first_contact", "area.contact"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_B")
            self.assertEqual(r2["status"], "not_applicable", cid2)
        # missing reference
        ctx_none = TT.TreatmentContext(sensor=self.sensor,
                                       shared_split_id="split-test")
        rm = _R_qstep(cid, X, V, self._spec(cid), ctx_none, "N_B")
        self.assertEqual(rm["status"], "missing_reference")
        self.assertIsNone(rm["X_tilde"])
        # COP and distribution baselines are same-type references
        for cid2 in ("dist.cop", "dist.relative", "dist.region_ratio",
                     "dist.load_moment"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_B")
            self.assertEqual(r2["status"], "applied", cid2)
            chk2 = TT.physical_restoration_check(
                r2, self.comps[cid2]["X"], self.comps[cid2]["V"])
            self.assertLess(chk2["max_abs_error"], 1e-4)

    def test_N_s_scale_identity_missing_partial_and_binary(self):
        cid = "field.full"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        rs = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_s")
        self.assertEqual(rs["status"], "applied")
        self.assertEqual(rs["meta"]["amplitude_degree"], 1)
        np.testing.assert_allclose(rs["X_tilde"], X / self.reference["s"],
                                   atol=1e-5)
        chk = TT.physical_restoration_check(rs, X, V)
        self.assertTrue(chk["exact"])
        self.assertLess(chk["max_abs_error"], 1e-4)
        # degree 0 -> identity
        rid = _R_qstep("dist.relative", self.comps["dist.relative"]["X"],
                       self.comps["dist.relative"]["V"],
                       self._spec("dist.relative"), self.ctx, "N_s")
        self.assertEqual(rid["status"], "identity")
        self.assertEqual(rid["meta"]["amplitude_degree"], 0)
        # binary / event -> not_applicable
        for cid2 in ("mask.contact", "time.first_contact", "area.contact"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_s")
            self.assertEqual(r2["status"], "not_applicable", cid2)
        # missing s
        ctx_none = TT.TreatmentContext(sensor=self.sensor,
                                       shared_split_id="split-test")
        rm = _R_qstep(cid, X, V, self._spec(cid), ctx_none, "N_s")
        self.assertEqual(rm["status"], "missing_reference")
        # partial missing reference sample: local skip, not fake zero
        s_arr = np.array([2.0, np.nan, 3.0, 4.0], dtype=np.float32)
        ctx_part = TT.TreatmentContext(sensor=self.sensor, s=s_arr,
                                       shared_split_id="split-test")
        rp = _R_qstep(cid, X, V, self._spec(cid), ctx_part, "N_s")
        self.assertEqual(rp["status"], "applied")
        self.assertFalse(bool(rp["V_tilde"][1].any()))
        self.assertTrue(np.all(rp["X_tilde"][1] == 0))
        self.assertEqual(rp["refs"]["n_missing_reference_samples"], 1)

    def test_N_H_modes_and_compressed_not_applicable(self):
        # spatial field with fixed mask
        cid = "field.full"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        rh = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_H")
        self.assertEqual(rh["status"], "applied")
        mask = np.broadcast_to(self.region_mask[None, None], X.shape)
        np.testing.assert_allclose(rh["X_tilde"],
                                   np.where(mask, 0, X), atol=1e-5)
        np.testing.assert_allclose(rh["removed"]["X_region_removed"],
                                   np.where(mask, X, 0), atol=1e-5)
        self.assertTrue(np.all(rh["V_tilde"] == V))
        # load.total additive region uses current regional total from raw field
        rl = _R_qstep("load.total", self.comps["load.total"]["X"],
                      self.comps["load.total"]["V"],
                      self._spec("load.total"), self.ctx, "N_H")
        self.assertEqual(rl["status"], "applied")
        L = self.comps["load.total"]["X"]
        L_H = rl["removed"]["removed_region_total_L_H"]
        np.testing.assert_allclose(L_H + rl["X_tilde"], L, atol=1e-4)
        chk = TT.physical_restoration_check(
            rl, self.comps["load.total"]["X"],
            self.comps["load.total"]["V"])
        self.assertLess(chk["max_abs_error"], 1e-4)
        # load.total without raw field / precomputed regional total -> missing
        ctx_noraw = TT.TreatmentContext(sensor=self.sensor,
                                        region_mask=self.region_mask,
                                        shared_split_id="split-test")
        r_miss = _R_qstep("load.total", self.comps["load.total"]["X"],
                          self.comps["load.total"]["V"],
                          self._spec("load.total"), ctx_noraw, "N_H")
        self.assertEqual(r_miss["status"], "missing_reference")
        # region_vector load.region: fixed mask matches whole layout region
        rreg = _R_qstep("load.region", self.comps["load.region"]["X"],
                        self.comps["load.region"]["V"],
                        self._spec("load.region"), self.ctx, "N_H")
        self.assertEqual(rreg["status"], "applied")
        chk = TT.physical_restoration_check(
            rreg, self.comps["load.region"]["X"],
            self.comps["load.region"]["V"])
        self.assertLess(chk["max_abs_error"], 1e-4)
        # partial region mask cutting through layout regions is not applicable
        partial = np.zeros((4, 4), dtype=bool)
        partial[:, 2:3] = True
        ctx_part = TT.TreatmentContext(
            sensor=self.sensor, region_mask=partial,
            shared_split_id="split-test")
        rpart = _R_qstep("load.region", self.comps["load.region"]["X"],
                         self.comps["load.region"]["V"],
                         self._spec("load.region"), ctx_part, "N_H")
        self.assertEqual(rpart["status"], "not_applicable")
        # compressed COP / spatial moments / contact geometry not applicable
        for cid2 in ("dist.cop", "dist.load_moment", "contact.centroid",
                     "contact.moment", "time.first_contact"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_H")
            self.assertEqual(r2["status"], "not_applicable", cid2)
        # missing region mask
        ctx_nom = TT.TreatmentContext(sensor=self.sensor,
                                      shared_split_id="split-test")
        rnm = _R_qstep(cid, X, V, self._spec(cid), ctx_nom, "N_H")
        self.assertEqual(rnm["status"], "missing_reference")

    def test_N_L_share_modes_degenerate_and_not_applicable(self):
        L = self.comps["load.total"]["X"]
        rf = _R_qstep("field.full", self.comps["field.full"]["X"],
                      self.comps["field.full"]["V"],
                      self._spec("field.full"), self.ctx, "N_L")
        self.assertEqual(rf["status"], "applied")
        np.testing.assert_allclose(
            rf["X_tilde"], self.comps["field.full"]["X"] /
            L[:, :, :, None, None], atol=1e-5)
        chk = TT.physical_restoration_check(
            rf, self.comps["field.full"]["X"],
            self.comps["field.full"]["V"])
        self.assertLess(chk["max_abs_error"], 1e-4)
        rr = _R_qstep("load.region", self.comps["load.region"]["X"],
                      self.comps["load.region"]["V"],
                      self._spec("load.region"), self.ctx, "N_L")
        self.assertEqual(rr["status"], "applied")
        np.testing.assert_allclose(
            rr["X_tilde"], self.comps["load.region"]["X"] /
            L[:, :, :, None], atol=1e-5)
        rp = _R_qstep("load.peak", self.comps["load.peak"]["X"],
                      self.comps["load.peak"]["V"],
                      self._spec("load.peak"), self.ctx, "N_L")
        self.assertEqual(rp["status"], "applied")
        # already-share q / q_r -> identity
        for cid2 in ("dist.relative", "dist.region_ratio"):
            ri = _R_qstep(cid2, self.comps[cid2]["X"],
                          self.comps[cid2]["V"], self._spec(cid2),
                          self.ctx, "N_L")
            self.assertEqual(ri["status"], "identity")
        # load.total L/L=1 degenerate constant one with validity retained
        rdeg = _R_qstep("load.total", L, self.comps["load.total"]["V"],
                        self._spec("load.total"), self.ctx, "N_L")
        self.assertEqual(rdeg["status"], "degenerate")
        self.assertTrue(np.all(rdeg["X_tilde"][rdeg["V_tilde"]] == 1.0))
        self.assertTrue(np.array_equal(rdeg["V_tilde"],
                                       self.comps["load.total"]["V"]))
        cr = TT.restore_treatment("N_L", "load.total", rdeg["X_tilde"],
                                  rdeg["refs"], rdeg["V_tilde"])
        np.testing.assert_allclose(cr["X"], L, atol=1e-5)
        # events/geometry/window summaries/loading rate not applicable
        for cid2 in ("time.first_contact", "contact.centroid",
                     "field.mean", "field.rate_max", "load.rate",
                     "time.contact_duration_map"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_L")
            self.assertEqual(r2["status"], "not_applicable", cid2)
        # missing total reference
        ctx889 = TT.TreatmentContext(sensor=self.sensor,
                                     shared_split_id="split-test")
        rm = _R_qstep("field.full", self.comps["field.full"]["X"],
                      self.comps["field.full"]["V"],
                      self._spec("field.full"), ctx889, "N_L")
        self.assertEqual(rm["status"], "missing_reference")

    def test_N_static_total_degenerate_negative_and_recovery(self):
        cid = "field.mean"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        X = np.abs(X) + 0.1
        r = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_static_total")
        self.assertEqual(r["status"], "applied")
        u = X.sum(axis=(2, 3))
        np.testing.assert_allclose(r["refs"]["u"], u, atol=1e-5)
        np.testing.assert_allclose(r["X_tilde"], X / u[:, :, None, None],
                                   atol=1e-5)
        chk = TT.physical_restoration_check(r, X, V)
        self.assertLess(chk["max_abs_error"], 1e-4)
        self.assertTrue(chk["exact"])
        # constant zero map -> degenerate zero, validity retained
        X0 = np.zeros_like(X)
        r0 = _R_qstep(cid, X0, V, self._spec(cid), self.ctx,
                      "N_static_total")
        self.assertEqual(r0["status"], "degenerate")
        self.assertTrue(np.all(r0["X_tilde"] == 0))
        self.assertTrue(np.array_equal(r0["V_tilde"], V))
        self.assertTrue(np.all(r0["refs"]["group_degenerate_zero"]))
        # negative values -> not applicable
        Xn = X.copy(); Xn[0, 0, 0, 0] = -1.0
        rn = _R_qstep(cid, Xn, V, self._spec(cid), self.ctx,
                      "N_static_total")
        self.assertEqual(rn["status"], "not_applicable")
        # non-static object not applicable
        for cid2 in ("field.full", "load.total", "mask.contact",
                     "time.first_contact"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_static_total")
            self.assertEqual(r2["status"], "not_applicable", cid2)

    def test_N_r_coordinate_affine_and_moment_transform(self):
        # default r0=0, D=I -> identity
        cid = "dist.cop"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        ri = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_r")
        self.assertEqual(ri["status"], "identity")
        origin = np.array([0.1, -0.2])
        D = np.array([2.0, 0.5])
        Dm = np.diag(D)
        params = {"origin": origin, "scale": D}
        c = X.copy()
        r = _R_qstep(cid, c, V, self._spec(cid), self.ctx, "N_r", params)
        self.assertEqual(r["status"], "applied")
        expected = (c - origin[None, None, None, :]) / D[None, None, None, :]
        np.testing.assert_allclose(r["X_tilde"], expected, atol=1e-5)
        cr = TT.restore_treatment("N_r", cid, r["X_tilde"], r["refs"],
                                  r["V_tilde"])
        np.testing.assert_allclose(cr["X"], c, atol=1e-5)
        self.assertTrue(cr["exact"])
        # central second moment K_tilde = D^-1 K D^-T
        cidm = "dist.load_moment"
        K = self.comps[cidm]["X"]
        Dinv = np.linalg.inv(Dm)
        rm = _R_qstep(cidm, K, self.comps[cidm]["V"],
                      self._spec(cidm), self.ctx, "N_r", params)
        self.assertEqual(rm["status"], "applied")
        expected_K = np.einsum("ai,...ab,bj->...ij", Dinv, K, Dinv)
        np.testing.assert_allclose(rm["X_tilde"], expected_K, atol=1e-4)
        crK = TT.restore_treatment("N_r", cidm, rm["X_tilde"], rm["refs"],
                                   rm["V_tilde"])
        np.testing.assert_allclose(crK["X"], K, atol=1e-3)
        # spatial field: coordinate transform changes metadata only, numeric
        # values / areas unchanged
        rs = _R_qstep("field.full", self.comps["field.full"]["X"],
                      self.comps["field.full"]["V"],
                      self._spec("field.full"), self.ctx, "N_r", params)
        self.assertEqual(rs["status"], "applied")
        self.assertFalse(rs["meta"]["numeric_change"])
        self.assertFalse(rs["meta"]["effective_input_intervention"])
        np.testing.assert_array_equal(rs["X_tilde"],
                                      self.comps["field.full"]["X"])
        # non-coordinate non-spatial component not applicable
        rlt = _R_qstep("load.total", self.comps["load.total"]["X"],
                       self.comps["load.total"]["V"],
                       self._spec("load.total"), self.ctx, "N_r")
        self.assertEqual(rlt["status"], "not_applicable")
        # singular D error
        with self.assertRaises(ValueError):
            _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_r",
                     {"origin": [0.0, 0.0], "scale": [0.0, 1.0]})

    def test_N_z_axis_rules_valid_elements_degenerate_and_not_applicable(self):
        # spatiotemporal field per sample/foot over T,H,W valid elements
        cid = "field.full"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        V = V.copy()
        V[0, 0, 0, 0, 0] = False
        X_bad = X.copy(); X_bad[0, 0, 0, 0, 0] = 1e6
        r = _R_qstep(cid, X_bad, V, self._spec(cid), self.ctx, "N_z")
        self.assertEqual(r["status"], "applied")
        self.assertEqual(r["refs"]["mu"].shape, (self.N, 2))
        self.assertEqual(r["refs"]["axis_mode"], "spatiotemporal_field")
        mu0 = X_bad[0][V[0]].mean()  # foot0 only? build per foot
        vals = X_bad[0, :, 0][V[0, :, 0]]
        np.testing.assert_allclose(r["refs"]["mu"][0, 0],
                                   vals.mean(), atol=1e-5)
        np.testing.assert_allclose(r["refs"]["sigma"][0, 0],
                                   vals.std(), atol=1e-5)
        # sigma_eps rule
        self.assertTrue(np.all(r["refs"]["sigma_eps"] >=
                               r["refs"]["sigma"]))
        chk = TT.physical_restoration_check(r, X_bad, V)
        self.assertLess(chk["max_abs_error"], 1e-4)
        # static field per sample/foot over spatial H,W
        cid2 = "field.mean"
        Xs, Vs = self.comps[cid2]["X"], self.comps[cid2]["V"]
        rs = _R_qstep(cid2, Xs, Vs, self._spec(cid2), self.ctx, "N_z")
        self.assertEqual(rs["status"], "applied")
        self.assertEqual(rs["refs"]["axis_mode"], "static_field")
        vals = Xs[1, 0][Vs[1, 0]]
        np.testing.assert_allclose(rs["refs"]["mu"][1, 0], vals.mean(),
                                   atol=1e-5)
        np.testing.assert_allclose(rs["refs"]["sigma"][1, 0], vals.std(),
                                   atol=1e-5)
        # time curve per foot over whole curve's valid elements (T*R)
        cid3 = "load.region"
        Xc, Vc = self.comps[cid3]["X"], self.comps[cid3]["V"]
        rc = _R_qstep(cid3, Xc, Vc, self._spec(cid3), self.ctx, "N_z")
        self.assertEqual(rc["status"], "applied")
        self.assertEqual(rc["refs"]["axis_mode"], "time_curve")
        vals = Xc[0, :, 1, :][Vc[0, :, 1, :]]
        np.testing.assert_allclose(rc["refs"]["mu"][0, 1], vals.mean(),
                                   atol=1e-5)
        np.testing.assert_allclose(rc["refs"]["sigma"][0, 1],
                                   vals.std(), atol=1e-5)
        # constant static field -> degenerate zero output, validity retained
        Xconst = np.ones_like(Xs)
        Xconst[:, 0] *= 2.0
        Xconst[:, 1] *= 3.0
        rdeg = _R_qstep(cid2, Xconst, Vs, self._spec(cid2), self.ctx, "N_z")
        self.assertEqual(rdeg["status"], "degenerate")
        self.assertTrue(np.all(rdeg["X_tilde"] == 0))
        self.assertTrue(np.array_equal(rdeg["V_tilde"], Vs))
        np.testing.assert_allclose(rdeg["refs"]["sigma"], 0.0)
        np.testing.assert_allclose(rdeg["refs"]["sigma_eps"], 1e-6)
        cr = TT.restore_treatment("N_z", cid2, rdeg["X_tilde"],
                                  rdeg["refs"], rdeg["V_tilde"])
        np.testing.assert_allclose(cr["X"], Xconst, atol=1e-6)
        # low-dim per-foot scalar component -> degenerate (scalar group)
        cid4 = "time.contact_duration_foot"
        Xd, Vd = self.comps[cid4]["X"], self.comps[cid4]["V"]
        rd = _R_qstep(cid4, Xd, Vd, self._spec(cid4), self.ctx, "N_z")
        self.assertEqual(rd["status"], "degenerate")
        self.assertEqual(rd["refs"]["axis_mode"], "lowdim_foot_scalar")
        self.assertTrue(np.all(rd["X_tilde"] == 0))
        # binary / event not applicable
        for cid5 in ("mask.contact", "time.first_contact",
                     "bilateral.event_diff"):
            r5 = _R_qstep(cid5, self.comps[cid5]["X"], self.comps[cid5]["V"],
                          self._spec(cid5), self.ctx, "N_z")
            self.assertEqual(r5["status"], "not_applicable", cid5)
        # low-dim vector axis rule metadata check
        info = TT._zscore_axes(np.zeros((2, 2, 3)), "lowdim_foot_vector")
        self.assertEqual(info["group_axes"], (0, 1))
        self.assertEqual(info["reduce_axes"], (2,))
        info2 = TT._zscore_axes(np.zeros((2, 4)), "lowdim_sample_vector")
        self.assertEqual(info2["reduce_axes"], (1,))

    def _event_fixture(self):
        N, T = 4, 11
        M = np.zeros((N, T, 2), dtype=bool)
        M[0, 2:7, 0] = True                    # complete single event
        # sample 0 foot1 no contact
        M[1, 2:5, 0] = True; M[1, 6:9, 0] = True   # multi-contact
        M[1, 3:6, 1] = True                    # complete single
        M[2, 0:6, 0] = True                    # touches start -> truncated
        M[2, 4:11, 1] = True                   # touches end -> truncated
        M[3, 5, 0] = True                      # single frame zero duration
        # sample 3 foot1 no contact
        ev = TT.complete_event_intervals_from_mask(M, hz=10.0)
        ev["T"] = T
        return M, ev, N, T

    def test_complete_event_intervals_reason_rules(self):
        M, ev, N, T = self._event_fixture()
        reason = ev["invalid_reason_code"]
        valid = ev["valid"]
        self.assertTrue(valid[0, 0])
        self.assertEqual(reason[0, 0], 0)
        self.assertFalse(valid[0, 1])
        self.assertEqual(reason[0, 1], 1)
        self.assertFalse(valid[1, 0])
        self.assertEqual(reason[1, 0], 2)
        self.assertTrue(valid[1, 1])
        self.assertFalse(valid[2, 0])
        self.assertEqual(reason[2, 0], 4)
        self.assertFalse(valid[2, 1])
        self.assertEqual(reason[2, 1], 4)
        self.assertFalse(valid[3, 0])
        self.assertEqual(reason[3, 0], 3)
        self.assertAlmostEqual(ev["t_on"][0, 0], 0.2)
        self.assertAlmostEqual(ev["durations"][0, 0], 0.4)
        self.assertEqual(ev["i0"][0, 0], 2)
        self.assertEqual(ev["i1"][0, 0], 6)

    def test_N_tau_complete_phase_validation_and_restore_approximate(self):
        M, ev, N, T = self._event_fixture()
        rng = np.random.RandomState(7)
        X = rng.rand(N, T, 2, 2, 2).astype(np.float32) + 0.1
        for h in range(2):
            for w in range(2):
                X[0, :, 0, h, w] = np.arange(T, dtype=np.float32)
        V = np.ones_like(X, dtype=bool)
        V[0, 4, 0, 0, 0] = False
        spec = {"output_config": "spatiotemporal_field", "kind": "continuous",
                "shape": list(X.shape[1:]), "unit": "unit"}
        ctx = TT.TreatmentContext(sensor=self.sensor, event_intervals=ev,
                                  phase_steps=16, hz=10.0, dt=0.1,
                                  shared_split_id="split-test")
        r = _R_qstep("field.full", X, V, spec, ctx, "N_tau")
        self.assertEqual(r["status"], "applied")
        self.assertEqual(r["X_tilde"].shape, (N, 16, 2, 2, 2))
        refs = r["refs"]
        self.assertEqual(refs["phase_steps"], 16)
        self.assertTrue(refs["phase_intervals_valid"][0, 0])
        self.assertFalse(refs["phase_intervals_valid"][0, 1])
        self.assertEqual(refs["phase_invalid_reason_code"][0, 1], 1)
        self.assertEqual(refs["phase_invalid_reason_code"][1, 0], 2)
        self.assertEqual(refs["phase_invalid_reason_code"][2, 0], 4)
        self.assertEqual(refs["phase_invalid_reason_code"][3, 0], 3)
        # multi-contact/no-contact/truncated/zero-duration: V all false,
        # never filled or longest-run selected
        for (n, f) in [(0, 1), (1, 0), (2, 0), (2, 1), (3, 0), (3, 1)]:
            self.assertFalse(bool(r["V_tilde"][n, :, f].any()))
            self.assertTrue(np.all(r["X_tilde"][n, :, f] == 0))
        # valid event linear trend resampled on tau grid
        tau = np.linspace(0.0, 1.0, 16)
        expected = 2.0 + 4.0 * tau
        vmask_lin = r["V_tilde"][0, :, 0, 0, 0]
        np.testing.assert_allclose(r["X_tilde"][0, :, 0, 0, 0][vmask_lin],
                                   expected[vmask_lin], atol=1e-4)
        # validity at phase points bracketing an invalid source frame removed
        self.assertFalse(bool(r["V_tilde"][0, 4, 0, 0, 0]))
        self.assertTrue(bool(r["V_tilde"][0, 0, 0, 0, 0]))
        self.assertFalse(bool(r["V_tilde"][0, 0, 1].any()))
        # approximate restoration, only event interval restored
        self.assertFalse(r["restore"]["exact"])
        self.assertTrue(r["restore"]["approximate"])
        cr = TT.restore_treatment("N_tau", "field.full", r["X_tilde"],
                                  r["refs"], r["V_tilde"])
        self.assertFalse(cr["exact"])
        self.assertTrue(cr["approximate"])
        self.assertEqual(cr["X"].shape, X.shape)
        self.assertTrue(np.all(cr["V"][0, 7:, 0] == False))  # outside event
        mcmp = cr["V"][0, 2:7, 0] & V[0, 2:7, 0] & cr["V"][0, 2:7, 0]
        # compare only restored-valid event-interval elements
        mcmp_c = cr["V"][0, 2:7, 0] & V[0, 2:7, 0]
        self.assertTrue(bool(mcmp_c.any()))
        np.testing.assert_allclose(
            cr["X"][0, 2:7, 0][mcmp_c],
            X[0, 2:7, 0][mcmp_c], atol=1e-4)
        # missing event reference
        ctx_none = TT.TreatmentContext(sensor=self.sensor,
                                       shared_split_id="split-test")
        rm = _R_qstep("field.full", X, V, spec, ctx_none, "N_tau")
        self.assertEqual(rm["status"], "missing_reference")
        # structural not applicable (binary / non-time map)
        rb = _R_qstep("mask.contact", self.comps["mask.contact"]["X"],
                      self.comps["mask.contact"]["V"],
                      self._spec("mask.contact"), ctx, "N_tau")
        self.assertEqual(rb["status"], "not_applicable")
        rn = _R_qstep("field.mean", self.comps["field.mean"]["X"],
                      self.comps["field.mean"]["V"],
                      self._spec("field.mean"), ctx, "N_tau")
        self.assertEqual(rn["status"], "not_applicable")

    def test_N_time_rel_absolute_interval_and_invalid_events(self):
        M, ev, N, T = self._event_fixture()
        ctx = TT.TreatmentContext(sensor=self.sensor, event_intervals=ev,
                                  hz=10.0, dt=0.1,
                                  shared_split_id="split-test")
        # absolute time: peak_time_foot [N,2]
        cid = "time.peak_time_foot"
        X = np.arange(N * 2, dtype=np.float32).reshape(N, 2) * 0.1
        V = np.ones((N, 2), dtype=bool)
        spec = {"output_config": "low_dim", "kind": "event_time",
                "shape": [2], "unit": "s"}
        r = _R_qstep(cid, X, V, spec, ctx, "N_time_rel")
        self.assertEqual(r["status"], "applied")
        self.assertTrue(bool(r["V_tilde"][0, 0]))
        self.assertFalse(bool(r["V_tilde"][0, 1]))
        self.assertFalse(bool(r["V_tilde"][1, 0]))
        t_on = ev["t_on"]; D = ev["durations"]
        np.testing.assert_allclose(
            r["X_tilde"][0, 0], (X[0, 0] - t_on[0, 0]) / D[0, 0],
            atol=1e-5)
        cr = TT.restore_treatment("N_time_rel", cid, r["X_tilde"], r["refs"],
                                  r["V_tilde"])
        self.assertTrue(cr["exact"])
        np.testing.assert_allclose(cr["X"][0, 0], X[0, 0], atol=1e-5)
        # interval: region_load_diff [N,2,K]
        cid2 = "time.region_load_diff"
        X2 = np.arange(N * 2 * 2, dtype=np.float32).reshape(N, 2, 2) * 0.05
        V2 = np.ones((N, 2, 2), dtype=bool)
        spec2 = {"output_config": "low_dim", "kind": "event_time",
                 "shape": [2, 2], "unit": "s"}
        r2 = _R_qstep(cid2, X2, V2, spec2, ctx, "N_time_rel")
        self.assertEqual(r2["status"], "applied")
        np.testing.assert_allclose(
            r2["X_tilde"][0, 0], X2[0, 0] / D[0, 0], atol=1e-5)
        self.assertFalse(bool(r2["V_tilde"][0, 1].any()))
        cr2 = TT.restore_treatment("N_time_rel", cid2, r2["X_tilde"],
                                   r2["refs"], r2["V_tilde"])
        np.testing.assert_allclose(cr2["X"][0, 0], X2[0, 0], atol=1e-5)
        # missing event reference / structural not applicable
        ctx_none = TT.TreatmentContext(sensor=self.sensor,
                                       shared_split_id="split-test")
        rm = _R_qstep(cid, X, V, spec, ctx_none, "N_time_rel")
        self.assertEqual(rm["status"], "missing_reference")
        for other in ("bilateral.event_diff", "time.contact_duration_foot",
                      "load.total"):
            o = self.comps[other]
            ro = _R_qstep(other, o["X"], o["V"], o["spec"], ctx,
                          "N_time_rel")
            self.assertEqual(ro["status"], "not_applicable", other)

    def test_N_w_recorded_weight_control(self):
        cid = "field.full"
        X, V = self.comps[cid]["X"], self.comps[cid]["V"]
        r = _R_qstep(cid, X, V, self._spec(cid), self.ctx, "N_w")
        self.assertEqual(r["status"], "applied")
        w = self.ctx.weight_by_sample.astype(np.float64)
        np.testing.assert_allclose(r["X_tilde"], X / w[:, None, None, None,
                                                        None], atol=1e-5)
        self.assertTrue(r["meta"]["separate_from_signal_reference_s"])
        self.assertEqual(r["meta"]["weight_unit_recorded"], "N")
        self.assertIn("output_unit", r["meta"])
        chk = TT.physical_restoration_check(r, X, V)
        self.assertLess(chk["max_abs_error"], 1e-4)
        # missing weight never substituted by s
        ctx_s_only = TT.TreatmentContext(
            sensor=self.sensor, reference=self.reference,
            shared_split_id="split-test")
        rm = _R_qstep(cid, X, V, self._spec(cid), ctx_s_only, "N_w")
        self.assertEqual(rm["status"], "missing_reference")
        # degree 0 identity
        ri = _R_qstep("dist.relative", self.comps["dist.relative"]["X"],
                      self.comps["dist.relative"]["V"],
                      self._spec("dist.relative"), self.ctx, "N_w")
        self.assertEqual(ri["status"], "identity")
        # binary/event not applicable
        for cid2 in ("mask.contact", "time.first_contact"):
            r2 = _R_qstep(cid2, self.comps[cid2]["X"], self.comps[cid2]["V"],
                          self._spec(cid2), self.ctx, "N_w")
            self.assertEqual(r2["status"], "not_applicable", cid2)
        # partial missing weight locally invalid, not zero-filled
        ctx_p = TT.TreatmentContext(
            sensor=self.sensor, weight_by_sample=[70.0, np.nan, 80.0, 60.0],
            weight_unit="N", shared_split_id="split-test")
        rp = _R_qstep(cid, X, V, self._spec(cid), ctx_p, "N_w")
        self.assertEqual(rp["status"], "applied")
        self.assertFalse(bool(rp["V_tilde"][1].any()))
        self.assertTrue(np.all(rp["X_tilde"][1] == 0))

    def test_all_45_properties_legacy_and_amplitude_degree_validation(self):
        defaults = TC.component_catalog_ids(self.cfg)
        self.assertEqual(len(defaults), 45)
        for cid in defaults:
            prop = TT.component_properties(cid)
            self.assertIn("amplitude_degree", prop)
            rec = TT.amplitude_degree_record(cid)
            self.assertEqual(rec["component_id"], cid)
            self.assertEqual(rec["definition"], "phi_k(aF)=a^{d_k} phi_k(F) for a>0")
        # N0 identity on all 45 components including legacy norm.*
        for cid in defaults:
            item = self.comps[cid]
            r = _R_qstep(cid, item["X"], item["V"], item["spec"],
                         self.ctx, "N0")
            self.assertEqual(r["status"], "identity", cid)
            np.testing.assert_array_equal(r["X_tilde"], item["X"])
            np.testing.assert_array_equal(r["V_tilde"], item["V"])
            self._assert_contract_meta(r, cid, "N0")
        # amplitude homogeneity numeric validation on key components
        X = (self.X_raw + 0.1).astype(np.float32)
        for cid, expect in (("field.full", 1), ("load.total", 1),
                            ("load.region", 1), ("load.peak", 1),
                            ("field.mean", 1), ("field.integral", 1),
                            ("field.diff", 1), ("field.rate_max", 1),
                            ("load.rate", 1), ("dist.relative", 0),
                            ("dist.region_ratio", 0), ("dist.cop", 0),
                            ("dist.load_moment", 0),
                            ("dist.cop_velocity", 0), ("dist.rate", 0),
                            ("bilateral.sum", 1), ("bilateral.diff", 1),
                            ("bilateral.asymmetry", 0)):
            out = TT.validate_amplitude_degree(cid, X, self.sensor,
                                               config=self.cfg, a=2.0)
            self.assertEqual(out["amplitude_degree"], expect, cid)
            self.assertTrue(out["matched"], f"{cid}: {out}")
        # threshold/binary/event components not mechanically homogeneous
        for cid in ("mask.contact", "area.contact", "contact.centroid",
                    "time.first_contact", "time.peak_time_foot"):
            out = TT.validate_amplitude_degree(cid, X, self.sensor,
                                               config=self.cfg, a=2.0)
            self.assertFalse(out["applicable"], cid)
            self.assertIsNone(out["amplitude_degree"], cid)
        # contract metadata presence across a representative matrix
        for cid in ("field.full", "dist.cop", "mask.contact",
                    "load.total", "time.peak_time_foot"):
            for tid in ("N0", "N_s", "N_B", "N_H", "N_L",
                        "N_static_total", "N_r", "N_z", "N_w"):
                item = self.comps[cid]
                r = _R_qstep(cid, item["X"], item["V"], item["spec"],
                             self.ctx, tid)
                self._assert_contract_meta(r, cid, tid)


class TestStage2PipelineAndReferenceAnalysis(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _config()
        cls.sensor = _make_sensor(H=4, W=4, hz=30.0, theta=0.5)
        cls.sensor["hz"] = 30.0
        rng = np.random.RandomState(11)
        cls.N, cls.T = 16, 6
        cls.X_raw = (rng.rand(cls.N, cls.T, 2, 4, 4).astype(np.float32) + 0.2)
        cls.ids = ["field.full", "load.total", "dist.cop",
                   "field.mean", "dist.relative", "mask.contact",
                   "time.peak_time_foot"]
        cls.comps, cls.refs = TC.compute_components(
            cls.X_raw, cls.sensor, config=cls.cfg, component_ids=cls.ids)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cache_dir = os.path.join(cls.tmp.name, "Synthetic_components")
        os.makedirs(os.path.join(cls.cache_dir, "components"))
        for cid, item in cls.comps.items():
            d = os.path.join(cls.cache_dir, "components", cid.replace("/", "_"))
            os.makedirs(d)
            np.save(os.path.join(d, "X.npy"), item["X"])
            np.save(os.path.join(d, "V.npy"), item["V"].astype(np.uint8))
        TC.save_sensor_meta_npz(os.path.join(cls.cache_dir, "sensor.npz"),
                                cls.sensor)
        cls.y = np.tile(np.arange(2), cls.N // 2)
        cls.domains = np.array(["S1"] * 8 + ["S2"] * 8)
        cls.sessions = np.array(
            [f"S1s{i // 2}" for i in range(8)] +
            [f"S2s{i // 2}" for i in range(8)])
        np.savez(os.path.join(cls.cache_dir, "meta.npz"), y=cls.y,
                 session=cls.sessions, domain=cls.domains)
        np.savez(os.path.join(cls.cache_dir, "refs.npz"), **{
            k: np.asarray(v) for k, v in cls.refs.items()
            if not isinstance(v, str)})
        manifest = {
            "cache_version": 2, "dataset": "Synthetic",
            "base_dataset": "Synthetic", "task_type": "tactile_components",
            "schema": {"version": 2, "meta_file": "meta.npz",
                       "sensor_file": "sensor.npz", "refs_file": "refs.npz",
                       "component_files": "components/<id>/{X.npy,V.npy}"},
            "source_cache": {"dir": None, "environments": ["S1", "S2"],
                             "num_classes": 2, "classes": ["a", "b"]},
            "n_windows": cls.N,
            "config": {"hz": 30.0, "T": cls.T,
                       "component_config": cls.cfg["component_config"]},
            "sensor_layout": TC.sensor_manifest_entry(cls.sensor),
            "components": {}, "selected_components": cls.ids,
            "physical_groups": {},
        }
        for cid, item in cls.comps.items():
            sp = dict(item["spec"])
            sp["path"] = os.path.join("components", cid.replace("/", "_"))
            sp["X_file"] = "X.npy"; sp["V_file"] = "V.npy"
            sp["shape"] = list(item["X"].shape[1:])
            manifest["components"][cid] = sp
        with open(os.path.join(cls.cache_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)
        cls.cache = TC.ComponentCache(cls.cache_dir)
        cls.split_spec = splits.build_shared_split_spec(
            "Synthetic", cls.cache.meta, env_names=["S1", "S2"],
            holdout_fraction=0.25, trial_seed=0)
        cls.split_file = os.path.join(cls.tmp.name, "split.json")
        splits.save_split_spec(cls.split_file, cls.split_spec)
        cls.B = (rng.rand(2, 4, 4).astype(np.float32) + 0.5)
        cls.reference = SR.build_reference_object(
            cls.B, sensor=cls.sensor, source={"dataset": "Synthetic"},
            condition={"subject": "S1"}, hz=30.0,
            units={"field": "unit", "s": "unit"})
        cls.reference["reference_id"] = "ref_S1"
        cls.reference["recording_id"] = "recS1"
        cls.reference["subject"] = "S1"
        cls.reference["wear_condition"] = "d1"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prepare_schema_extension_compatible(self):
        # attach reference bundle with mapping to a copy of synthetic cache
        with tempfile.TemporaryDirectory() as td:
            cd = os.path.join(td, "cache")
            os.system(f"cp -r {self.cache_dir} {cd}")
            att = SR.attach_references_to_component_cache(
                cd, [self.reference], protocol_note="direct_loso")
            man = att["manifest"]
            self.assertEqual(man["cache_version"], 2)
            self.assertIn("stage1_reference_objects", json.dumps(
                man["schema"].get("stage2_object_schema", {})))
            self.assertEqual(man["static_references"]["n_valid_references"],
                             1)
            self.assertIn("objects", man["static_references"])
            self.assertTrue(man["static_references"][
                "independent_static_objects"])
            self.assertEqual(man["static_references"]["mapping_summary"][
                "n_samples"], self.N)
            self.assertTrue(os.path.exists(os.path.join(
                cd, "static_references.json")))
            self.assertTrue(os.path.exists(os.path.join(
                cd, "static_reference_mapping.json")))
            # existing components and legacy spec untouched
            self.assertEqual(len(TC.ComponentCache(cd).component_ids),
                             len(self.ids))
            self.assertIn("norm.zscore_field",
                          json.dumps(self.cfg["default_components"]))

    def test_generate_treated_cache_and_skip_missing(self):
        with tempfile.TemporaryDirectory() as td:
            res = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_z",
                os.path.join(td, "nz"), shared_split_id="split-test")
            self.assertTrue(res["written"])
            self.assertEqual(res["status"], "applied")
            tc = TC.ComponentCache(os.path.join(td, "nz"))
            m = tc.manifest
            self.assertEqual(m["cache_version"], 2)
            self.assertIn("stage2_treatment_objects", m["schema"])
            self.assertIn("treatment", m)
            self.assertEqual(m["treatment"]["treatment_id"], "N_z")
            self.assertEqual(m["treatment"]["shared_split_id"], "split-test")
            self.assertIn("removed_quantity_files",
                          m["schema"])
            self.assertIn("removed_quantities", m["treatment"])
            sp = tc.spec("field.full")
            self.assertTrue(sp["is_treatment_result"])
            self.assertEqual(sp["treatment_id"], "N_z")
            self.assertIn("recovery_relation", sp)
            self.assertIn("source_component_spec", sp)
            # restore via loader
            loaded = S2.load_treated_result_from_cache(tc, "field.full")
            self.assertEqual(loaded["status"], "applied")
            self.assertIn("mu", loaded["refs"])
            X, V = tc.get_component("field.full")
            self.assertEqual(V.shape, X.shape)
            self.assertTrue(np.all(X[~V] == 0))
            # missing reference skips without writing fabricated output
            res_miss = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(td, "nb_miss"), shared_split_id="split-test")
            self.assertFalse(res_miss["written"])
            self.assertEqual(res_miss["status"], "missing_reference")
            self.assertIsNone(res_miss["result"]["X_tilde"])
            # not applicable binary baseline skips too
            res_na = S2.generate_treated_component_cache(
                self.cache, "mask.contact", "N_B",
                os.path.join(td, "mask_nb"), reference=self.reference)
            self.assertFalse(res_na["written"])
            self.assertEqual(res_na["status"], "not_applicable")
            # works with explicit reference
            res_ref = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(td, "nb_ref"), reference=self.reference,
                shared_split_id="split-test")
            self.assertTrue(res_ref["written"])
            self.assertEqual(res_ref["status"], "applied")
            self.assertTrue(res_ref["manifest"]["static_references"][
                "objects"])

    def test_encoder_retraining_outer_fold_source_only(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "enc")
            info = S2.train_component_encoder_fold(
                self.cache, "field.full", self.split_spec, 0, out,
                latent_dim=4, epochs=1, max_steps=1, batch_size=4,
                max_train=6, max_val=2, seed=0, device="cpu")
            idx = json.load(open(os.path.join(out, "index.json")))
            self.assertTrue(idx["formal_loso"])
            self.assertEqual(idx["training_mode"], "loso_fold")
            self.assertEqual(idx["fold"], 0)
            self.assertTrue(idx["encoder_retrained"])
            self.assertFalse(idx["leaks_test_env"])
            self.assertEqual(idx["split_hash"], self.split_spec["hash"])
            test_env0 = int(self.split_spec["folds"][0]["test_env"])
            env_name0 = self.split_spec["envs"][test_env0]["env_name"]
            self.assertEqual(idx["test_env"], test_env0)
            self.assertEqual(idx["test_env_name"], env_name0)
            self.assertEqual(idx["excluded_test_env_name"], env_name0)
            # returned train/val exclude all test-env indices
            test_env = int(self.split_spec["folds"][0]["test_env"])
            test_all = set(self.split_spec["envs"][test_env]["in_indices"]) | \
                set(self.split_spec["envs"][test_env]["out_indices"])
            self.assertFalse(set(info["train_idx"]) & test_all)
            self.assertFalse(set(info["val_idx"]) & test_all)
            ck = torch_load_safe(os.path.join(out, "encoder_field.full.pt"))
            self.assertTrue(ck["encoder_retrained"])
            self.assertEqual(ck["tracking"]["training_mode"], "loso_fold")
            # tampered leak check raises
            fold = self.split_spec["folds"][0]
            with self.assertRaises(ValueError):
                S2._check_fold_indices_no_leak(
                    self.split_spec, fold, [test_env and sorted(test_all)[0]],
                    fold["val"], fold["test"])

    def test_compare_before_after_outputs_fields_and_tracking(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "cmp")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(out, "treated_cache"), reference=self.reference,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(out, "treated_cache"))
            rf = np.arange(self.N, dtype=np.float32)[:, None]
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N_B", self.split_spec, out,
                split_file=self.split_file, fold_ids=[0],
                probe_families=["linear"], probe_steps=3, epochs=1,
                max_steps=1, batch_size=4, latent_dim=4, max_train=6,
                max_val=2, max_test=4, recovery_steps=2,
                combo_partner_ids=["load.total"], physical_analysis=True,
                max_physical_features=1000, reference_features=rf,
                seed=0, device="cpu")
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertEqual(man["treatment_id"], "N_B")
            self.assertEqual(man["component_id"], "field.full")
            self.assertTrue(man["encoder_retrained"])
            self.assertTrue(man["encoders_retrained"]["before"])
            self.assertTrue(man["encoders_retrained"]["after"])
            self.assertTrue(man["formal_loso"])
            self.assertFalse(man["leaks_test_env"])
            self.assertEqual(man["split_hash"], self.split_spec["hash"])
            self.assertEqual(man["reference"]["treatment_reference"][
                "metadata"]["s"], self.reference["s"])
            self.assertTrue(man["reference"]["reference_control_available"])
            self.assertIn("fold_tracking", man)
            ft = man["fold_tracking"]["0"]
            self.assertTrue(ft["encoder_retrained_before"])
            self.assertTrue(ft["encoder_retrained_after"])
            self.assertFalse(ft["leaks_test_env"])
            self.assertTrue(os.path.exists(os.path.join(
                ft["encoder_after_dir"], "index.json")))
            # all-valid baseline: encoders use the full source fold train/val
            fold = splits.get_fold(self.split_spec, 0)
            train_cap = S2._cap_indices(fold["train"], 6)
            val_cap = S2._cap_indices(fold["val"], 2)
            self.assertEqual(ft["n_train_encoder"], len(train_cap))
            self.assertEqual(ft["n_val_encoder"], len(val_cap))
            self.assertEqual(ft["coverage_train_encoder"], 1.0)
            self.assertEqual(ft["coverage_val_encoder"], 1.0)
            self.assertEqual(ft["encoder_train_indices_hash"],
                             S2._hash_indices(train_cap))
            self.assertEqual(ft["encoder_val_indices_hash"],
                             S2._hash_indices(val_cap))
            self.assertTrue(man["encoders_retrained"][
                "common_evaluable_subset"])
            self.assertTrue(man["encoders_retrained"][
                "train_val_indices_identical_before_after"])
            for role in ("before", "after"):
                edir = os.path.join(out, f"encoders_{role}", "fold0")
                with open(os.path.join(edir, "indices.json")) as f:
                    ent_idx = json.load(f)
                self.assertEqual(ent_idx["train_indices"],
                                 train_cap.tolist())
                self.assertEqual(ent_idx["val_indices"], val_cap.tolist())
                self.assertEqual(ent_idx["n_train_encoder"], len(train_cap))
                self.assertEqual(ent_idx["n_val_encoder"], len(val_cap))
            # CSV headers and required columns
            import csv
            for fn, req in (
                    ("results.csv", ["U_Q_before", "U_Q_after", "delta_U_Q",
                                     "B_cross", "target", "eval_scope"]),
                    ("restoration.csv", ["restore_formula", "max_abs_error",
                                         "removed_quantity_keys", "status"]),
                    ("physical_readout.csv", ["U_Q_before", "U_Q_after",
                                              "delta_U_Q", "feature_dim"]),
                    ("recovery_before_after.csv", ["source_role", "loss",
                                                   "gain_over_none"]),
                    ("combination_changes.csv", ["before_delta_j_given_i",
                                                 "after_delta_j_given_i",
                                                 "delta_change_combo_given_i"]),
                    ("reference_control.csv", ["control", "U_Q", "loss"])):
                rows = list(csv.DictReader(open(os.path.join(out, fn))))
                self.assertGreater(len(rows), 0, fn)
                for col in req:
                    self.assertIn(col, rows[0], f"{fn}:{col}")
            rows = list(csv.DictReader(open(os.path.join(out, "results.csv"))))
            self.assertTrue(any(abs(float(r["delta_U_Q"]) -
                                    (float(r["U_Q_after"]) -
                                     float(r["U_Q_before"]))) < 1e-5
                                for r in rows))
            cross_rows = [r for r in rows if r["eval_scope"] == "cross_test"
                          and r["target"] == "action"]
            self.assertTrue(cross_rows)
            self.assertTrue(all(np.isfinite(float(r["B_cross"]))
                                for r in cross_rows))
            rest = list(csv.DictReader(open(os.path.join(
                out, "restoration.csv"))))
            self.assertTrue(rest[0]["restore_exact"] == "True")
            self.assertLess(float(rest[0]["max_abs_error"]), 1e-4)
            refctrl = list(csv.DictReader(open(os.path.join(
                out, "reference_control.csv"))))
            self.assertTrue(set(r["control"] for r in refctrl) >= {
                "before_only", "after_only", "before_plus_reference",
                "after_plus_reference"})

    def test_encoder_retraining_common_evaluable_subset(self):
        fold = splits.get_fold(self.split_spec, 0)
        train_cap = S2._cap_indices(fold["train"], 6)
        val_cap = S2._cap_indices(fold["val"], 2)
        test_cap = S2._cap_indices(fold["test"], 4)
        refs = {d: self._make_subject_reference(d) for d in ("S1", "S2")}
        kwargs = dict(
            split_file=self.split_file, fold_ids=[0],
            probe_families=["linear"], probe_steps=2, epochs=1,
            max_steps=1, batch_size=4, latent_dim=4,
            max_train=6, max_val=2, max_test=4, recovery_steps=2,
            combo_partner_ids=["load.total"], physical_analysis=True,
            max_physical_features=1000, seed=0, device="cpu")
        # partial after-invalid samples: common evaluable subset excludes
        # them; before/after encoders use the exact same reduced train/val
        missing = {int(train_cap[0]), int(val_cap[0])}
        refs_list = [None if i in missing else refs[self.domains[i]]
                     for i in range(self.N)]
        expected_train = [int(i) for i in train_cap
                          if int(i) not in missing]
        expected_val = [int(i) for i in val_cap
                        if int(i) not in missing]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "partial")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(out, "treated"),
                references_by_sample=refs_list,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(out, "treated"))
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N_B", self.split_spec,
                out, **kwargs)
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertEqual(man["status"], "applied")
            ft = man["fold_tracking"]["0"]
            self.assertEqual(ft["n_train_encoder"], len(expected_train))
            self.assertEqual(ft["n_val_encoder"], len(expected_val))
            self.assertEqual(ft["n_train_encoder"], 5)
            self.assertEqual(ft["n_val_encoder"], 1)
            self.assertAlmostEqual(ft["coverage_train_encoder"],
                                   len(expected_train) / 6.0, places=6)
            self.assertAlmostEqual(ft["coverage_val_encoder"],
                                   len(expected_val) / 2.0, places=6)
            exp_train_hash = S2._hash_indices(expected_train)
            exp_val_hash = S2._hash_indices(expected_val)
            self.assertEqual(ft["encoder_train_indices_hash"],
                             exp_train_hash)
            self.assertEqual(ft["encoder_val_indices_hash"], exp_val_hash)
            self.assertEqual(ft["before_encoder_train_indices_hash"],
                             ft["after_encoder_train_indices_hash"])
            self.assertEqual(ft["before_encoder_val_indices_hash"],
                             ft["after_encoder_val_indices_hash"])
            self.assertTrue(ft["encoder_indices_same_before_after"])
            self.assertEqual(ft["encoder_subset"]["n_train_encoder"], 5)
            self.assertEqual(ft["encoder_subset"]["n_val_encoder"], 1)
            for role in ("before", "after"):
                edir = os.path.join(out, f"encoders_{role}", "fold0")
                with open(os.path.join(edir, "index.json")) as f:
                    idx = json.load(f)
                with open(os.path.join(edir, "config.json")) as f:
                    cfg = json.load(f)
                with open(os.path.join(edir, "indices.json")) as f:
                    ind = json.load(f)
                self.assertEqual(idx["train_indices_hash"], exp_train_hash)
                self.assertEqual(idx["val_indices_hash"], exp_val_hash)
                self.assertEqual(idx["n_train_encoder"], 5)
                self.assertEqual(idx["n_val_encoder"], 1)
                self.assertEqual(cfg["train_indices_hash"], exp_train_hash)
                self.assertEqual(cfg["val_indices_hash"], exp_val_hash)
                self.assertEqual(cfg["n_train_encoder"], 5)
                self.assertEqual(cfg["n_val_encoder"], 1)
                self.assertTrue(cfg["common_evaluable_subset"])
                self.assertEqual(ind["train_indices"], expected_train)
                self.assertEqual(ind["val_indices"], expected_val)
                self.assertNotIn(int(train_cap[0]), ind["train_indices"])
                self.assertNotIn(int(val_cap[0]), ind["val_indices"])
                self.assertFalse(
                    set(ind["train_indices"]) & set(test_cap.tolist()))
            # manifest/config expose encoder subset tracking
            self.assertTrue(man["encoders_retrained"][
                "common_evaluable_subset"])
            self.assertEqual(
                man["encoder_subsets"]["0"]["before_train_indices_hash"],
                exp_train_hash)
            self.assertEqual(
                man["encoder_subsets"]["0"]["after_train_indices_hash"],
                exp_train_hash)
            with open(os.path.join(out, "config.json")) as f:
                cfg_top = json.load(f)
            self.assertEqual(
                cfg_top["encoder_subsets"]["0"]["n_train_encoder"], 5)
            self.assertTrue(cfg_top["encoders_retrained"][
                "common_evaluable_subset"])
            self.assertEqual(cfg_top["evaluability_rule"],
                             man["evaluability_rule"])
            # results CSV rows carry encoder subset counts/hashes/coverage
            import csv
            with open(os.path.join(out, "results.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertTrue(rows)
            for r in rows:
                self.assertEqual(int(r["n_train"]), 5)
                self.assertEqual(int(r["n_train_encoder"]), 5)
                self.assertEqual(int(r["n_val_encoder"]), 1)
                self.assertEqual(r["encoder_train_indices_hash"],
                                 exp_train_hash)
                self.assertEqual(r["encoder_val_indices_hash"],
                                 exp_val_hash)
                self.assertAlmostEqual(float(r["coverage_train_encoder"]),
                                       len(expected_train) / 6.0,
                                       places=6)
                self.assertAlmostEqual(float(r["coverage_val_encoder"]),
                                       len(expected_val) / 2.0,
                                       places=6)
            # combo partner encoder also excludes invalid target samples
            partner_valid = S2.component_sample_validity_mask(
                self.cache, "load.total")
            p_expected_train = [i for i in expected_train
                                if bool(partner_valid[i])]
            p_expected_val = [i for i in expected_val
                              if bool(partner_valid[i])]
            p_edir = os.path.join(out, "encoders_partner_load.total",
                                  "fold0")
            with open(os.path.join(p_edir, "index.json")) as f:
                p_idx = json.load(f)
            self.assertEqual(p_idx["train_indices_hash"],
                             S2._hash_indices(p_expected_train))
            self.assertEqual(p_idx["val_indices_hash"],
                             S2._hash_indices(p_expected_val))
            self.assertNotIn(int(train_cap[0]), p_expected_train)

        # empty common evaluable train subset -> fold skipped, no encoder
        for tag, missing_set, reason_bit in (
                ("empty_train", set(train_cap.tolist()),
                 "no_evaluable_train_samples"),
                ("empty_val", set(val_cap.tolist()),
                 "no_evaluable_val_samples")):
            refs_list = [None if i in missing_set else refs[self.domains[i]]
                         for i in range(self.N)]
            with tempfile.TemporaryDirectory() as td:
                out = os.path.join(td, tag)
                gen = S2.generate_treated_component_cache(
                    self.cache, "field.full", "N_B",
                    os.path.join(out, "treated"),
                    references_by_sample=refs_list,
                    shared_split_id=self.split_spec["hash"])
                self.assertTrue(gen["written"])
                tc = TC.ComponentCache(os.path.join(out, "treated"))
                res = S2.compare_components_before_after(
                    self.cache, tc, "field.full", "N_B", self.split_spec,
                    out, **kwargs)
                man = res["manifest"]
                self.assertEqual(man["status"], "insufficient_data")
                self.assertTrue(man["skipped"])
                self.assertTrue(man["insufficient_data"])
                ft = man["fold_tracking"]["0"]
                self.assertTrue(ft["skipped"])
                self.assertEqual(ft["status"], "insufficient_data")
                self.assertIn(reason_bit, ft["reason"])
                self.assertFalse(ft["encoder_retrained_before"])
                self.assertFalse(ft["encoder_retrained_after"])
                self.assertEqual(ft["n_train_encoder"], 0)
                self.assertEqual(ft["n_val_encoder"], 0)
                self.assertFalse(os.path.exists(os.path.join(
                    out, "encoders_before")))
                self.assertFalse(os.path.exists(os.path.join(
                    out, "encoders_after")))
                self.assertEqual(res["result_rows"], [])
                import csv
                with open(os.path.join(out, "results.csv")) as f:
                    self.assertEqual(list(csv.DictReader(f)), [])

    def test_compare_skips_missing_reference_and_records_status(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "skip")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(td, "treated_cache"))
            self.assertFalse(gen["written"])
            man = S2._write_skipped_outputs(
                out, "Synthetic", "field.full", "N_B", gen["status"],
                gen.get("skipped_reason"), self.split_spec,
                self.cache.cache_dir, None)
            self.assertTrue(man["skipped"])
            self.assertEqual(man["status"], "missing_reference")
            self.assertFalse(man["encoder_retrained"])
            self.assertFalse(man["leaks_test_env"])
            self.assertTrue(os.path.exists(os.path.join(out, "results.csv")))
            self.assertFalse(os.path.exists(os.path.join(
                out, "encoders_before")))

    def test_stage1_reference_object_analysis_and_missing_marking(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "s1")
            res = RA.run_reference_object_analysis(
                self.cache, "field.full", out, self.split_spec,
                split_file=self.split_file, reference=self.reference,
                region_mask=np.asarray(self.sensor["region_masks"][0]),
                region_name="r0", fold_ids=[0], probe_families=["linear"],
                probe_steps=3, epochs=1, max_steps=1, batch_size=4,
                latent_dim=4, max_train=6, max_val=2, max_test=4,
                run_encoder_analysis=True, shared_split_id=self.split_spec["hash"],
                reference_protocol={"setting": SR.SETTING_DIRECT_LOSO})
            st = res["manifest"]["object_status"]
            for nm in ("original", "baseline", "residual", "reference_s",
                       "scale_normalized", "region_H", "region_notH"):
                self.assertTrue(st[nm]["present"], nm)
            self.assertTrue(st["baseline"]["independent_static_object"])
            phys = {r["relation"]: r for r in res["physical_recovery"]}
            self.assertEqual(phys["baseline_plus_residual_to_original"][
                "status"], "applied")
            self.assertLess(phys["baseline_plus_residual_to_original"][
                "max_abs_error"], 1e-4)
            self.assertEqual(phys["region_H_plus_region_notH_to_original"][
                "status"], "applied")
            self.assertAlmostEqual(
                phys["region_H_plus_region_notH_to_original"][
                    "max_abs_error"], 0.0, places=5)
            self.assertEqual(phys["scale_normalized_times_s_power_to_original"][
                "status"], "applied")
            oc = TC.ComponentCache(os.path.join(out, "objects_cache"))
            for nm in ("original", "baseline", "residual", "reference_s",
                       "region_H", "region_notH"):
                self.assertIn(f"stage1__{nm}", oc.component_ids)
            self.assertGreater(res["manifest"]["counts"]["readout"], 0)
            self.assertGreater(res["manifest"]["counts"][
                "combination_increments"], 0)
            self.assertGreater(res["manifest"]["counts"]["recovery"], 0)
            # missing reference: explicitly marked, no zero-filled objects
            out2 = os.path.join(td, "s1_missing")
            res2 = RA.run_reference_object_analysis(
                self.cache, "field.full", out2, self.split_spec,
                fold_ids=[0], run_encoder_analysis=False,
                shared_split_id=self.split_spec["hash"])
            st2 = res2["manifest"]["object_status"]
            self.assertTrue(st2["original"]["present"])
            for nm in ("baseline", "residual", "reference_s",
                       "scale_normalized", "region_H", "region_notH"):
                self.assertFalse(st2[nm]["present"], nm)
                self.assertEqual(st2[nm]["status"], "missing_reference")
            self.assertEqual(res2["physical_recovery"], [])
            oc2 = TC.ComponentCache(os.path.join(out2, "objects_cache"))
            self.assertEqual(oc2.component_ids, ["stage1__original"])

    def test_stage1_mask_binary_not_applicable_baseline_scale(self):
        with tempfile.TemporaryDirectory() as td:
            res = RA.run_reference_object_analysis(
                self.cache, "mask.contact", os.path.join(td, "s1_mask"),
                self.split_spec, reference=self.reference,
                region_mask=np.asarray(self.sensor["region_masks"][0]),
                fold_ids=[0], run_encoder_analysis=False)
            st = res["manifest"]["object_status"]
            self.assertEqual(st["baseline"]["status"], "not_applicable")
            self.assertEqual(st["residual"]["status"], "not_applicable")
            self.assertEqual(st["scale_normalized"]["status"], "not_applicable")
            self.assertEqual(st["reference_s"]["status"], "not_applicable")
            # spatial region split still defined for mask spatial field
            self.assertTrue(st["region_H"]["present"])
            self.assertTrue(st["region_notH"]["present"])

    def _make_subject_reference(self, subject, tag=""):
        r = SR.build_reference_object(
            self.B, sensor=self.sensor, source={"dataset": "Synthetic"},
            condition={"subject": subject}, hz=30.0,
            units={"field": "unit", "s": "unit"})
        r.update({
            "reference_id": f"ref_{subject}{tag}",
            "recording_id": f"rec_{subject}{tag}",
            "subject": subject,
            "wear_condition": None,
            "frame_start": 0,
            "frame_end": 30,
        })
        return r

    def test_checked_mapping_strict_entry_no_single_reference_leak(self):
        with tempfile.TemporaryDirectory() as td:
            cd = os.path.join(td, "cache")
            shutil.copytree(self.cache_dir, cd)
            r = dict(self.reference)
            r.update({
                "reference_id": "ref_S1",
                "recording_id": "rec_ref_s1",
                "subject": "S1",
                "wear_condition": None,
                "condition": {"subject": "S1"},
                "frame_start": 0,
                "frame_end": 30,
            })
            att = SR.attach_references_to_component_cache(cd, [r])
            mp = att["mapping"]
            self.assertEqual(mp["mapping_version"],
                             SR.CHECKED_REFERENCE_MAPPING_VERSION)
            self.assertEqual(mp["status"],
                             SR.CHECKED_REFERENCE_MAPPING_STATUS)
            self.assertTrue(mp["checked_non_overlap"])
            self.assertEqual(mp["n_mapped"], 8)
            self.assertEqual(mp["n_missing_reference"], 8)
            refs, _ = SR.load_reference_bundle(
                os.path.join(cd, "static_references.json"))
            cache_cd = TC.ComponentCache(cd)
            refs_by, rep = SR.resolve_references_for_cache(cache_cd, refs)
            self.assertEqual(rep["n_mapped"], 8)
            for i, ref in enumerate(refs_by):
                if self.domains[i] == "S1":
                    self.assertIsNotNone(ref)
                else:
                    self.assertIsNone(ref)
            # both first-group and second-group entry helpers use the same
            # strict checked mapping logic
            from domainbed.scripts import run_stage2_comparison as RSC
            from domainbed.scripts import analyze_reference_objects as ARO
            bundle = os.path.join(cd, "static_references.json")
            _, by_s2, subj_s2, refs_s2, rep_s2 = \
                RSC._reference_inputs_from_file(bundle, cache_cd)
            _, by_s1, subj_s1, refs_s1, rep_s1 = \
                ARO._reference_inputs(bundle, cache_cd)
            self.assertIsNone(subj_s2)
            self.assertIsNone(subj_s1)
            self.assertEqual([x is not None for x in by_s2],
                             [x is not None for x in by_s1])
            self.assertTrue(all(
                by_s2[i] is None for i in range(self.N)
                if self.domains[i] == "S2"))
            self.assertTrue(rep_s2["mapping_valid"])
            self.assertTrue(rep_s1["mapping_valid"])
            # generating N_s from strict per-sample binding: S2 samples must
            # stay missing_reference and never receive S1's static scale
            out_t = os.path.join(td, "treated")
            gen = S2.generate_treated_component_cache(
                cache_cd, "field.full", "N_s", out_t,
                references_by_sample=by_s2,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(out_t)
            X, V = tc.get_component("field.full", with_valid=True)
            s_valid = np.asarray(gen["result"]["refs"]["s_valid"], dtype=bool)
            s_vals = np.asarray(gen["result"]["refs"]["s"], dtype=float)
            s2_idx = [i for i, d in enumerate(self.domains.tolist())
                      if d == "S2"]
            self.assertTrue(all(not s_valid[i] for i in s2_idx))
            self.assertTrue(all(not V[i].any() for i in s2_idx))
            self.assertTrue(all(np.all(X[i] == 0) for i in s2_idx))
            self.assertNotAlmostEqual(
                float(s_vals[s2_idx[0]]) if np.isfinite(
                    s_vals[s2_idx[0]]) else -1.0,
                float(r["s"]), places=4)
            # missing checked mapping -> all samples missing_reference with
            # explicit reason (no ad-hoc remapping from bundle)
            os.remove(os.path.join(cd, "static_reference_mapping.json"))
            by_miss, rep_miss = SR.prepare_entry_reference_bindings(
                cache_cd, refs)
            self.assertTrue(all(x is None for x in by_miss))
            self.assertFalse(rep_miss["mapping_valid"])
            self.assertIn("checked_reference_mapping", rep_miss["error"])
            self.assertTrue(all(
                s["status"] == "missing_reference"
                for s in rep_miss["statuses"]))
            # stale/outdated version mapping rejected
            bad_mp = dict(mp)
            bad_mp["mapping_version"] = 1
            with open(os.path.join(cd, "static_reference_mapping.json"),
                      "w") as f:
                json.dump(bad_mp, f)
            with self.assertRaises(ValueError):
                SR.load_checked_reference_mapping(cd, references=refs)
            by_bad, rep_bad = SR.prepare_entry_reference_bindings(
                cache_cd, refs)
            self.assertTrue(all(x is None for x in by_bad))
            self.assertFalse(rep_bad["mapping_valid"])

    def test_checked_mapping_dependency_validation_and_entry_rejection(self):
        def _ref():
            r = dict(self.reference)
            r.update({
                "reference_id": "ref_S1",
                "recording_id": "rec_ref_s1",
                "subject": "S1",
                "wear_condition": None,
                "condition": {"subject": "S1"},
                "frame_start": 0,
                "frame_end": 30,
            })
            return r

        def _read_meta(cd):
            z = np.load(os.path.join(cd, "meta.npz"), allow_pickle=True)
            return {k: np.asarray(z[k]).copy() for k in z.files}

        def _write_meta(cd, meta):
            np.savez(os.path.join(cd, "meta.npz"),
                     **{k: np.asarray(v) for k, v in meta.items()})

        def _fresh(td, name, with_source=False):
            cd = os.path.join(td, name)
            shutil.copytree(self.cache_dir, cd)
            src_dir = None
            src_man = None
            if with_source:
                src_dir = os.path.join(td, f"{name}_src")
                os.makedirs(src_dir)
                np.savez(os.path.join(src_dir, "meta.npz"),
                         session=self.sessions.copy())
                src_man = {
                    "dataset": "Synthetic",
                    "input_shape": [self.T, 2, 4, 4],
                    "n_windows": self.N,
                    "config": {"hz": 30.0, "T": self.T,
                               "stride_frames": 3},
                }
                with open(os.path.join(src_dir, "manifest.json"), "w") as f:
                    json.dump(src_man, f)
                mp = os.path.join(cd, "manifest.json")
                with open(mp) as f:
                    man = json.load(f)
                man.setdefault("source_cache", {})["dir"] = src_dir
                with open(mp, "w") as f:
                    json.dump(man, f)
                meta = _read_meta(cd)
                meta["src_index"] = np.arange(self.N, dtype=np.int64)
                _write_meta(cd, meta)
            att = SR.attach_references_to_component_cache(cd, [_ref()])
            refs, _ = SR.load_reference_bundle(
                os.path.join(cd, "static_references.json"))
            return cd, refs, att, src_dir, src_man

        with tempfile.TemporaryDirectory() as td:
            # unchanged cache -> valid; mapping carries dependency metadata
            cd, refs, att, _, _ = _fresh(td, "valid")
            mp = att["mapping"]
            self.assertEqual(mp["mapping_version"],
                             SR.CHECKED_REFERENCE_MAPPING_VERSION)
            self.assertEqual(
                mp["mapping_dependencies"]["schema_version"],
                SR.CHECKED_REFERENCE_MAPPING_DEPENDENCY_VERSION)
            self.assertEqual(
                len(mp["mapping_dependencies"]["sample_dependencies"]),
                self.N)
            self.assertTrue(mp["mapping"][0]["mapped"])
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertTrue(rep["mapping_valid"])
            self.assertEqual(rep["n_mapped"], 8)
            self.assertIsNotNone(by[0])
            # legacy mapping without dependency metadata / old version invalid
            bad = json.loads(json.dumps(mp))
            bad.pop("mapping_dependencies")
            with self.assertRaises(ValueError) as ctx:
                SR.validate_checked_reference_mapping(bad, references=refs)
            self.assertIn("mapping_dependencies", str(ctx.exception))
            bad_path = os.path.join(td, "bad_mapping.json")
            with open(bad_path, "w") as f:
                json.dump(bad, f)
            with self.assertRaises(ValueError):
                SR.load_checked_reference_mapping(
                    cd, references=refs, mapping_path=bad_path)
            bad_old = json.loads(json.dumps(mp))
            bad_old["mapping_version"] = 2
            with self.assertRaises(ValueError):
                SR.validate_checked_reference_mapping(bad_old,
                                                       references=refs)

        # same-length cache rebuild replacing row 0 recording -> invalid
        with tempfile.TemporaryDirectory() as td:
            cd, refs, att, _, _ = _fresh(td, "row0")
            meta = _read_meta(cd)
            self.assertLessEqual(self.N, len(meta["session"]))
            meta["session"] = np.asarray(meta["session"]).astype(
                "U32").copy()
            meta["session"][0] = "rec_ref_s1"
            _write_meta(cd, meta)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("sample row 0", rep["error"])
            self.assertIn("recording_id", rep["error"])
            self.assertIn("rec_ref_s1", rep["error"])
            self.assertTrue(all(x is None for x in by))
            self.assertTrue(all(
                s["status"] == "missing_reference" for s in rep["statuses"]))
            # old mapped conclusion for row 0 is not reused; fresh check
            # classifies it as non_overlap_unverifiable
            mp_new = SR.build_reference_mapping_to_cache(cd, refs)
            self.assertEqual(mp_new["mapping"][0]["status"],
                             "non_overlap_unverifiable")
            self.assertFalse(mp_new["mapping"][0]["mapped"])
            from domainbed.scripts import run_stage2_comparison as RSC
            from domainbed.scripts import analyze_reference_objects as ARO
            bundle = os.path.join(cd, "static_references.json")
            _, by_s2, _, _, rep_s2 = RSC._reference_inputs_from_file(
                bundle, TC.ComponentCache(cd))
            _, by_s1, _, _, rep_s1 = ARO._reference_inputs(
                bundle, TC.ComponentCache(cd))
            self.assertFalse(rep_s2["mapping_valid"])
            self.assertFalse(rep_s1["mapping_valid"])
            self.assertTrue(all(x is None for x in by_s2))
            self.assertTrue(all(x is None for x in by_s1))
            self.assertIn("sample row 0", rep_s2["error"])
            self.assertIn("sample row 0", rep_s1["error"])

        # row order permutation -> invalid
        with tempfile.TemporaryDirectory() as td:
            cd, refs, _, _, _ = _fresh(td, "reorder")
            meta = _read_meta(cd)
            for k, arr in list(meta.items()):
                if arr.ndim >= 1 and len(arr) == self.N:
                    arr = arr.copy()
                    arr[[0, 2]] = arr[[2, 0]]
                    meta[k] = arr
            _write_meta(cd, meta)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("sample row 0", rep["error"])
            self.assertIn("row_order_changed", rep["error"])
            self.assertTrue(all(x is None for x in by))

        # interval information changes or disappears -> invalid
        with tempfile.TemporaryDirectory() as td:
            cd, refs, att, src_dir, src_man = _fresh(
                td, "interval", with_source=True)
            mp = att["mapping"]
            row0 = mp["mapping_dependencies"]["sample_dependencies"][0]
            self.assertTrue(row0["window_frame_interval_available"])
            self.assertEqual(row0["frame_start"], 0)
            self.assertEqual(row0["frame_end"], self.T)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertTrue(rep["mapping_valid"])
            meta0 = _read_meta(cd)
            meta = {k: v.copy() for k, v in meta0.items()}
            meta["src_index"][0] = 1
            _write_meta(cd, meta)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("sample row 0", rep["error"])
            self.assertIn("frame_start", rep["error"])
            self.assertTrue(all(x is None for x in by))
            # interval info missing -> invalid
            meta = {k: v.copy() for k, v in meta0.items()}
            meta.pop("src_index")
            _write_meta(cd, meta)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("sample row 0", rep["error"])
            self.assertIn("frame_start", rep["error"])
            self.assertTrue(all(x is None for x in by))
            # restore intervals; source manifest change invalidates dependency
            _write_meta(cd, {k: v.copy() for k, v in meta0.items()})
            src_man_changed = json.loads(json.dumps(src_man))
            src_man_changed["notes"] = "changed-after-mapping"
            with open(os.path.join(src_dir, "manifest.json"), "w") as f:
                json.dump(src_man_changed, f)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("source_cache_manifest dependency mismatch",
                          rep["error"])
            self.assertIn("notes", rep["error"])
            # restore source manifest; component manifest change invalidates
            with open(os.path.join(src_dir, "manifest.json"), "w") as f:
                json.dump(src_man, f)
            mp_comp = os.path.join(cd, "manifest.json")
            with open(mp_comp) as f:
                comp_man = json.load(f)
            comp_man["config"]["T"] = int(self.T) + 1
            with open(mp_comp, "w") as f:
                json.dump(comp_man, f)
            by, rep = SR.prepare_entry_reference_bindings(
                TC.ComponentCache(cd), refs)
            self.assertFalse(rep["mapping_valid"])
            self.assertIn("component_cache_manifest dependency mismatch",
                          rep["error"])
            self.assertIn("config(changed)", rep["error"])
            self.assertTrue(all(x is None for x in by))

    def test_compare_insufficient_and_partial_missing_reference(self):
        fold = splits.get_fold(self.split_spec, 0)
        train_cap = S2._cap_indices(fold["train"], 6)
        val_cap = S2._cap_indices(fold["val"], 2)
        test_cap = S2._cap_indices(fold["test"], 4)
        refs = {d: self._make_subject_reference(d)
                for d in ("S1", "S2")}
        kwargs = dict(
            split_file=self.split_file, fold_ids=[0],
            probe_families=["linear"], probe_steps=2, epochs=1,
            max_steps=1, batch_size=4, latent_dim=4,
            max_train=6, max_val=2, max_test=4, recovery_steps=2,
            combo_partner_ids=["load.total"], physical_analysis=True,
            max_physical_features=1000, seed=0, device="cpu")
        # all cross-test samples missing reference -> fold skipped with
        # insufficient_data and no finite invented losses
        missing_all = set(map(int, test_cap.tolist()))
        refs_list = [None if i in missing_all else refs[self.domains[i]]
                     for i in range(self.N)]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "all_missing")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(out, "treated"),
                references_by_sample=refs_list,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(out, "treated"))
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N_B", self.split_spec,
                out, **kwargs)
            man = res["manifest"]
            self.assertEqual(man["status"], "insufficient_data")
            self.assertTrue(man["skipped"])
            self.assertTrue(man["insufficient_data"])
            self.assertIn("0", man["insufficient_data_folds"])
            ft = man["fold_tracking"]["0"]
            self.assertTrue(ft["skipped"])
            self.assertEqual(ft["status"], "insufficient_data")
            self.assertEqual(ft["coverage"]["n_eval_evaluable"], 0)
            self.assertEqual(res["result_rows"], [])
            import csv
            with open(os.path.join(out, "results.csv")) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(rows, [])
            self.assertIn("no_evaluable_test_samples",
                          ft["reason"])
        # partial missing: only common before+after evaluable subset is
        # used for readout/training/eval and coverage is reported
        missing_partial = set(map(int, test_cap.tolist()[:2]))
        refs_list = [None if i in missing_partial else refs[self.domains[i]]
                     for i in range(self.N)]
        expected_eval = len(test_cap) - len(missing_partial)
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "partial")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(out, "treated"),
                references_by_sample=refs_list,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(out, "treated"))
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N_B", self.split_spec,
                out, **kwargs)
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertEqual(man["status"], "applied")
            self.assertGreater(len(res["result_rows"]), 0)
            self.assertEqual(
                man["fold_tracking"]["0"]["coverage"]["n_eval_evaluable"],
                expected_eval)
            self.assertEqual(
                man["fold_tracking"]["0"]["coverage"]["n_eval_total"],
                len(test_cap))
            for r in res["result_rows"]:
                if r["eval_scope"] == "cross_test":
                    self.assertEqual(r["n_eval"], expected_eval)
                    self.assertEqual(r["n_eval_evaluable"], expected_eval)
                    self.assertEqual(r["n_eval_total"], len(test_cap))
                    self.assertAlmostEqual(
                        r["coverage_eval"],
                        expected_eval / len(test_cap), places=6)
                else:
                    self.assertEqual(r["n_eval_total"], len(val_cap))
                    self.assertEqual(r["n_eval_evaluable"], len(val_cap))
                    self.assertEqual(r["n_eval"], len(val_cap))
                self.assertEqual(r["n_train_evaluable"],
                                 len(train_cap) - len(
                                     set(train_cap.tolist()) &
                                     missing_partial))
                self.assertEqual(r["n_total"], self.N)
            for r in res["phys_rows"]:
                self.assertEqual(r["n_eval"], expected_eval)
                self.assertEqual(r["n_eval_evaluable"], expected_eval)
                self.assertIn("coverage_eval", r)
            for r in res["recovery_rows"]:
                self.assertEqual(r["n_eval"], expected_eval)
                self.assertIn("n_eval_evaluable", r)
            for r in res["combo_rows"]:
                self.assertIn("n_eval_evaluable", r)
                self.assertEqual(r["n_eval_evaluable"], expected_eval)
            for r in res["restore_rows"]:
                self.assertEqual(r["n_eval_evaluable"], expected_eval)
                self.assertEqual(r["n_eval_total"], len(test_cap))
                self.assertIn("n_valid_elements", r)
        # fully valid baseline behavior preserved
        refs_list = [refs[self.domains[i]] for i in range(self.N)]
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "full_valid")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N_B",
                os.path.join(out, "treated"),
                references_by_sample=refs_list,
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(out, "treated"))
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N_B", self.split_spec,
                out, **kwargs)
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertGreater(len(res["result_rows"]), 0)
            for r in res["result_rows"]:
                expected_full = (len(test_cap)
                                 if r["eval_scope"] == "cross_test"
                                 else len(val_cap))
                self.assertEqual(r["n_eval"], expected_full)
                self.assertEqual(r["n_eval_evaluable"], expected_full)
                self.assertEqual(r["n_eval_total"], expected_full)
                self.assertEqual(r["coverage_eval"], 1.0)
                self.assertTrue(np.isfinite(float(r["R_after_loss"])))

    def test_static_object_independent_readout_no_window_duplication(self):
        with tempfile.TemporaryDirectory() as td:
            res = RA.run_reference_object_analysis(
                self.cache, "field.full", os.path.join(td, "single"),
                self.split_spec, split_file=self.split_file,
                reference=self.reference, fold_ids=[0],
                probe_families=["linear"], probe_steps=2, epochs=1,
                max_steps=1, batch_size=4, latent_dim=4, max_train=6,
                max_val=2, max_test=4, run_encoder_analysis=True,
                shared_split_id=self.split_spec["hash"])
            man = res["manifest"]
            units = man["static_reference_units"]
            self.assertEqual(len(units), 1)
            self.assertEqual(
                man["static_reference_units_summary"][
                    "n_unique_reference_units"], 1)
            self.assertEqual(
                man["static_reference_units_summary"]["total_mapped_windows"],
                self.N)
            self.assertEqual(units[0]["n_mapped_windows"], self.N)
            self.assertEqual(man["static_object_readout_summary"]["status"],
                             "insufficient_data")
            self.assertGreater(len(res["static_readout_rows"]), 0)
            for r in res["static_readout_rows"]:
                self.assertEqual(r["status"], "insufficient_data")
                self.assertIsNone(r["R_loss"])
                self.assertIsNone(r["U_Q"])
                self.assertIn(r["n_train_refs"] + r["n_eval_refs"],
                              (0, 1))
                if r["eval_scope"] == "source_val":
                    self.assertGreaterEqual(r["n_shared_refs_excluded"], 1)
            self.assertEqual(len(res["static_readout_rows"]),
                             man["counts"]["static_object_readout"])
            # pure static objects are excluded from window-level readout.csv
            names_in_readout = set(r["object_name"]
                                   for r in res["readout_rows"])
            self.assertNotIn("baseline", names_in_readout)
            self.assertNotIn("reference_s", names_in_readout)
            self.assertIn("original", names_in_readout)
            # window-mapped pairing combos remain available but explicitly
            # flagged as not independent static observations
            flagged = [r for r in res["combo_rows"]
                       if r.get("window_mapped_copy_not_independent")]
            self.assertGreater(len(flagged), 0)
        # independent repeats split at reference-ID level across train/val
        fold = splits.get_fold(self.split_spec, 0)
        train_set = set(map(int, fold["train"]))
        val_set = set(map(int, fold["val"]))
        test_set = set(map(int, fold["test"]))
        r_train = self._make_subject_reference("S2", "_train")
        r_val = self._make_subject_reference("S2", "_val")
        r_test = self._make_subject_reference("S1", "_test")
        refs_list = []
        for i in range(self.N):
            if i in train_set:
                refs_list.append(r_train)
            elif i in val_set:
                refs_list.append(r_val)
            else:
                refs_list.append(r_test)
        with tempfile.TemporaryDirectory() as td:
            res = RA.run_reference_object_analysis(
                self.cache, "field.full", os.path.join(td, "multi"),
                self.split_spec, split_file=self.split_file,
                references_by_sample=refs_list, fold_ids=[0],
                probe_families=["linear"], probe_steps=3, epochs=1,
                max_steps=1, batch_size=4, latent_dim=4, max_train=6,
                max_val=2, max_test=4, run_encoder_analysis=True,
                shared_split_id=self.split_spec["hash"])
            man = res["manifest"]
            self.assertEqual(
                man["static_reference_units_summary"][
                    "n_unique_reference_units"], 3)
            self.assertEqual(man["static_object_readout_summary"]["status"],
                             "computed")
            rows = [r for r in res["static_readout_rows"]
                    if r["object_name"] == "baseline"
                    and r["target"] == "subject"]
            self.assertTrue(rows)
            scopes_seen = set()
            for r in rows:
                scopes_seen.add(r["eval_scope"])
                self.assertEqual(r["status"], "applied")
                self.assertEqual(r["n_train_refs"], 1)
                self.assertEqual(r["n_eval_refs"], 1)
                self.assertEqual(r["n_total_unique_refs"], 3)
                self.assertEqual(r["n_shared_refs_excluded"], 0)
                self.assertLessEqual(
                    r["n_train_refs"] + r["n_eval_refs"],
                    r["n_total_unique_refs"])
                self.assertTrue(np.isfinite(float(r["R_loss"])))
                self.assertTrue(r["independent_static_observation"])
            self.assertIn("source_val", scopes_seen)
            self.assertIn("cross_test", scopes_seen)


    def test_slice_refs_to_indices_u_valid_subset_reorder_duplicate(self):
        N = self.N
        u = (np.arange(N * 2, dtype=np.float32).reshape(N, 2) + 1.0)
        u_valid = (np.arange(N * 2).reshape(N, 2) % 3 != 0)
        group_degenerate_zero = (np.arange(N * 2).reshape(N, 2) % 5 == 0)
        refs = {
            "u": u,
            "u_valid": u_valid,
            "group_degenerate_zero": group_degenerate_zero,
            "group_shape": [N, 2],
            "broadcast_mode": "static_spatial_H_W",
            "some_metadata": "unchanged",
        }
        index_sets = [
            np.array([0, 3, 5], dtype=np.int64),
            np.array([5, 4, 3, 2, 1, 0], dtype=np.int64),
            np.array([0, 2, 2, 7, 1, 1], dtype=np.int64),
            np.arange(N - 1, -1, -1, dtype=np.int64),
            np.arange(N, dtype=np.int64),
        ]
        for idx in index_sets:
            out = S2._slice_refs_to_indices(refs, N, idx)
            for key in ("u", "u_valid", "group_degenerate_zero"):
                self.assertEqual(out[key].shape, (len(idx), 2), key)
                np.testing.assert_array_equal(out[key], refs[key][idx], key)
            self.assertEqual(list(out["group_shape"]), [len(idx), 2])
            self.assertEqual(out["broadcast_mode"], "static_spatial_H_W")
            self.assertEqual(out["some_metadata"], "unchanged")
        # source dictionary arrays are not mutated
        np.testing.assert_array_equal(
            refs["u_valid"],
            (np.arange(N * 2).reshape(N, 2) % 3 != 0))

    def test_N_static_total_restoration_before_after_and_reordered_indices(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "nst")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.mean", "N_static_total",
                os.path.join(out, "treated_cache"),
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            self.assertIn(gen["status"], ("applied", "degenerate"))
            tc = TC.ComponentCache(os.path.join(out, "treated_cache"))
            res = S2.compare_components_before_after(
                self.cache, tc, "field.mean", "N_static_total",
                self.split_spec, out, split_file=self.split_file,
                fold_ids=[0], probe_families=["linear"], probe_steps=2,
                epochs=1, max_steps=1, batch_size=4, latent_dim=4,
                max_train=6, max_val=2, max_test=4, recovery_steps=2,
                physical_analysis=True, max_physical_features=1000,
                run_encoded_recovery=True, seed=0, device="cpu")
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertEqual(man["treatment_id"], "N_static_total")
            rows = res["restore_rows"]
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertNotEqual(r["restore_formula"], "restore_failed")
            self.assertEqual(
                r["restore_formula"],
                "X_{k,l i} = u_{k,l} * X_tilde_{k,l i}")
            self.assertTrue(r["restore_exact"])
            self.assertGreater(r["n_valid"], 0)
            self.assertIsNotNone(r["max_abs_error"])
            self.assertLess(float(r["max_abs_error"]), 1e-4)
            self.assertIn("u_valid", r["removed_quantity_keys"])
            # restoration CSV written successfully as well
            import csv
            with open(os.path.join(out, "restoration.csv")) as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(csv_rows[0]["restore_formula"],
                             "X_{k,l i} = u_{k,l} * X_tilde_{k,l i}")
            self.assertNotEqual(csv_rows[0]["restore_formula"],
                                "restore_failed")

            # Direct restore with arbitrary subset/reordered/duplicate indices
            full_res = gen["result"]
            refs_all = dict(full_res["refs"])
            refs_all.update(full_res["removed"])
            X_full, V_full = self.cache.get_component(
                "field.mean", with_valid=True)
            N = len(X_full)
            for idx in (
                    np.array([0, 3, 5], dtype=np.int64),
                    np.array([N - 1, 2, 0, 4, 1], dtype=np.int64),
                    np.array([0, 2, 2, 7, 1, 1], dtype=np.int64),
                    np.arange(N - 1, -1, -1, dtype=np.int64)):
                refs_slice = S2._slice_refs_to_indices(refs_all, N, idx)
                restored = TT.restore_treatment(
                    "N_static_total", "field.mean",
                    full_res["X_tilde"][idx], refs_slice,
                    full_res["V_tilde"][idx])
                Xw = X_full[idx]
                Vw = V_full[idx]
                np.testing.assert_array_equal(restored["V"], Vw)
                np.testing.assert_allclose(
                    np.asarray(restored["X"], dtype=np.float64)[Vw],
                    np.asarray(Xw, dtype=np.float64)[Vw],
                    atol=1e-4, rtol=1e-5)
                self.assertTrue(np.all(restored["X"][~restored["V"]] == 0))

            # Degenerate constant-zero valid group keeps validity/output zero;
            # invalid entries are restored as invalid zeros, not valid zeros.
            X = np.abs(X_full.astype(np.float32)) + 0.1
            V = np.ones_like(V_full, dtype=bool)
            X[0, 0] = 0.0  # valid degenerate zero group
            V[2, 1, 0, 0] = False
            X[2, 1, 0, 0] = 7.0  # invalid entry must not leak into restore
            ctx = TT.TreatmentContext(sensor=self.sensor,
                                      shared_split_id=self.split_spec["hash"])
            r0 = TT.apply_treatment(
                "N_static_total", "field.mean", X, V,
                self.cache.spec("field.mean"), ctx,
                shared_split_id=self.split_spec["hash"])
            self.assertIn(r0["status"], ("applied", "degenerate"))
            self.assertFalse(bool(r0["refs"]["u_valid"][0, 0]))
            self.assertTrue(bool(r0["refs"]["group_degenerate_zero"][0, 0]))
            self.assertTrue(np.all(r0["X_tilde"][0, 0] == 0))
            self.assertTrue(np.array_equal(r0["V_tilde"], V))
            refs_deg = dict(r0["refs"])
            refs_deg.update(r0["removed"])
            idx = np.array([3, 0, 0, 2, 1], dtype=np.int64)
            restored0 = TT.restore_treatment(
                "N_static_total", "field.mean", r0["X_tilde"][idx],
                S2._slice_refs_to_indices(refs_deg, N, idx),
                r0["V_tilde"][idx])
            Xw = X[idx]
            Vw = V[idx]
            np.testing.assert_array_equal(restored0["V"], Vw)
            self.assertTrue(np.all(restored0["V"][1, 0]))
            self.assertTrue(np.all(restored0["X"][1, 0] == 0))
            np.testing.assert_allclose(
                np.asarray(restored0["X"], dtype=np.float64)[Vw],
                np.asarray(Xw, dtype=np.float64)[Vw],
                atol=1e-4, rtol=1e-5)
            self.assertFalse(bool(restored0["V"][3, 1, 0, 0]))
            self.assertEqual(float(restored0["X"][3, 1, 0, 0]), 0.0)
            self.assertTrue(np.all(restored0["X"][~restored0["V"]] == 0))

    def test_N0_identity_reuses_encoder_and_zero_delta(self):
        from domainbed import component_analysis as CA
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "n0")
            gen = S2.generate_treated_component_cache(
                self.cache, "field.full", "N0",
                os.path.join(out, "treated_cache"),
                shared_split_id=self.split_spec["hash"])
            self.assertTrue(gen["written"])
            self.assertEqual(gen["status"], "identity")
            tc = TC.ComponentCache(os.path.join(out, "treated_cache"))
            rf = np.arange(self.N, dtype=np.float32)[:, None]
            res = S2.compare_components_before_after(
                self.cache, tc, "field.full", "N0", self.split_spec, out,
                split_file=self.split_file, fold_ids=[0],
                probe_families=["linear"], probe_steps=2, epochs=1,
                max_steps=1, batch_size=4, latent_dim=4, max_train=6,
                max_val=2, max_test=4, recovery_steps=2,
                combo_partner_ids=["load.total"], physical_analysis=True,
                max_physical_features=1000, reference_features=rf,
                seed=0, device="cpu")
            man = res["manifest"]
            self.assertFalse(man["skipped"])
            self.assertEqual(man["status"], "identity")
            ireuse = man["identity_encoder_reuse"]
            self.assertTrue(ireuse["candidate"])
            self.assertTrue(ireuse["enabled"])
            self.assertEqual(ireuse["enabled_folds"], ["0"])
            ft = man["fold_tracking"]["0"]
            self.assertTrue(ft["encoder_reused_for_identity"])
            self.assertTrue(ft["identity_control"])
            self.assertTrue(ft["identity_inputs_equal"])
            self.assertTrue(ft["frozen_encoding_reused_for_identity"])
            self.assertTrue(ft["identity_features_equal_before_after"])
            self.assertTrue(ft["encoder_weights_equal_before_after"])
            self.assertFalse(ft["after_encoder_independent_training"])
            self.assertTrue(ft["determinism"]["torch_manual_seed"])
            self.assertTrue(ft["determinism"]["cudnn_deterministic"])
            self.assertFalse(ft["determinism"]["cudnn_benchmark"])
            self.assertTrue(
                ft["determinism"]["torch_use_deterministic_algorithms"])
            self.assertEqual(man["determinism"]["seed"], 0)
            self.assertTrue(man["encoders_retrained"][
                "identity_encoder_reused"])
            # after encoder artifacts explicitly marked reused and equal
            bdir = ft["encoder_before_dir"]
            adir = ft["encoder_after_dir"]
            for role, edir, expected_reuse in (
                    ("before", bdir, False), ("after", adir, True)):
                with open(os.path.join(edir, "index.json")) as f:
                    idxj = json.load(f)
                with open(os.path.join(edir, "config.json")) as f:
                    cfgj = json.load(f)
                self.assertEqual(bool(idxj["encoder_reused_for_identity"]),
                                 expected_reuse)
                self.assertEqual(bool(cfgj["encoder_reused_for_identity"]),
                                 expected_reuse)
                self.assertEqual(
                    bool(idxj["independent_encoder_training"]),
                    not expected_reuse)
                self.assertIn("determinism", cfgj)
            bck = torch_load_safe(os.path.join(
                bdir, "encoder_field.full.pt"))
            ack = torch_load_safe(os.path.join(
                adir, "encoder_field.full.pt"))
            self.assertTrue(ack["encoder_reused_for_identity"])
            self.assertEqual(ack["reused_from_encoder_dir"],
                             os.path.abspath(bdir))
            import torch
            for k in bck["encoder_state_dict"]:
                self.assertTrue(
                    torch.equal(bck["encoder_state_dict"][k],
                                ack["encoder_state_dict"][k]),
                    f"encoder weights differ at {k}")
            # frozen before/after features exact equal on train/test
            fold = splits.get_fold(self.split_spec, 0)
            train_idx = S2._cap_indices(fold["train"], 6)
            test_idx = S2._cap_indices(fold["test"], 4)
            zb_tr, _ = CA.encode_components(
                self.cache, ["field.full"], train_idx, bdir,
                latent_dim=4, device="cpu")
            za_tr, _ = CA.encode_components(
                tc, ["field.full"], train_idx, adir,
                latent_dim=4, device="cpu")
            zb_te, _ = CA.encode_components(
                self.cache, ["field.full"], test_idx, bdir,
                latent_dim=4, device="cpu")
            za_te, _ = CA.encode_components(
                tc, ["field.full"], test_idx, adir,
                latent_dim=4, device="cpu")
            np.testing.assert_array_equal(zb_tr["field.full"],
                                          za_tr["field.full"])
            np.testing.assert_array_equal(zb_te["field.full"],
                                          za_te["field.full"])
            # all readout / physical / recovery / combo identity deltas 0
            self.assertTrue(res["result_rows"])
            for row in res["result_rows"]:
                self.assertEqual(float(row["delta_U_Q"]), 0.0)
                self.assertEqual(float(row["U_Q_before"]),
                                 float(row["U_Q_after"]))
                if row["eval_scope"] == "cross_test" and \
                        row["target"] == "action":
                    self.assertEqual(float(row["B_cross"]), 0.0)
            for row in res["phys_rows"]:
                self.assertEqual(float(row["delta_U_Q"]), 0.0)
            for row in res["combo_rows"]:
                self.assertEqual(float(row["delta_change_combo_given_i"]),
                                 0.0)
                self.assertEqual(float(row["delta_change_combo_given_j"]),
                                 0.0)
            for row in res["recovery_rows"]:
                self.assertTrue(np.isfinite(float(row["loss"])))
            rec_by_role = {}
            for row in res["recovery_rows"]:
                rec_by_role.setdefault(row["source_role"], []).append(row)
            if rec_by_role.get("before_self_encoder") and rec_by_role.get(
                    "after_treated_encoder_to_original"):
                for rb, ra in zip(
                        rec_by_role["before_self_encoder"],
                        rec_by_role["after_treated_encoder_to_original"]):
                    self.assertEqual(float(rb["loss"]), float(ra["loss"]))
            # reference controls after equal before on identity
            ctrl = {(r["target"], r["control"]): float(r["loss"])
                    for r in res["refctrl_rows"]}
            self.assertEqual(ctrl[("action", "before_only")],
                             ctrl[("action", "after_only")])
            self.assertEqual(
                ctrl[("action", "before_plus_reference")],
                ctrl[("action", "after_plus_reference")])
            self.assertTrue(res["restore_rows"])
            self.assertEqual(res["restore_rows"][0]["restore_formula"],
                             "X = X_tilde")
            self.assertEqual(float(res["restore_rows"][0]["max_abs_error"]),
                             0.0)


def torch_load_safe(path):
    import torch
    return torch.load(path, map_location="cpu")
