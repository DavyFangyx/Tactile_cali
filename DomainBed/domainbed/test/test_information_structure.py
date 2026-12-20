"""Targeted acceptance tests for the information-space display and field-
relation analysis layer (specification sections 3-13)."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from domainbed import information_structure as IS
from domainbed import tactile_components as TC
from domainbed import tactile_static_reference as SR
from domainbed import tactile_stage2_pipeline as S2
from domainbed.lib import splits
from domainbed.test.test_tactile_components import _make_sensor, _config


DOMAINBED_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                              "..", ".."))


def _read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_manual_component_cache(root):
    """Small cache with explicitly controlled V masks / reasons."""
    sensor = _make_sensor(H=4, W=4, hz=30.0, theta=0.5)
    sensor["hz"] = 30.0
    cache_dir = os.path.join(root, "Manual_components")
    os.makedirs(os.path.join(cache_dir, "components"))
    TC.save_sensor_meta_npz(os.path.join(cache_dir, "sensor.npz"), sensor)
    N = 6
    T = 6
    comps = {
        "zero.valid": {
            "X": np.zeros((N, 2), dtype=np.float32),
            "V": np.ones((N, 2), dtype=np.uint8),
            "spec": {"kind": "continuous", "output_config": "low_dim",
                     "unit": "u", "shape": [2],
                     "operator_chain": [], "params": {},
                     "validity": "valid zero remains valid"},
        },
        "event.invalid": {
            "X": np.zeros((N, 2), dtype=np.float32),
            "V": np.zeros((N, 2), dtype=np.uint8),
            "spec": {"kind": "event_time", "output_config": "low_dim",
                     "unit": "s", "shape": [2],
                     "operator_chain": [],
                     "params": {"invalid_reason": "no contact event"},
                     "validity": "V=0 where no contact event"},
        },
        "partial.mask": {
            "X": np.zeros((N, 2), dtype=np.float32),
            "V": np.zeros((N, 2), dtype=np.uint8),
            "spec": {"kind": "continuous", "output_config": "low_dim",
                     "unit": "u", "shape": [2],
                     "operator_chain": [], "params": {},
                     "validity": "elementwise support/missing"},
        },
        "norm.weight": {
            "X": np.zeros((N, 2), dtype=np.float32),
            "V": np.zeros((N, 2), dtype=np.uint8),
            "spec": {"kind": "continuous", "output_config": "low_dim",
                     "unit": "u", "shape": [2],
                     "operator_chain": [],
                     "params": {"available": False,
                                "reason": "no reference_weight configured"},
                     "validity": "requires reference weight"},
        },
    }
    # partial.mask: some elements valid, not all
    comps["partial.mask"]["V"][:, 0] = 1
    for cid, item in comps.items():
        d = os.path.join(cache_dir, "components", cid.replace("/", "_"))
        os.makedirs(d)
        np.save(os.path.join(d, "X.npy"), item["X"])
        np.save(os.path.join(d, "V.npy"), item["V"].astype(np.uint8))
    y = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    domains = np.array(["S1", "S1", "S1", "S2", "S2", "S2"])
    sessions = np.array(["S1a", "S1a", "S1b", "S2a", "S2a", "S2b"])
    weight = np.array([70.0, np.nan, 70.0, 80.0, 80.0, 80.0],
                      dtype=np.float32)
    np.savez(os.path.join(cache_dir, "meta.npz"), y=y, session=sessions,
             domain=domains, subject=domains, weight_kg=weight,
             src_index=np.arange(N, dtype=np.int64))
    np.savez(os.path.join(cache_dir, "refs.npz"),
             window_mean_total_load=np.zeros((N, 1), dtype=np.float32))
    manifest = {
        "cache_version": 2, "dataset": "Manual", "base_dataset": "Manual",
        "task_type": "tactile_components",
        "schema": {"version": 2, "meta_file": "meta.npz",
                   "sensor_file": "sensor.npz", "refs_file": "refs.npz",
                   "component_files": "components/<id>/{X.npy,V.npy}"},
        "source_cache": {"dir": None, "environments": ["S1", "S2"],
                         "num_classes": 2, "classes": ["a", "b"]},
        "n_windows": N,
        "config": {"hz": 30.0, "T": T, "stride_frames": 3,
                   "component_config": _config()["component_config"]},
        "sensor_layout": TC.sensor_manifest_entry(sensor),
        "components": {}, "selected_components": list(comps),
        "physical_groups": {},
    }
    for cid, item in comps.items():
        sp = dict(item["spec"])
        sp.update({
            "component_id": cid,
            "physical_group": "timing",
            "path": os.path.join("components", cid.replace("/", "_")),
            "X_file": "X.npy", "V_file": "V.npy",
            "shape": list(item["X"].shape[1:]),
            "dtype": "float32", "n_samples": N,
        })
        manifest["components"][cid] = sp
    with open(os.path.join(cache_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return cache_dir


def _build_synthetic_fixture(root, ids=None, latent_dim=8):
    ids = list(ids or ["field.full", "load.total", "dist.cop",
                       "time.contact_duration_foot"])
    cfg = _config()
    sensor = _make_sensor(H=4, W=4, hz=30.0, theta=0.5)
    sensor["hz"] = 30.0
    rng = np.random.RandomState(11)
    N, T = 80, 6
    X = (rng.rand(N, T, 2, 4, 4).astype(np.float32) + 0.2)
    comps, refs = TC.compute_components(X, sensor, config=cfg,
                                        component_ids=ids)
    cache_dir = os.path.join(root, "Synthetic_components")
    os.makedirs(os.path.join(cache_dir, "components"))
    for cid, item in comps.items():
        d = os.path.join(cache_dir, "components", cid.replace("/", "_"))
        os.makedirs(d)
        np.save(os.path.join(d, "X.npy"), item["X"])
        np.save(os.path.join(d, "V.npy"), item["V"].astype(np.uint8))
    TC.save_sensor_meta_npz(os.path.join(cache_dir, "sensor.npz"), sensor)
    y = np.tile(np.arange(3, dtype=np.int64), (N + 2) // 3)[:N]
    domains = np.array(["S1" if i < 40 else "S2" for i in range(N)])
    sessions = np.array([
        ("S1a" if i < 20 else "S1b") if i < 40 else
        ("S2a" if i < 60 else "S2b") for i in range(N)])
    weight = np.array([70.0 if i % 10 != 0 else np.nan
                       for i in range(N)], dtype=np.float32)
    np.savez(os.path.join(cache_dir, "meta.npz"), y=y,
             session=sessions, domain=domains, subject=domains,
             weight_kg=weight, src_index=np.arange(N, dtype=np.int64))
    refs_arr = {}
    for k, v in refs.items():
        if isinstance(v, str):
            continue
        try:
            refs_arr[k] = np.asarray(v)
        except Exception:
            pass
    load_x = np.asarray(comps["load.total"]["X"], dtype=np.float32)
    # registered dynamic reference quantities from existing load.total
    refs_arr["window_mean_total_load"] = load_x.mean(axis=1).sum(
        axis=1, keepdims=True)
    refs_arr["window_mean_total_load_per_foot"] = load_x.mean(axis=1)
    refs_arr["window_max_total_load_per_foot"] = load_x.max(axis=1)
    np.savez(os.path.join(cache_dir, "refs.npz"), **refs_arr)
    manifest = {
        "cache_version": 2, "dataset": "Synthetic",
        "base_dataset": "Synthetic", "task_type": "tactile_components",
        "schema": {"version": 2, "meta_file": "meta.npz",
                   "sensor_file": "sensor.npz", "refs_file": "refs.npz",
                   "component_files": "components/<id>/{X.npy,V.npy}"},
        "source_cache": {"dir": None, "environments": ["S1", "S2"],
                         "num_classes": 3, "classes": ["a", "b", "c"]},
        "n_windows": N,
        "config": {"hz": 30.0, "T": T, "stride_frames": 3,
                   "window_sec": 0.2,
                   "component_config": cfg["component_config"]},
        "sensor_layout": TC.sensor_manifest_entry(sensor),
        "components": {}, "selected_components": ids,
        "physical_groups": {},
    }
    for cid, item in comps.items():
        sp = dict(item["spec"])
        sp["path"] = os.path.join("components", cid.replace("/", "_"))
        sp["X_file"] = "X.npy"
        sp["V_file"] = "V.npy"
        sp["shape"] = list(item["X"].shape[1:])
        manifest["components"][cid] = sp
    with open(os.path.join(cache_dir, "manifest.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    meta = np.load(os.path.join(cache_dir, "meta.npz"), allow_pickle=True)
    split_spec = splits.build_shared_split_spec(
        "Synthetic", meta, env_names=["S1", "S2"], holdout_fraction=0.25,
        trial_seed=0)
    split_path = os.path.join(root, "split.json")
    splits.save_split_spec(split_path, split_spec)
    enc_dir = os.path.join(root, "encoders")
    env = os.environ.copy()
    env["PYTHONPATH"] = DOMAINBED_ROOT + os.pathsep + env.get(
        "PYTHONPATH", "")
    cmd = [sys.executable, "-m",
           "domainbed.scripts.pretrain_component_encoder",
           "--components_dir", cache_dir, "--split_file", split_path,
           "--components", *ids, "--out_dir", enc_dir, "--fold", "0",
           "--epochs", "1", "--max_steps", "1", "--batch_size", "16",
           "--latent_dim", str(latent_dim), "--device", "cpu", "--seed", "0"]
    res = subprocess.run(cmd, cwd=DOMAINBED_ROOT, env=env,
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stdout + res.stderr)
    return {
        "root": root, "cache_dir": cache_dir, "split_path": split_path,
        "split_spec": split_spec, "encoder_dir": enc_dir, "ids": ids,
        "latent_dim": latent_dim, "N": N,
    }


class TestAnalyticRelations(unittest.TestCase):
    def test_4obs_analytic_example_negative_C_preserved(self):
        a = [0, 0, 1, 1]
        b = [0, 1, 0, 1]
        rel = IS.bidirectional_relation(a, b)
        self.assertEqual(rel["status"], "estimable")
        self.assertAlmostEqual(rel["F_source_to_target"], 0.0, places=12)
        self.assertAlmostEqual(rel["expected_F_source_to_target"],
                               1.0 / 3.0, places=12)
        self.assertAlmostEqual(rel["C_source_to_target"], -1.0 / 3.0,
                               places=12)
        self.assertAlmostEqual(rel["C_target_to_source"], -1.0 / 3.0,
                               places=12)
        self.assertLess(rel["C_source_to_target"], 0.0)

    def test_10obs_self_relation_exact_expectation_not_ami(self):
        a = np.repeat(np.arange(5), 2).tolist()
        rel = IS.bidirectional_relation(a, a)
        self.assertEqual(rel["status"], "estimable")
        self.assertAlmostEqual(rel["F_source_to_target"], 1.0, places=12)
        self.assertAlmostEqual(rel["expected_F_source_to_target"],
                               0.6171763928, places=9)
        self.assertAlmostEqual(rel["C_source_to_target"],
                               0.3828236072, places=9)
        # must not return AMI-style 1
        self.assertLess(rel["C_source_to_target"], 0.999)

    def test_expected_mi_matches_explicit_log_comb_formula(self):
        rng = np.random.RandomState(11)
        for shape, n in [((4, 3), 60), ((5, 5), 240), ((3, 4), 900)]:
            rows, cols = shape
            counts = np.zeros(shape, dtype=np.int64)
            for _ in range(n):
                counts[rng.randint(rows), rng.randint(cols)] += 1
            got = IS.expected_mi_fixed_margins_bits(counts)
            r = counts.sum(axis=1)
            c = counts.sum(axis=0)
            ref = 0.0
            for au in r:
                for bv in c:
                    lo = max(1, int(au + bv - n))
                    hi = min(int(au), int(bv))
                    for h in range(lo, hi + 1):
                        lp = (IS._log_comb(int(au), h) +
                              IS._log_comb(n - int(au), int(bv) - h) -
                              IS._log_comb(n, int(bv)))
                        ref += ((h / float(n)) *
                                math.log2((n * h) / float(int(au) * int(bv))) *
                                math.exp(lp))
            self.assertAlmostEqual(got, ref, places=12)

    def test_directed_deterministic_relation_direction(self):
        source = [0, 0, 1, 1, 2, 2, 3, 3]
        target = [0, 0, 0, 0, 1, 1, 1, 1]
        rel = IS.bidirectional_relation(source, target)
        self.assertAlmostEqual(rel["I_bits"], 1.0, places=12)
        self.assertAlmostEqual(rel["F_source_to_target"], 1.0, places=12)
        self.assertAlmostEqual(rel["F_target_to_source"], 0.5, places=12)
        self.assertAlmostEqual(rel["H_source_bits"], 2.0, places=12)
        self.assertAlmostEqual(rel["H_target_bits"], 1.0, places=12)
        rev = IS.bidirectional_relation(target, source)
        self.assertAlmostEqual(rev["F_source_to_target"], 0.5, places=12)
        self.assertAlmostEqual(rev["F_target_to_source"], 1.0, places=12)

    def test_equal_class_count_bijection_both_directions_one(self):
        source = [0, 0, 0, 1, 1, 2, 2, 2, 3, 3]
        target = [4, 4, 4, 2, 2, 0, 0, 0, 1, 1]
        rel = IS.bidirectional_relation(source, target)
        self.assertAlmostEqual(rel["F_source_to_target"], 1.0, places=12)
        self.assertAlmostEqual(rel["F_target_to_source"], 1.0, places=12)
        self.assertEqual(rel["occupied_source_classes"], 4)
        self.assertEqual(rel["occupied_target_classes"], 4)

    def test_category_bijective_renaming_invariance(self):
        rng = np.random.RandomState(3)
        a = rng.randint(0, 4, size=120)
        b = rng.randint(0, 3, size=120)
        rel = IS.bidirectional_relation(a.tolist(), b.tolist())
        map_a = {0: "alpha", 1: "beta", 2: "gamma", 3: "delta"}
        map_b = {0: "x", 1: "y", 2: "z"}
        rel2 = IS.bidirectional_relation(
            [map_a[int(x)] for x in a], [map_b[int(x)] for x in b])
        for k in ("I_bits", "H_source_bits", "H_target_bits",
                  "F_source_to_target", "F_target_to_source",
                  "expected_F_source_to_target",
                  "expected_F_target_to_source",
                  "C_source_to_target", "C_target_to_source"):
            self.assertAlmostEqual(rel[k], rel2[k], places=12, msg=k)

    def test_bidirectional_same_support_and_not_estimable_cases(self):
        li = [0, 0, 1, 1, 2, 2]
        lj = [0, 1, 0, 1, 2, 2]
        vi = [True, True, True, True, True, False]
        vj = [True, True, True, True, False, True]
        rel = IS.bidirectional_relation(li, lj, vi, vj)
        common = [0, 1, 2, 3]
        ref = IS.bidirectional_relation(
            [li[k] for k in common], [lj[k] for k in common])
        self.assertEqual(rel["n_source_available"], 5)
        self.assertEqual(rel["n_target_available"], 5)
        self.assertEqual(rel["n_pair"], 4)
        self.assertAlmostEqual(rel["H_source_bits"],
                               ref["H_source_bits"], places=12)
        self.assertAlmostEqual(rel["H_target_bits"],
                               ref["H_target_bits"], places=12)
        # empty intersection
        rel0 = IS.bidirectional_relation(
            [0, 0], [0, 1], [True, False], [False, True])
        self.assertEqual(rel0["status"], "not_estimable")
        self.assertIsNone(rel0["F_source_to_target"])
        self.assertIn("empty_support_intersection", rel0["reason"])
        # fewer than 2 observations
        rel1 = IS.bidirectional_relation([0, 0], [0, 1],
                                         [True, False], [True, True])
        self.assertEqual(rel1["n_pair"], 1)
        self.assertEqual(rel1["status"], "not_estimable")
        self.assertIn("insufficient_observations", rel1["reason"])
        self.assertIsNone(rel1["C_source_to_target"])
        # constant source / constant target on common support
        rel_cs = IS.bidirectional_relation([0, 0, 0, 0], [0, 1, 0, 1])
        self.assertEqual(rel_cs["status"], "not_estimable")
        self.assertIn("constant_source", rel_cs["reason"])
        self.assertIsNone(rel_cs["F_source_to_target"])
        rel_ct = IS.bidirectional_relation([0, 1, 0, 1], [1, 1, 1, 1])
        self.assertIn("constant_target", rel_ct["reason"])
        self.assertIsNone(rel_ct["F_target_to_source"])

    def test_pca95_inclusive_boundary_and_boundaries(self):
        # orthogonal zero-mean directions with variance ratio exactly .95/.05
        u = np.array([1.0, -1.0, 1.0, -1.0]) / 2.0
        v = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
        Z = np.column_stack([np.sqrt(0.95) * u, np.sqrt(0.05) * v])
        pca = IS.fit_pca_centered(Z, variance_threshold=0.95)
        self.assertEqual(pca["status"], "valid")
        self.assertEqual(pca["d95"], 1)
        self.assertGreaterEqual(pca["cumulative_ratio_at_d95"],
                                0.95 - 1e-12)
        self.assertEqual(pca["display_dim"], 2)
        # full-spectrum and projection matrices saved
        self.assertIsNotNone(pca["components_full"])
        self.assertEqual(pca["projection_matrix_d95"].shape[0], 1)
        # constant, insufficient, and single effective axis
        p_const = IS.fit_pca_centered(np.ones((5, 3)))
        self.assertEqual(p_const["status"], "constant")
        p_ins = IS.fit_pca_centered(np.zeros((1, 3)))
        self.assertEqual(p_ins["status"], "insufficient_data")
        X1 = np.arange(10, dtype=float)[:, None] * np.ones((1, 3))
        p_1d = IS.fit_pca_centered(X1)
        self.assertEqual(p_1d["status"], "one_dimensional")
        self.assertEqual(p_1d["display_dim"], 1)
        coords = IS.pca_coords_2d(IS.pca_project(X1, p_1d), p_1d)
        self.assertTrue(np.all(np.isnan(coords[:, 1])))
        self.assertTrue(np.all(np.isfinite(coords[:, 0])))
        # no StandardScaler/whitening: large-scale raw feature dominates
        rng = np.random.RandomState(0)
        big = rng.randn(50)[:, None] * 100.0
        small = rng.randn(50)[:, None] * 0.01
        p_raw = IS.fit_pca_centered(np.column_stack([big, small]))
        self.assertEqual(p_raw["d95"], 1)
        self.assertGreater(p_raw["pc1_ratio"], 0.999)

    def test_scalar_quantizer_rules(self):
        # <=5 unique: keep original discrete values
        q_disc = IS.fit_scalar_quantizer([0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertEqual(q_disc["status"], "valid")
        self.assertEqual(q_disc["mode"], "original_values")
        self.assertEqual(q_disc["k_fit"], 5)
        self.assertEqual(q_disc["bin_edges"], [])
        labels, st, rs = IS.assign_scalar_quantizer(q_disc,
                                                    [0.0, 4.0, 9.0])
        self.assertEqual(st[0], "valid")
        self.assertEqual(st[1], "valid")
        self.assertEqual(st[2], "unseen_value")
        self.assertAlmostEqual(float(labels[2]), 9.0)
        labels_m, st_m, rs_m = IS.assign_scalar_quantizer(
            q_disc, [np.nan])
        self.assertIsNone(labels_m[0])
        self.assertEqual(st_m[0], "missing_observation")
        # >5 unique: linear quintiles; n=6 values gives edges [1,2,3,4]
        q_bin = IS.fit_scalar_quantizer([0, 1, 2, 3, 4, 5])
        self.assertEqual(q_bin["mode"], "quantile_bins")
        np.testing.assert_allclose(q_bin["bin_edges"], [1, 2, 3, 4])
        self.assertEqual(q_bin["actual_bin_count"], 5)
        labels, st, rs = IS.assign_scalar_quantizer(
            q_bin, [-100, 0, 1, 2, 4, 100])
        # boundary assigned to right interval; outer bins unbounded
        self.assertEqual(labels.tolist(), [0, 0, 1, 2, 4, 4])
        self.assertTrue(all(x == "valid" for x in st.tolist()))
        # duplicate edges merged, actual bin count recorded
        q_dup = IS.fit_scalar_quantizer([0, 0, 0, 0, 0, 1, 2, 3, 4, 5])
        self.assertEqual(q_dup["mode"], "quantile_bins")
        self.assertLess(q_dup["actual_bin_count"], 5)
        self.assertEqual(q_dup["actual_bin_count"],
                         len(q_dup["bin_edges"]) + 1)
        # duplicate boundary value not randomly split
        val = q_dup["bin_edges"][0] if q_dup["bin_edges"] else 0.0
        labels_d, st_d, _ = IS.assign_scalar_quantizer(
            q_dup, [val] * 7)
        self.assertEqual(len(set(labels_d.tolist())), 1)

    def test_kmeans_insufficient_does_not_lower_k(self):
        X = np.arange(6, dtype=float)[:, None]
        q = IS.fit_kmeans_quantizer(X, k=10, n_init=2, max_iter=20)
        self.assertEqual(q["status"], "insufficient_data")
        self.assertEqual(q["k_requested"], 10)
        self.assertEqual(q["k_fit"], 10)
        self.assertIsNone(q["centers"])
        self.assertIn("n_train_valid_6_lt_k_10", q["reason"])
        Xsmall = np.zeros((12, 3))
        q2 = IS.fit_kmeans_quantizer(Xsmall, k=5, n_init=2, max_iter=20)
        self.assertEqual(q2["status"], "insufficient_data")
        self.assertIn("n_distinct_vectors_1_lt_k_5", q2["reason"])

    def test_independent_fit_units_and_duplicate_window_invariance(self):
        node_ref = {
            "values": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                                1.0, 1.0, 2.0, 2.0]),
            "valid": np.ones(10, dtype=bool),
            "reference_id_by_sample": np.array(
                ["r1", "r2", "r3", "r4", "r5", "r6",
                 "r1", "r1", "r2", "r2"], dtype=object),
            "fit_unit_type": "unique_reference_ids",
        }
        train_a = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        vals, ids, sidx, extra = IS._resolve_fit_scalar_units(
            node_ref, train_a, None, np.array(
                [f"key{i}" for i in range(10)]))
        self.assertEqual(len(ids), 6)
        self.assertEqual(sorted(ids), ["r1", "r2", "r3", "r4", "r5", "r6"])
        q_a = IS.fit_scalar_quantizer(vals, fit_unit_ids=ids)
        # duplicate repeated windows for same reference IDs do not add units
        train_b = np.array([0, 1, 2, 3, 4, 5, 0, 1, 0, 1])
        vals_b, ids_b, sidx_b, _ = IS._resolve_fit_scalar_units(
            node_ref, train_b, None, np.array(
                [f"key{i}" for i in range(10)]))
        self.assertEqual(sorted(ids_b),
                         ["r1", "r2", "r3", "r4", "r5", "r6"])
        q_b = IS.fit_scalar_quantizer(vals_b, fit_unit_ids=ids_b)
        self.assertEqual(q_a["bin_edges"], q_b["bin_edges"])
        self.assertEqual(q_a["actual_bin_count"], q_b["actual_bin_count"])
        # weight bin edges: one record per subject; repeated windows of a
        # subject do not change quintile boundaries
        node_w = {
            "values": np.array([50.0, 60.0, 70.0, 80.0, 90.0, 100.0,
                                50.0, 50.0, 60.0, 60.0]),
            "valid": np.ones(10, dtype=bool),
            "fit_unit_type": "unique_subject_records",
        }
        subj_a = np.array(["S1", "S2", "S3", "S4", "S5", "S6",
                           "S1", "S1", "S2", "S2"], dtype=object)
        vals_wa, ids_wa, _, _ = IS._resolve_fit_scalar_units(
            node_w, np.arange(10), subj_a,
            np.array([f"k{i}" for i in range(10)]))
        q_wa = IS.fit_scalar_quantizer(vals_wa)
        subj_b = np.array(["S1", "S2", "S3", "S4", "S5", "S6",
                           "S1", "S1", "S2", "S2"], dtype=object)
        vals_wb, ids_wb, _, _ = IS._resolve_fit_scalar_units(
            node_w, np.array([0, 1, 2, 3, 4, 5, 0, 0, 1, 1]), subj_b,
            np.array([f"k{i}" for i in range(10)]))
        q_wb = IS.fit_scalar_quantizer(vals_wb)
        self.assertEqual(sorted(ids_wa), ["S1", "S2", "S3", "S4", "S5",
                                          "S6"])
        self.assertEqual(q_wa["bin_edges"], q_wb["bin_edges"])


class TestPCALabelRegionPartition(unittest.TestCase):
    def test_source_train_fit_assign_and_skip_boundaries(self):
        coords = np.array([[0.0, 0.0], [0.2, -0.1], [5.0, 5.0],
                           [5.2, 4.8], [10.0, 0.0], [10.2, 0.1]])
        labels = ["a", "a", "b", "b", "c", "c"]
        valid = np.ones(6, dtype=bool)
        idx = np.array([10, 11, 12, 13, 14, 15], dtype=np.int64)
        m = IS.fit_label_region_partition(
            coords, labels, valid, base_node="task.action",
            coordinate_component="field.full", fold_id=0,
            dataset="Syn", fit_sample_indices=idx, pca_status="valid",
            pca_display_dim=2, declared_categories=["a", "b", "c"])
        self.assertEqual(m["status"], "valid")
        self.assertEqual(m["method"], IS.REGION_METHOD_NAME)
        self.assertEqual(m["fit_support"], "source_train")
        self.assertEqual(m["fit_indices"], idx.tolist())
        self.assertEqual(m["fit_indices_hash"], IS.hash_indices(idx))
        self.assertEqual(m["classes"], ["a", "b", "c"])
        self.assertAlmostEqual(m["centers"][0][0], 0.1, places=6)
        pred, ridx = IS.assign_label_regions(
            np.array([[0.1, 0.0], [5.1, 4.9], [10.1, 0.0]]), m)
        self.assertEqual(pred.tolist(), ["a", "b", "c"])
        # one-dimensional / constant / single-class / few-point skips
        m1d = IS.fit_label_region_partition(
            coords, labels, valid, fit_sample_indices=idx,
            pca_status="one_dimensional", pca_display_dim=1)
        self.assertEqual(m1d["status"], "not_estimable")
        self.assertIn("one_dimensional", m1d["reason"])
        self.assertIn("no_pc2", m1d["reason"])
        self.assertEqual(m1d["centers"], [])
        mc = IS.fit_label_region_partition(
            coords, labels, valid, fit_sample_indices=idx,
            pca_status="constant", pca_display_dim=0)
        self.assertEqual(mc["status"], "not_estimable")
        self.assertIn("constant", mc["reason"])
        mconst = IS.fit_label_region_partition(
            coords, ["a"] * 6, valid, fit_sample_indices=idx)
        self.assertEqual(mconst["status"], "constant")
        self.assertEqual(mconst["reason"],
                         "fewer_than_2_classes_on_source_train")
        m_one = IS.fit_label_region_partition(
            coords, labels, np.array([True, False, False, False, False, False]),
            fit_sample_indices=idx)
        self.assertEqual(m_one["status"], "insufficient_data")
        self.assertIn("source_train_valid_points_1_lt_2", m_one["reason"])
        self.assertEqual(IS.assign_label_regions(coords, m1d)[0].tolist(),
                         [None] * 6)


class TestComponentStatesAndReferences(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache_dir = _write_manual_component_cache(self.tmp.name)
        self.cache = TC.ComponentCache(self.cache_dir)

    def tearDown(self):
        self.tmp.cleanup()

    def test_valid_zero_partial_and_missing_reason_states(self):
        idx = np.arange(6, dtype=np.int64)
        st_zero = IS.component_sample_status(self.cache, "zero.valid", idx)
        self.assertTrue(np.all(st_zero["status"] == "valid"))
        self.assertTrue(np.all(st_zero["valid_full"]))
        st_ev = IS.component_sample_status(self.cache, "event.invalid", idx)
        self.assertTrue(np.all(st_ev["status"] == "event_undefined"))
        self.assertFalse(np.any(st_ev["valid_full"]))
        st_part = IS.component_sample_status(self.cache, "partial.mask", idx)
        self.assertTrue(np.all(st_part["status"] == "partial_valid"))
        self.assertTrue(st_part["support_unverifiable"])
        self.assertTrue(np.allclose(st_part["valid_fraction"], 0.5))
        st_ref = IS.component_sample_status(self.cache, "norm.weight", idx)
        self.assertTrue(np.all(st_ref["status"] == "missing_reference"))
        # structural zero-invalidities do not become ordinary zero classes;
        # they differ across reasons and from valid zero
        self.assertNotEqual(st_ev["status"][0], st_zero["status"][0])
        self.assertNotEqual(st_part["status"][0], "missing_observation")
        self.assertNotEqual(st_ref["status"][0], "valid")

    def test_static_reference_scale_checked_mapping_missing_not_zero_class(self):
        src = os.path.join(self.tmp.name, "source")
        os.makedirs(src)
        meta = np.load(os.path.join(self.cache_dir, "meta.npz"),
                       allow_pickle=True)
        np.savez(os.path.join(src, "meta.npz"), session=meta["session"],
                 y=meta["y"])
        with open(os.path.join(src, "manifest.json"), "w") as f:
            json.dump({"config": {"T": 6, "stride_frames": 3,
                                  "hz": 30.0}}, f)
        man_path = os.path.join(self.cache_dir, "manifest.json")
        with open(man_path, encoding="utf-8") as f:
            man = json.load(f)
        man["source_cache"]["dir"] = src
        man["config"]["stride_frames"] = 3
        with open(man_path, "w", encoding="utf-8") as f:
            json.dump(man, f, indent=2)
        cache = TC.ComponentCache(self.cache_dir)
        B = (np.ones((2, 4, 4), dtype=np.float32) + 0.5)
        ref = SR.build_reference_object(
            B, sensor=cache.sensor, source={"dataset": "Manual"},
            condition={"subject": "S1"}, hz=30.0,
            units={"field": "unit", "s": "unit"})
        ref.update({
            "reference_id": "ref_S1", "recording_id": "S1a",
            "subject": "S1", "wear_condition": None,
            "frame_start": 10000, "frame_end": 10006, "valid": True})
        SR.attach_references_to_component_cache(
            self.cache_dir, [ref],
            protocol_note="direct_loso_no_target_reference")
        cache = TC.ComponentCache(self.cache_dir)
        res = IS.load_static_reference_scale(cache)
        self.assertTrue(res["available"])
        status = res["status_by_sample"]
        self.assertIn("valid", set(status.tolist()))
        self.assertIn("missing_reference", set(status.tolist()))
        # S2 samples have no reference and are never zero-filled
        for i in (3, 4, 5):
            self.assertEqual(status[i], "missing_reference")
            self.assertEqual(res["reason_by_sample"][i],
                             "no_reference_for_subject")
            self.assertTrue(np.isnan(res["values"][i]))
        self.assertEqual(len(res["unique_reference_ids"]), 1)
        # scale attribute preserves state; missing labels are absent (None),
        # not encoded as ordinary zero class
        nodes = IS.resolve_named_attribute(cache, "static_scale_s", res)
        self.assertFalse(nodes[0].get("skipped"))
        node = nodes[0]
        self.assertEqual(set(node["status"].tolist()),
                         {"valid", "missing_reference"})
        out_dir = os.path.join(self.tmp.name, "q")
        res_fit = IS.fit_assign_scalar_node(
            node, np.array([f"S{i // 3 + 1}" for i in range(6)],
                           dtype=object),
            np.array([f"k{i}" for i in range(6)], dtype=object),
            np.array([0, 1, 2], dtype=np.int64),
            {"source_val": np.array([0, 1, 2, 3, 4, 5],
                                    dtype=np.int64)},
            out_dir, 0, 1, "hash", "Manual")
        st = res_fit["scope_states"]["source_val"]
        self.assertEqual(st["status"][3], "missing_reference")
        self.assertIsNone(st["labels"][3])
        self.assertEqual(st["status"][0], "valid")
        # fit unit IDs are unique reference IDs, not duplicated windows
        payload = json.load(open(os.path.join(
            res_fit["quantizer_dir"], "fit_indices.json")))
        self.assertEqual(payload["fit_unit"], "unique_reference_ids")
        self.assertEqual(len(payload["fit_unit_ids"]), 1)
        self.assertEqual(payload["fit_unit_ids"][0], "ref_S1")

    def test_vector_attribute_not_auto_flattened_and_per_foot_split(self):
        # add a multi-column ref and explicit per-foot refs
        refs = dict(np.load(os.path.join(self.cache_dir, "refs.npz"),
                            allow_pickle=True))
        refs_path = os.path.join(self.cache_dir, "refs.npz")
        # unknown attribute skipped with reason
        res_unknown = IS.resolve_named_attribute(self.cache,
                                                 "not_registered_attr")
        self.assertTrue(res_unknown[0]["skipped"])
        self.assertIn("attribute_not_found", res_unknown[0]["reason"])
        # a known registered per-foot ref splits into two explicitly named
        # columns rather than one flattened numeric label
        refs["window_mean_total_load_per_foot"] = np.arange(
            12, dtype=np.float32).reshape(6, 2)
        np.savez(refs_path, **refs)
        cache2 = TC.ComponentCache(self.cache_dir)
        nodes = IS.resolve_named_attribute(
            cache2, "window_mean_total_load_per_foot")
        self.assertEqual(len(nodes), 2)
        self.assertEqual(nodes[0]["node_id"],
                         "attribute.window_mean_total_load_per_foot.foot0")
        self.assertEqual(nodes[1]["node_id"],
                         "attribute.window_mean_total_load_per_foot.foot1")
        self.assertTrue(all(not n.get("skipped") for n in nodes))
        # an arbitrary multi-column vector ref is refused, not flattened
        refs["unregistered_vector_ref"] = np.arange(
            18, dtype=np.float32).reshape(6, 3)
        np.savez(refs_path, **refs)
        cache3 = TC.ComponentCache(self.cache_dir)
        bad = IS.resolve_named_attribute(cache3, "unregistered_vector_ref")
        self.assertTrue(bad[0]["skipped"])
        self.assertIn("vector_attribute_multi_column_refused",
                      bad[0]["reason"])


class TestLatentBoundaries(unittest.TestCase):
    def test_all_invalid_and_insufficient_k_skip_records(self):
        with tempfile.TemporaryDirectory() as td:
            args = {
                "pca_variance": 0.95, "cluster_k": 5,
                "sensitivity_k": [3], "n_init": 2, "max_iter": 20,
                "tol": 1e-4, "seed": 0,
            }
            all_idx = np.arange(12, dtype=np.int64)
            train_idx = np.arange(0, 6, dtype=np.int64)
            scope_idx = {"source_val": np.arange(6, 12, dtype=np.int64)}
            z = np.random.RandomState(0).randn(12, 4)
            # all-invalid component keeps explicit event_undefined states
            st_all_inv = {
                "status": np.array(["event_undefined"] * 12, dtype=object),
                "reason": np.array(["no_event"] * 12, dtype=object),
                "valid_full": np.zeros(12, dtype=bool),
                "support_unverifiable": False,
            }
            out1 = os.path.join(td, "inv")
            r1 = IS.fit_latent_component(
                None, "event.invalid", z, all_idx, st_all_inv, train_idx,
                scope_idx, out1, 0, 1, args, "hash", "Synthetic")
            pca_params = json.load(open(os.path.join(
                r1["pca_dir"], "params.json")))
            self.assertEqual(pca_params["status"], "insufficient_data")
            qdir = os.path.join(out1, "quantizers", "latent.event.invalid")
            qp = json.load(open(os.path.join(qdir, "params.json")))
            self.assertEqual(qp["k_requested"], 5)
            self.assertEqual(qp["k_fit"], 5)  # not silently lowered
            self.assertEqual(qp["status"], "insufficient_data")
            st = r1["node_states"]["latent.event.invalid"][
                "scope_states"]["source_val"]
            self.assertTrue(all(x == "event_undefined"
                                for x in st["status"].tolist()))
            self.assertTrue(all(x is None for x in st["labels"].tolist()))
            # insufficient training count for k=5 with valid encodings
            st_valid = {
                "status": np.array(["valid"] * 12, dtype=object),
                "reason": np.array([""] * 12, dtype=object),
                "valid_full": np.ones(12, dtype=bool),
                "support_unverifiable": False,
            }
            out2 = os.path.join(td, "insuf")
            r2 = IS.fit_latent_component(
                None, "tiny", z, all_idx, st_valid,
                np.arange(0, 2, dtype=np.int64), scope_idx,
                out2, 0, 1, args, "hash", "Synthetic")
            qdir2 = os.path.join(out2, "quantizers", "latent.tiny")
            qp2 = json.load(open(os.path.join(qdir2, "params.json")))
            self.assertEqual(qp2["status"], "insufficient_data")
            self.assertEqual(qp2["k_requested"], 5)
            self.assertEqual(qp2["k_fit"], 5)
            self.assertIn("n_train_valid_2_lt_k_5", qp2["reason"])
            self.assertFalse(os.path.exists(os.path.join(
                qdir2, "centers.npy")))
            # sensitivity k=3 also insufficient here and separately recorded
            qp3 = json.load(open(os.path.join(qdir2, "k3", "params.json")))
            self.assertEqual(qp3["status"], "insufficient_data")
            self.assertEqual(qp3["k_requested"], 3)


class TestSyntheticInformationStructure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.fx = _build_synthetic_fixture(cls.root)
        cls.out = os.path.join(cls.root, "out_main")
        cls.res = IS.analyze_information_structure(
            components_dir=cls.fx["cache_dir"],
            encoder_dir=cls.fx["encoder_dir"],
            split_file=cls.fx["split_path"],
            folds=["0"],
            components=cls.fx["ids"],
            reference_component="field.full",
            task_target="action",
            attributes=["subject", "weight_kg", "static_scale_s",
                        "window_mean_total_load"],
            scopes=["source_val", "cross_test"],
            cluster_k=5, sensitivity_k=[3, 10],
            pca_variance=0.95, n_init=2, max_iter=20, tol=1e-4,
            seed=0, out_dir=cls.out, latent_dim=cls.fx["latent_dim"],
            device="cpu", max_display_points=10)
        cls.manifest = json.load(open(os.path.join(cls.out,
                                                   "manifest.json")))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_required_outputs_task_anchor_and_registry(self):
        out = self.out
        for fn in ("config.json", "manifest.json", "node_registry.json",
                   "sample_index.csv", "node_status.csv", "coverage.csv",
                   "discrete_labels.csv", "pair_relations.csv",
                   "state_relations.csv", "task_anchor_relations.csv",
                   "cluster_task_composition.csv", "relation_edges.csv",
                   "before_after_relations.csv", "multifold_summary.csv",
                   "linked_artifacts.json"):
            self.assertTrue(os.path.exists(os.path.join(out, fn)), fn)
        for d in ("pca", "quantizers", "figures", "supports"):
            self.assertTrue(os.path.isdir(os.path.join(out, d)), d)
        reg = json.load(open(os.path.join(out, "node_registry.json")))
        required = {"node_id", "node_kind", "source_component",
                    "treatment_id", "value_source", "unit",
                    "validity_rule", "native_unit_of_observation"}
        ids = [n["node_id"] for n in reg["nodes"]]
        self.assertEqual(len(ids), len(set(ids)))
        for n in reg["nodes"]:
            self.assertTrue(required.issubset(n.keys()), n["node_id"])
        # task.action is reserved and no other node occupies it
        self.assertEqual(ids.count("task.action"), 1)
        for nid in ("latent.field.full", "attribute.subject",
                    "attribute.weight_kg", "raw.field.full",
                    "state.latent.field.full", "attribute.window_mean_total_load"):
            self.assertIn(nid, ids)
        self.assertTrue(reg["task_action_reserved"])
        # static attribute missing is skipped with explicit reason only
        self.assertTrue(any(s["name"] == "static_scale_s" and
                            "static_reference" in s["reason"]
                            for s in self.manifest["skipped_attributes"]))
        # task action has original classes, not quantile bins
        tk_q = json.load(open(os.path.join(
            out, "quantizers", "task.action", "params.json")))
        self.assertEqual(tk_q["mode"], "original_categories")
        self.assertEqual(tk_q["categories"], ["a", "b", "c"])
        self.assertEqual(tk_q["bin_edges"], [])
        pairs = _read_csv(os.path.join(out, "pair_relations.csv"))
        required_pair = {
            "dataset", "fold", "scope", "source_node", "target_node",
            "k_source", "k_target", "n_source_available", "n_target_available",
            "n_pair", "n_recordings", "n_subjects", "n_reference_units",
            "occupied_source_classes", "occupied_target_classes",
            "H_source_bits", "H_target_bits", "I_bits", "expected_I_bits",
            "F", "expected_F", "C", "status", "reason", "split_hash",
            "support_id"}
        self.assertTrue(required_pair.issubset(pairs[0].keys()))
        self.assertGreater(len(pairs), 0)
        anchors = _read_csv(os.path.join(out,
                                         "task_anchor_relations.csv"))
        primary = [n["node_id"] for n in reg["nodes"]
                   if n.get("node_kind") in
                   ("task", "latent_encoded", "attribute")]
        # both directions exist for all primary nodes, including skipped ones
        for nid in self.res["manifest"]["attributes_resolved"] + \
                [f"latent.{c}" for c in self.fx["ids"]]:
            dirs = {(a["source_node"], a["target_node"])
                    for a in anchors}
            self.assertIn(("task.action", nid), dirs, nid)
            self.assertIn((nid, "task.action"), dirs, nid)
        # constant component skip record retained (never implicitly lowers k)
        const_rows = [r for r in anchors
                      if "latent.time.contact_duration_foot" in
                      (r["source_node"], r["target_node"])]
        self.assertTrue(const_rows)
        for r in const_rows:
            self.assertEqual(r["status"], "not_estimable")
            self.assertEqual(r["F"], "")
            self.assertEqual(r["C"], "")
            self.assertTrue(r["reason"])
        # missing weight samples are not ordinary classes
        dl = _read_csv(os.path.join(out, "discrete_labels.csv"))
        weight_missing = [r for r in dl if r["node_id"] ==
                          "attribute.weight_kg" and
                          r["status"] == "missing_observation"]
        self.assertTrue(weight_missing)
        self.assertTrue(all(r["Q"] == "" for r in weight_missing))
        # readout absent marked readout_not_supplied, not faked
        self.assertTrue(all(r["readout_status"] == "readout_not_supplied"
                            for r in anchors))
        ba = _read_csv(os.path.join(out, "before_after_relations.csv"))
        self.assertEqual(ba[0]["status"], "not_supplied")
        self.assertEqual(ba[0]["readout_status"], "readout_not_supplied")
        # task quantizer/state pca/quantizer files saved for main and
        # sensitivity ks
        for kdir in ("k3", "k10"):
            self.assertTrue(os.path.exists(os.path.join(
                out, "quantizers", "latent.field.full", kdir, "params.json")))
        pca_summary = json.load(open(os.path.join(
            out, "pca", "latent.field.full", "params.json")))
        self.assertEqual(pca_summary["svd_solver"], "full")
        self.assertFalse(pca_summary["whiten"])
        self.assertTrue(os.path.exists(os.path.join(
            out, "pca", "latent.field.full", "mean.npy")))
        self.assertTrue(os.path.exists(os.path.join(
            out, "pca", "latent.field.full",
            "explained_variance_ratio_full.npy")))

    def test_figures_fixed_points_joint_and_separate_state(self):
        out = self.out
        figs = self.manifest["figures"]
        by_kind = {}
        for f in figs:
            by_kind.setdefault(f["kind"], []).append(f)
            for ext in ("png", "svg", "pdf"):
                p = f["files"][ext]
                self.assertTrue(os.path.exists(p), p)
                raw = open(p, "rb").read(16)
                if ext == "png":
                    self.assertTrue(raw.startswith(b"\x89PNG"))
                elif ext == "svg":
                    txt = open(p, encoding="utf-8").read(16)
                    self.assertIn("<svg", txt)
                else:
                    self.assertTrue(raw.startswith(b"%PDF"))
        # action + identity required; continuous attribute has both variants
        action_files = [f["files"]["png"] for f in figs
                        if "action" in os.path.basename(f["files"]["png"])
                        and "overall_pca" in os.path.basename(
                            f["files"]["png"])]
        self.assertTrue(any("overall_pca_source_val_action" in p
                            for p in action_files))
        self.assertTrue(any("overall_pca_joint_display_action" in p
                            for p in action_files))
        self.assertTrue(any("overall_pca_source_val_subject" in
                            f["files"]["png"] for f in figs))
        self.assertTrue(any("weight_kg_continuous" in f["files"]["png"]
                            for f in figs))
        self.assertTrue(any("weight_kg_discrete" in f["files"]["png"]
                            for f in figs))
        # deterministic display subsample (cap=10) identical across panels
        disp = json.load(open(os.path.join(
            out, "display_indices", "display_source_val.json")))
        self.assertEqual(disp["n_display"], 10)
        self.assertEqual(disp["max_display_points"], 10)
        self.assertEqual(disp["random_state"], 0)
        self.assertEqual(len(disp["sample_indices"]), 10)
        panel_nd = set()
        for f in figs:
            if f["kind"].startswith("overall_pca") and \
                    f.get("scope") == "source_val":
                panel_nd.add(f.get("n_display"))
        self.assertEqual(panel_nd, {10})
        self.assertTrue(os.path.exists(os.path.join(
            out, "display_indices", "display_joint_display.json")))
        # skipped attribute reason is recorded, no fake panel
        self.assertTrue(any(s.get("attribute") == "static_scale_s" and
                            "attribute_skipped" in s.get("reason", "")
                            for s in self.manifest["figures_skipped"]))
        # cluster composition three separate variants
        for tag in ("counts", "row_proportion", "col_proportion"):
            self.assertTrue(any(f"cluster_action_{tag}_source_val" in
                                f["files"]["png"] for f in figs), tag)
        # bidirectional heatmaps F/C, plane, minimal graph, state separate
        self.assertTrue(any("relation_heatmap_F_source_val" in f["files"]["png"]
                            for f in figs))
        self.assertTrue(any("relation_heatmap_C_source_val" in f["files"]["png"]
                            for f in figs))
        self.assertTrue(any("relation_plane_source_val" in f["files"]["png"]
                            for f in figs))
        min_figs = [f for f in figs if f["kind"] ==
                    "minimal_relation_graph"]
        self.assertTrue(min_figs)
        self.assertTrue(all(f.get("task_node_retained") for f in min_figs))
        self.assertTrue(all(f.get("cropped_for_drawing_only")
                            for f in min_figs))
        state_figs = [f for f in figs if "state_relation" in f["kind"]]
        self.assertTrue(state_figs)
        self.assertTrue(all(f.get("separate_from_real_values")
                            for f in state_figs))
        # shown-edge sidecar exists even if task edges absent; task analytic
        # CSV exists
        shown = [p for p in os.listdir(os.path.join(out, "figures"))
                 if p.startswith("minimal_relation_graph_edges_shown_")]
        self.assertTrue(shown)
        # edge sources distinguish formula and statistical
        edges = _read_csv(os.path.join(out, "relation_edges.csv"))
        sources = set(e["edge_source"] for e in edges)
        self.assertIn("formula", sources)
        self.assertIn("statistical_relation", sources)
        # composition proportions consistent, missing classes recorded
        comp = _read_csv(os.path.join(out, "cluster_task_composition.csv"))
        self.assertTrue(comp)
        for r in comp:
            if int(r["cluster_total"]) > 0:
                self.assertIsNotNone(r["row_proportion_P_action_given_cluster"])
            else:
                self.assertEqual(r["row_proportion_P_action_given_cluster"], "")
        # state relations separate CSV and preserve states
        st_rows = _read_csv(os.path.join(out, "state_relations.csv"))
        self.assertTrue(st_rows)
        self.assertTrue(all(r["source_node"].startswith("state.") and
                            r["target_node"].startswith("state.")
                            for r in st_rows))

    def test_fit_boundary_modifying_eval_data_and_task_labels(self):
        # copy cache, modify only non-source-train rows and their task labels
        with tempfile.TemporaryDirectory() as td:
            mod_cache_dir = os.path.join(td, "Synthetic_components")
            shutil.copytree(self.fx["cache_dir"], mod_cache_dir)
            fold = splits.get_fold(self.fx["split_spec"], 0)
            train_set = set(int(x) for x in fold["train"])
            N = self.fx["N"]
            eval_ix = np.array([i for i in range(N) if i not in train_set],
                               dtype=np.int64)
            for cid in self.fx["ids"]:
                sp = TC.ComponentCache(mod_cache_dir).spec(cid)
                base = os.path.join(mod_cache_dir, sp["path"])
                xp = os.path.join(base, sp["X_file"])
                X = np.load(xp)
                X[eval_ix] = X[eval_ix] * 0.25 + 3.0
                np.save(xp, X)
            meta_path = os.path.join(mod_cache_dir, "meta.npz")
            z = dict(np.load(meta_path, allow_pickle=True))
            weight = np.array(z["weight_kg"], dtype=np.float32)
            weight[eval_ix] = 999.0
            z["weight_kg"] = weight
            y = np.array(z["y"], dtype=np.int64)
            y[eval_ix] = (y[eval_ix] + 1) % 3
            z["y"] = y
            np.savez(meta_path, **z)
            out_mod = os.path.join(td, "out_mod")
            IS.analyze_information_structure(
                components_dir=mod_cache_dir,
                encoder_dir=self.fx["encoder_dir"],
                split_file=self.fx["split_path"], folds=["0"],
                components=["field.full"],
                reference_component="field.full", task_target="action",
                attributes=["subject", "weight_kg"],
                scopes=["source_val", "cross_test"],
                cluster_k=5, sensitivity_k=[3, 10],
                pca_variance=0.95, n_init=2, max_iter=20, tol=1e-4,
                seed=0, out_dir=out_mod, latent_dim=self.fx["latent_dim"],
                device="cpu", max_display_points=10)
            # fitted PCA parameters identical (source train only)
            for fn in ("params.json", "mean.npy", "components_full.npy",
                       "projection_matrix_d95.npy"):
                a = os.path.join(self.out, "pca", "latent.field.full", fn)
                b = os.path.join(out_mod, "pca", "latent.field.full", fn)
                if fn.endswith(".json"):
                    ja = json.load(open(a))
                    jb = json.load(open(b))
                    for k in ("status", "d95", "effective_rank",
                              "pc1_variance_ratio", "pc2_variance_ratio",
                              "fit_indices_hash", "n_fit"):
                        self.assertEqual(ja.get(k), jb.get(k), k)
                else:
                    np.testing.assert_allclose(np.load(a), np.load(b),
                                               rtol=0, atol=1e-12)
            # fitted cluster centers identical
            for sub in ("", "k3", "k10"):
                a = os.path.join(self.out, "quantizers",
                                 "latent.field.full", sub, "centers.npy")
                b = os.path.join(out_mod, "quantizers",
                                 "latent.field.full", sub, "centers.npy")
                np.testing.assert_allclose(np.load(a), np.load(b),
                                           rtol=0, atol=1e-12)
                pa = json.load(open(os.path.join(
                    self.out, "quantizers", "latent.field.full", sub,
                    "params.json")))
                pb = json.load(open(os.path.join(
                    out_mod, "quantizers", "latent.field.full", sub,
                    "params.json")))
                self.assertEqual(pa["fit_signature"], pb["fit_signature"])
            # weight bin quantizer fit unchanged (unique subject records)
            wa = json.load(open(os.path.join(
                self.out, "quantizers", "attribute.weight_kg",
                "params.json")))
            wb = json.load(open(os.path.join(
                out_mod, "quantizers", "attribute.weight_kg",
                "params.json")))
            self.assertEqual(wa["categories"], wb["categories"])
            self.assertEqual(wa["bin_edges"], wb["bin_edges"])
            self.assertEqual(wa["fit_signature"], wb["fit_signature"])
            # task labels did not enter unsupervised fits: evaluator task
            # labels actually changed in modified run
            anchor_mod = _read_csv(os.path.join(
                out_mod, "task_anchor_relations.csv"))
            self.assertTrue(any(a["scope"] == "source_val" and
                                a["task_classes_observed"] == "3"
                                for a in anchor_mod))
            # PCA label-region partitioners fitted on source train only:
            # modifying eval coords/labels leaves centers and signature equal
            reg_a = json.load(open(os.path.join(
                self.out, "pca_label_regions.json")))
            reg_b = json.load(open(os.path.join(
                out_mod, "pca_label_regions.json")))
            def _m(reg):
                return [m for m in reg["models"]
                        if m.get("coordinate_component") == "field.full"
                        and m.get("base_node") == "task.action"][0]
            ma, mb = _m(reg_a), _m(reg_b)
            self.assertEqual(ma["status"], "valid")
            self.assertEqual(ma["fit_signature"], mb["fit_signature"])
            self.assertEqual(ma["fit_indices_hash"], mb["fit_indices_hash"])
            self.assertEqual(ma["classes"], mb["classes"])
            self.assertEqual(ma["centers"], mb["centers"])
            self.assertEqual(ma["fit_support"], "source_train")

    def test_encoder_validation_rejects_wrong_fold_env_split_dataset(self):
        fold0 = splits.get_fold(self.fx["split_spec"], 0)
        fold1 = splits.get_fold(self.fx["split_spec"], 1)
        cache = TC.ComponentCache(self.fx["cache_dir"])
        base_dir = self.fx["encoder_dir"]
        # original fold0 encoder validates for fold0
        ed, meta = IS.validate_fold_encoder(
            cache, self.fx["encoder_dir"], 0, fold0,
            self.fx["split_spec"])
        self.assertTrue(os.path.exists(ed))
        self.assertEqual(meta["fold"], 0)
        # same encoder directory rejected for fold1
        with self.assertRaises(ValueError):
            IS.validate_fold_encoder(cache, self.fx["encoder_dir"], 1,
                                     fold1, self.fx["split_spec"])
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(base_dir, "index.json")) as f:
                idx = json.load(f)

            def _make(mutate):
                d = tempfile.mkdtemp(dir=td)
                shutil.copy(os.path.join(base_dir, "index.json"),
                            os.path.join(d, "index.json"))
                cur = json.loads(json.dumps(idx))
                mutate(cur)
                with open(os.path.join(d, "index.json"), "w") as f:
                    json.dump(cur, f)
                return d
            bad_split = _make(lambda c: c.update(
                {"split_hash": "0" * 64, "test_env_name": c.get(
                    "test_env_name")}))
            with self.assertRaises(ValueError):
                IS.validate_fold_encoder(cache, bad_split, 0, fold0,
                                         self.fx["split_spec"])
            bad_data = _make(lambda c: c.update(
                {"dataset": "OtherDataset"}))
            with self.assertRaises(ValueError):
                IS.validate_fold_encoder(cache, bad_data, 0, fold0,
                                         self.fx["split_spec"])
            bad_env = _make(lambda c: c.update({
                "test_env_name": "OTHER_ENV",
                "excluded_test_env_name": "OTHER_ENV"}))
            with self.assertRaises(ValueError):
                IS.validate_fold_encoder(cache, bad_env, 0, fold0,
                                         self.fx["split_spec"])
            diag = _make(lambda c: c.update({
                "training_mode": "all_data_diagnostic_non_official",
                "formal_loso": False, "leaks_test_env": True}))
            with self.assertRaises(ValueError):
                IS.validate_fold_encoder(cache, diag, 0, fold0,
                                         self.fx["split_spec"])

    def test_missing_task_labels_and_missing_encoder_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            cdir = os.path.join(td, "Synthetic_components")
            shutil.copytree(self.fx["cache_dir"], cdir)
            meta_path = os.path.join(cdir, "meta.npz")
            z = dict(np.load(meta_path, allow_pickle=True))
            z["y"] = np.full_like(z["y"], -1)
            np.savez(meta_path, **z)
            cache = TC.ComponentCache(cdir)
            with self.assertRaises(ValueError):
                IS.resolve_task_labels(cache)
            with self.assertRaises(ValueError):
                IS.analyze_information_structure(
                    components_dir=cdir,
                    encoder_dir=self.fx["encoder_dir"],
                    split_file=self.fx["split_path"], folds=["0"],
                    components=["field.full"],
                    out_dir=os.path.join(td, "out_bad_task"),
                    latent_dim=self.fx["latent_dim"], device="cpu",
                    max_display_points=5)
            # missing encoder checkpoint directory fails explicitly (no
            # random fallback)
            empty_enc = os.path.join(td, "empty_encoders")
            os.makedirs(empty_enc)
            with self.assertRaises((FileNotFoundError, ValueError,
                                    KeyError)):
                IS.analyze_information_structure(
                    components_dir=self.fx["cache_dir"],
                    encoder_dir=empty_enc,
                    split_file=self.fx["split_path"], folds=["0"],
                    components=["field.full"],
                    attributes=["subject"],
                    out_dir=os.path.join(td, "out_bad_enc"),
                    latent_dim=self.fx["latent_dim"], device="cpu",
                    max_display_points=5)

    def test_pca_label_region_outputs_stats_and_dashed_figures(self):
        out = self.out
        for fn in ("pca_label_regions.json",
                   "pca_label_regions_fit_indices.npz",
                   "pca_label_region_consistency.csv",
                   "pca_label_region_consistency.json"):
            self.assertTrue(os.path.exists(os.path.join(out, fn)), fn)
        cfg = json.load(open(os.path.join(out, "config.json")))
        rset = cfg["pca_label_region_settings"]
        self.assertTrue(rset["enabled"])
        self.assertTrue(rset["default_enabled"])
        self.assertEqual(rset["method"], IS.REGION_METHOD_NAME)
        self.assertEqual(rset["fit_support"], "source_train")
        self.assertTrue(rset["does_not_alter_formal_metrics"])
        self.assertEqual(rset["boundary_style"], "dashed")
        self.assertIn("required_task_anchor_included", rset)
        man = self.manifest
        self.assertIn("pca_label_regions", man)
        self.assertIn("pca_label_region_consistency_csv", man["files"])
        self.assertIn("pca_label_regions", man["files"])
        reg = json.load(open(os.path.join(out, "node_registry.json")))
        self.assertIn("pca_label_regions", reg)
        self.assertEqual(reg["pca_label_regions"]["method"],
                         IS.REGION_METHOD_NAME)
        rj = json.load(open(os.path.join(out, "pca_label_regions.json")))
        self.assertTrue(rj["enabled"])
        self.assertEqual(rj["fit_support"], "source_train")
        self.assertTrue(rj["display_plane_only"])
        models = rj["models"]
        base_m = [m for m in models
                  if m["coordinate_component"] == "field.full" and
                  m["base_node"] == "task.action"][0]
        self.assertEqual(base_m["status"], "valid")
        self.assertGreaterEqual(len(base_m["centers"]), 2)
        self.assertEqual(base_m["fit_support"], "source_train")
        self.assertTrue(base_m["fit_indices_hash"])
        self.assertTrue(base_m["fit_signature"])
        self.assertEqual(len(base_m["fit_indices"]), base_m["n_fit"])
        # optional subject base has only one source-train class in this
        # fold fixture -> skipped with explicit reason (no fabricated region)
        subj_m = [m for m in models
                  if m["coordinate_component"] == "field.full" and
                  m["base_node"] == "attribute.subject"]
        if subj_m:
            self.assertNotEqual(subj_m[0]["status"], "valid")
            self.assertEqual(subj_m[0]["reason"],
                             "fewer_than_2_classes_on_source_train")
        # constant component PCA coordinate -> region skipped, no PC2
        const_m = [m for m in models
                   if m["coordinate_component"] ==
                   "time.contact_duration_foot" and
                   m["base_node"] == "task.action"][0]
        self.assertEqual(const_m["status"], "not_estimable")
        self.assertIn("pca_constant", const_m["reason"])
        self.assertEqual(const_m["centers"], [])
        figs = man["figures"]
        kinds = [f["kind"] for f in figs]
        self.assertIn("pca_label_region_base", kinds)
        self.assertIn("pca_label_region_overlay", kinds)
        base_figs = [f for f in figs if f["kind"] ==
                     "pca_label_region_base"]
        overlay_figs = [f for f in figs if f["kind"] ==
                        "pca_label_region_overlay"]
        self.assertTrue(base_figs)
        self.assertTrue(overlay_figs)
        # reference common PCA base and derived overlay same points/view
        ref_base = [f for f in base_figs
                    if f.get("coordinate_component") == "field.full" and
                    f.get("base_node") == "task.action" and
                    f.get("scope") == "source_val"][0]
        disp = json.load(open(os.path.join(
            out, "display_indices", "display_source_val.json")))
        expected_hash = IS.hash_indices(disp["sample_indices"])
        self.assertEqual(ref_base["display_sample_indices_hash"],
                         expected_hash)
        self.assertEqual(ref_base["n_display"], disp["n_display"])
        self.assertEqual(ref_base["fit_support"], "source_train")
        self.assertEqual(ref_base["display_support"], "source_val")
        self.assertEqual(ref_base["boundary_style"], "dashed")
        self.assertTrue(ref_base["region_background"])
        self.assertGreater(ref_base["region_boundary_segments"], 0)
        self.assertEqual(ref_base["fit_indices_hash"],
                         base_m["fit_indices_hash"])
        ref_overlays = [f for f in overlay_figs
                        if f.get("coordinate_component") == "field.full" and
                        f.get("base_node") == "task.action" and
                        f.get("scope") == "source_val"]
        self.assertTrue(ref_overlays)
        overlay_nodes = {f.get("overlay_node") for f in ref_overlays}
        self.assertIn("attribute.weight_kg", overlay_nodes)
        self.assertIn("latent.load.total", overlay_nodes)
        for f in ref_overlays:
            self.assertEqual(f["display_sample_indices_hash"],
                             expected_hash)
            self.assertEqual(f["n_display"], ref_base["n_display"])
            self.assertEqual(f["view_xlim"], ref_base["view_xlim"])
            self.assertEqual(f["view_ylim"], ref_base["view_ylim"])
            self.assertEqual(f["coordinate_component"], "field.full")
            self.assertTrue(f["displayed_points_identical_to_base_panel"])
            self.assertTrue(f["view_identical_to_base_panel"])
            self.assertEqual(f["boundary_style"], "dashed")
            self.assertTrue(f["region_background"])
            self.assertTrue(f[
                "not_for_cross_encoder_axis_comparison"])
            self.assertTrue(f["is_descriptive_display_only"])
            for ext in ("png", "svg", "pdf"):
                self.assertTrue(os.path.exists(f["files"][ext]))
            svg_txt = open(f["files"]["svg"], encoding="utf-8").read()
            self.assertIn("stroke-dasharray", svg_txt)
            png = open(f["files"]["png"], "rb").read(8)
            self.assertTrue(png.startswith(b"\x89PNG"))
            pdf = open(f["files"]["pdf"], "rb").read(8)
            self.assertTrue(pdf.startswith(b"%PDF"))
        # non-reference component PCA base panels use their own coordinate
        # component and do not contain cross-encoder overlays
        nonref_base = [f for f in base_figs
                       if f.get("coordinate_component") == "load.total"]
        self.assertTrue(nonref_base)
        self.assertTrue(all("encoder_specific" in f["coordinate_space"]
                            for f in nonref_base))
        self.assertTrue(all(f["coordinate_component"] == "field.full"
                            for f in overlay_figs))
        # dashed boundary visible also in base figure SVG
        base_svg = open(ref_base["files"]["svg"], encoding="utf-8").read()
        self.assertIn("stroke-dasharray", base_svg)
        # consistency CSV / JSON outputs and descriptive flags
        crows = _read_csv(os.path.join(
            out, "pca_label_region_consistency.csv"))
        self.assertTrue(crows)
        row_kinds = set(r["row_kind"] for r in crows)
        self.assertIn("base_region_summary", row_kinds)
        self.assertIn("overlay_summary", row_kinds)
        self.assertIn("overlay_confusion", row_kinds)
        self.assertIn("base_region_confusion", row_kinds)
        self.assertIn("overlay_continuous_by_region", row_kinds)
        for r in crows:
            self.assertEqual(r[
                "is_descriptive_display_region_consistency"], "True")
            self.assertEqual(r[
                "not_formal_readout_or_prediction_performance"], "True")
            self.assertEqual(r["not_causal_interpretation"], "True")
            self.assertEqual(r[
                "not_for_cross_encoder_axis_comparison"], "True")
            self.assertEqual(r["fit_support"], "source_train")
            self.assertEqual(r["region_method"], IS.REGION_METHOD_NAME)
        base_sum = [r for r in crows
                    if r["row_kind"] == "base_region_summary" and
                    r["coordinate_component"] == "field.full" and
                    r["base_node"] == "task.action" and
                    r["scope"] == "source_val"][0]
        self.assertGreater(float(base_sum["n_display_support"]), 0)
        self.assertGreaterEqual(float(base_sum["base_region_agreement_rate"]),
                                0.0)
        self.assertLessEqual(float(base_sum["base_region_agreement_rate"]),
                             1.0)
        self.assertGreaterEqual(float(base_sum["base_region_purity"]), 0.0)
        ov_sum = [r for r in crows
                  if r["row_kind"] == "overlay_summary" and
                  r["coordinate_component"] == "field.full" and
                  r["base_node"] == "task.action" and
                  r["scope"] == "source_val" and
                  r["derived_node"] == "latent.load.total"][0]
        self.assertEqual(ov_sum["status"], "valid")
        self.assertGreater(float(ov_sum["weighted_derived_region_purity"]),
                           0.0)
        self.assertGreaterEqual(
            float(ov_sum["derived_region_agreement_rate"]), 0.0)
        self.assertLessEqual(
            float(ov_sum["derived_region_agreement_rate"]), 1.0)
        # confusion counts sum to n_pair for one derived/base/scope block
        conf = [r for r in crows
                if r["row_kind"] == "overlay_confusion" and
                r["coordinate_component"] == "field.full" and
                r["base_node"] == "task.action" and
                r["scope"] == "source_val" and
                r["derived_node"] == "latent.load.total"]
        self.assertTrue(conf)
        self.assertEqual(sum(int(r["derived_label_count"]) for r in conf),
                         int(ov_sum["n_pair"]))
        cj = json.load(open(os.path.join(
            out, "pca_label_region_consistency.json")))
        self.assertTrue(cj[
            "is_descriptive_display_region_consistency"])
        self.assertTrue(cj[
            "not_formal_readout_or_prediction_performance"])
        self.assertTrue(cj["not_causal_interpretation"])
        self.assertTrue(cj["summaries"])
        # skip records recorded for constant overlay / subject / constant PCA
        skips = man["figures_skipped"]
        self.assertTrue(any(s.get("kind") == "pca_label_region_overlay" and
                            s.get("overlay_node") ==
                            "latent.time.contact_duration_foot"
                            for s in skips))

    def test_cli_wiring_smoke(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "cli_out")
            env = os.environ.copy()
            env["PYTHONPATH"] = DOMAINBED_ROOT + os.pathsep + env.get(
                "PYTHONPATH", "")
            cmd = [sys.executable, "-m",
                   "domainbed.scripts.analyze_information_structure",
                   "--components_dir", self.fx["cache_dir"],
                   "--encoder_dir", self.fx["encoder_dir"],
                   "--split_file", self.fx["split_path"],
                   "--folds", "0", "--components", "field.full",
                   "--reference_component", "field.full",
                   "--task_target", "action",
                   "--attributes", "subject", "weight_kg",
                   "--scopes", "source_val", "cross_test",
                   "--cluster_k", "5", "--sensitivity_k", "3",
                   "--pca_variance", "0.95", "--n_init", "2",
                   "--max_iter", "20", "--tol", "1e-4", "--seed", "0",
                   "--out_dir", out_dir,
                   "--latent_dim", str(self.fx["latent_dim"]),
                   "--device", "cpu", "--max_display_points", "6",
                   "--max_edges_per_target", "2",
                   "--disable_pca_label_regions"]
            res = subprocess.run(cmd, cwd=DOMAINBED_ROOT, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("Information-structure analysis", res.stdout)
            for fn in ("config.json", "manifest.json",
                       "node_registry.json", "task_anchor_relations.csv",
                       "pair_relations.csv",
                       "before_after_relations.csv"):
                self.assertTrue(os.path.exists(os.path.join(out_dir, fn)),
                                fn)
            self.assertTrue(os.path.exists(os.path.join(
                out_dir, "figures", "overall_pca_source_val_action.png")))
            # explicit switch disabled the new label-region figures/output
            cfg_cli = json.load(open(os.path.join(out_dir, "config.json")))
            self.assertFalse(cfg_cli["pca_label_region_settings"]["enabled"])
            rj_cli = json.load(open(os.path.join(
                out_dir, "pca_label_regions.json")))
            self.assertFalse(rj_cli["enabled"])
            self.assertEqual(rj_cli["status"], "disabled")
            man_cli = json.load(open(os.path.join(out_dir,
                                                  "manifest.json")))
            self.assertFalse(any(f["kind"].startswith("pca_label_region")
                                 for f in man_cli["figures"]))

    def test_multifold_separate_quantizers_and_scalar_summary(self):
        with tempfile.TemporaryDirectory() as td:
            root_enc = os.path.join(td, "enc_root")
            os.makedirs(root_enc)
            f0 = os.path.join(root_enc, "fold0")
            f1 = os.path.join(root_enc, "fold1")
            shutil.copytree(self.fx["encoder_dir"], f0)
            shutil.copytree(self.fx["encoder_dir"], f1)
            with open(os.path.join(f1, "index.json"), encoding="utf-8") as f:
                idx = json.load(f)
            fold1 = splits.get_fold(self.fx["split_spec"], 1)
            env1 = self.fx["split_spec"]["env_names"][int(
                fold1["test_env"])]
            idx.update({"fold": 1, "test_env": int(fold1["test_env"]),
                        "test_env_name": env1,
                        "excluded_test_env_name": env1})
            with open(os.path.join(f1, "index.json"), "w",
                      encoding="utf-8") as f:
                json.dump(idx, f)
            out = os.path.join(td, "out_mf")
            res = IS.analyze_information_structure(
                components_dir=self.fx["cache_dir"],
                encoder_dir=root_enc,
                split_file=self.fx["split_path"], folds=["0", "1"],
                components=["field.full"], reference_component="field.full",
                task_target="action", attributes=["subject", "weight_kg"],
                scopes=["source_val", "cross_test"], cluster_k=5,
                sensitivity_k=[3], pca_variance=0.95, n_init=2,
                max_iter=20, tol=1e-4, seed=0, out_dir=out,
                latent_dim=self.fx["latent_dim"], device="cpu",
                max_display_points=6)
            self.assertEqual(res["counts"]["nodes"] > 0, True)
            # each fold has independent PCA/quantizer parameters/centers
            for fid in (0, 1):
                self.assertTrue(os.path.exists(os.path.join(
                    out, "pca", "latent.field.full", f"fold{fid}",
                    "params.json")))
                self.assertTrue(os.path.exists(os.path.join(
                    out, "quantizers", "latent.field.full", f"fold{fid}",
                    "centers.npy")))
            pairs = _read_csv(os.path.join(out, "pair_relations.csv"))
            self.assertEqual(set(p["fold"] for p in pairs), {"0", "1"})
            # task anchor rows / relation rows never merge cluster IDs across
            # folds: fold column is explicit on every row
            self.assertTrue(all(p["fold"] in ("0", "1") for p in pairs))
            mf = _read_csv(os.path.join(out, "multifold_summary.csv"))
            self.assertTrue(any(r["n_folds"] == "2" for r in mf))
            dl = _read_csv(os.path.join(out, "discrete_labels.csv"))
            self.assertEqual(set(r["fold"] for r in dl), {"0", "1"})
            figs = json.load(open(os.path.join(out, "manifest.json")))[
                "figures"]
            self.assertTrue(any("fold0_" in os.path.basename(
                f["files"]["png"]) for f in figs if "overall_pca" in
                f["kind"]))
            self.assertTrue(any("fold1_" in os.path.basename(
                f["files"]["png"]) for f in figs if "overall_pca" in
                f["kind"]))

    def test_before_after_paired_stage2_common_support_and_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            cache = TC.ComponentCache(self.fx["cache_dir"])
            spec = self.fx["split_spec"]
            s2dir = os.path.join(td, "stage2")
            gen = S2.generate_treated_component_cache(
                cache, "field.full", "N_z", os.path.join(s2dir,
                                                         "treated_cache"),
                shared_split_id=spec["hash"])
            self.assertTrue(gen["written"])
            tc = TC.ComponentCache(os.path.join(s2dir, "treated_cache"))
            cmp_res = S2.compare_components_before_after(
                cache, tc, "field.full", "N_z", spec, s2dir,
                split_file=self.fx["split_path"], fold_ids=[0],
                probe_families=["linear"], probe_steps=2, epochs=1,
                max_steps=1, batch_size=8,
                latent_dim=self.fx["latent_dim"], max_train=20,
                max_val=20, max_test=20, recovery_steps=1,
                combo_partner_ids=["load.total"], seed=0, device="cpu")
            self.assertFalse(cmp_res["manifest"].get("skipped"))
            out_ba = os.path.join(td, "out_ba")
            res = IS.analyze_information_structure(
                components_dir=self.fx["cache_dir"],
                encoder_dir=self.fx["encoder_dir"],
                split_file=self.fx["split_path"], folds=["0"],
                components=["field.full"],
                reference_component="field.full", task_target="action",
                attributes=["subject", "weight_kg"],
                scopes=["source_val", "cross_test"], cluster_k=5,
                sensitivity_k=[],
                pca_variance=0.95, n_init=2, max_iter=20, tol=1e-4,
                seed=0, out_dir=out_ba,
                latent_dim=self.fx["latent_dim"], device="cpu",
                max_display_points=8, stage2_dir=s2dir)
            rows = _read_csv(os.path.join(out_ba,
                                          "before_after_relations.csv"))
            self.assertTrue(rows)
            self.assertNotEqual(rows[0]["status"], "not_supplied")
            est = [r for r in rows if r["status"] == "estimable"]
            self.assertTrue(est)
            for r in est:
                self.assertEqual(r["support_identical_before_after"], "True")
                self.assertEqual(r["support_id_before"], r["support_id_after"])
                self.assertEqual(r["common_support_id"],
                                 r["support_id_before"])
                self.assertEqual(r["fit_indices_identical_fit_source_shared"],
                                 "True")
                self.assertEqual(r["n_fit_common"], "20")
                self.assertTrue(r["fit_signature_before"])
                self.assertTrue(r["fit_signature_after"])
            # readout links are populated from existing stage2 artifacts
            self.assertTrue(any(r["readout_status"] == "available" and
                                r["delta_U_action"] != "" and
                                r["action_acc_before"] != ""
                                for r in rows))
            self.assertTrue(any(r["scope"] == "cross_test" and
                                r["B_cross_action"] != "" for r in rows))
            self.assertTrue(any(r["restoration_status"] == "applied" and
                                r["restoration_max_abs_error"] != ""
                                for r in rows))
            # before/after quantizers and PCA dirs exist and fit indices
            # are identical across before/after branches
            qb = os.path.join(out_ba, "quantizers",
                              "latent.field.full::before", "fit_indices.json")
            qa = os.path.join(out_ba, "quantizers",
                              "latent.field.full::N_z", "fit_indices.json")
            self.assertTrue(os.path.exists(qb))
            self.assertTrue(os.path.exists(qa))
            ib = json.load(open(qb))
            ia = json.load(open(qa))
            self.assertEqual(ib["fit_sample_indices"],
                             ia["fit_sample_indices"])
            self.assertTrue(os.path.exists(os.path.join(
                out_ba, "pca", "latent.field.full::before", "params.json")))
            self.assertTrue(os.path.exists(os.path.join(
                out_ba, "pca", "latent.field.full::N_z", "params.json")))
            self.assertTrue(os.path.exists(os.path.join(
                out_ba, "figures", "before_after_summary.png")))
            reg = json.load(open(os.path.join(out_ba,
                                              "node_registry.json")))
            nids = {n["node_id"] for n in reg["nodes"]}
            self.assertIn("latent.field.full::before", nids)
            self.assertIn("latent.field.full::N_z", nids)
            self.assertIn("treated.field.full::N_z", nids)
            # wrong split hash in paired artifact is rejected explicitly
            bad_dir = os.path.join(td, "bad_stage2")
            os.makedirs(bad_dir)
            with open(os.path.join(s2dir, "manifest.json")) as f:
                bad_man = json.load(f)
            bad_man["split_hash"] = "0" * 64
            with open(os.path.join(bad_dir, "manifest.json"), "w") as f:
                json.dump(bad_man, f)
            with self.assertRaises(ValueError):
                IS.analyze_before_after(
                    bad_dir, cache, spec, os.path.join(td, "bad_out"),
                    "Synthetic", {"scopes": ["source_val"],
                                  "latent_dim": 8, "device": "cpu",
                                  "cluster_k": 5, "pca_variance": 0.95,
                                  "n_init": 2, "max_iter": 20, "tol": 1e-4,
                                  "seed": 0},
                    None, None, [], None, None, [0], {}, [])


if __name__ == "__main__":
    unittest.main()
