"""Unit and smoke tests for Stage-1 tactile component framework."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from domainbed import tactile_components as TC
from domainbed import networks
from domainbed import component_analysis as CA
from domainbed.lib import misc, splits
from domainbed.scripts import pretrain_component_encoder as PT
from domainbed.scripts import analyze_components as AC


DOMAINBED_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__),
                                              "..", ".."))


def _make_sensor(H=2, W=2, hz=30.0, theta=0.5, ref_weight=None,
                 unit="unit", load_unit="unit", calibrated=True,
                 theta_mode="fixed"):
    coords = np.zeros((2, H, W, 2), dtype=np.float32)
    for f in range(2):
        for h in range(H):
            for w in range(W):
                coords[f, h, w] = [w / max(W - 1, 1), h / max(H - 1, 1)]
    area = np.ones((2, H, W), dtype=np.float32)
    active = np.ones((2, H, W), dtype=bool)
    # longitudinal regions along W: 3 regions if W>=3 else split flat
    if W >= 3:
        b = np.linspace(0, W, 4).astype(int)
        rm = []
        names = []
        for i in range(3):
            m = np.zeros((H, W), dtype=bool)
            m[:, b[i]:max(b[i + 1], b[i] + 1)] = True
            rm.append(m)
            names.append(f"r{i}")
        rm = np.stack(rm, axis=0)
    else:
        flat = H * W
        r0 = np.zeros(flat, bool); r0[:max(1, flat // 3)] = True
        r1 = np.zeros(flat, bool); r1[max(1, flat // 3):max(2, 2 * flat // 3)] = True
        r2 = np.zeros(flat, bool); r2[max(2, 2 * flat // 3):] = True
        if flat == 1:
            r0[:] = True
        rm = np.stack([r0.reshape(H, W), r1.reshape(H, W), r2.reshape(H, W)])
        names = ["r0", "r1", "r2"]
    return {
        "dataset": "Synthetic",
        "H": H, "W": W, "hz": hz,
        "unit": unit, "unit_is_calibrated": calibrated,
        "load_unit": load_unit, "physical_note": "synthetic test units",
        "coords": coords, "coords_order": ["AP", "ML"],
        "coords_unit": "normalized_0_1", "coords_source": "test",
        "coords_note": "",
        "cell_area": area, "cell_area_explicit": not np.allclose(area, 1.0),
        "cell_area_unit": "area_unit", "cell_area_note": "",
        "active_mask": active, "active_mask_source": "explicit_config",
        "active_mask_note": "",
        "theta": theta, "theta_mode": theta_mode,
        "theta_frac": 0.2 if theta_mode != "fixed" else None,
        "theta_unit": unit, "theta_source": "test",
        "region_names": names, "region_masks": rm,
        "region_definition": {},
        "coord_origin": np.array([0.0, 0.0], dtype=np.float32),
        "coord_scale_value": np.array([1.0, 1.0], dtype=np.float32),
        "reference_weight": ref_weight,
        "weight_norm_unavailable_reason": None if ref_weight else "test none",
        "raw_config": {},
    }


def _config():
    return TC.load_component_config()


class TestTactileComponentPhysics(unittest.TestCase):
    def setUp(self):
        self.cfg = _config()
        T = 6
        H, W = 4, 4
        # deterministic nonnegative field: load varies over time
        rng = np.random.RandomState(0)
        x = rng.rand(2, T, 2, H, W).astype(np.float32)
        # make foot 1 entirely zero (no contact) to test validity
        x[:, :, 1, :, :] = 0.0
        # known contact pattern foot0 cell(0,0): active at t=1,2,3
        x[0, :, 0, 0, 0] = 0.0
        x[0, 1:4, 0, 0, 0] = 2.0
        self.X = x
        self.sensor = _make_sensor(H=H, W=W, hz=30.0, theta=0.5)
        ids = ["field.full", "load.total", "load.region", "field.mean",
               "field.peak", "field.integral", "field.snapshot", "field.diff",
               "load.rate", "mask.contact", "area.contact", "area.rate",
               "contact.centroid", "contact.moment", "dist.relative",
               "dist.region_ratio", "dist.cop", "dist.load_moment",
               "dist.cop_velocity", "dist.rate", "time.first_contact",
               "time.last_contact", "time.peak_time",
               "time.contact_duration_map", "time.peak_time_foot",
               "time.contact_duration_foot", "time.post_contact_peak_region",
               "time.region_load_diff", "bilateral.split", "bilateral.sum",
               "bilateral.diff", "bilateral.asymmetry",
               "bilateral.event_diff", "norm.weight", "norm.frame_total",
               "norm.region_ratio", "norm.coord_cop", "norm.phase_field",
               "norm.zscore_field"]
        self.comps, self.refs = TC.compute_components(
            x, self.sensor, config=self.cfg, component_ids=ids)
        self.ctx = TC.ComponentContext(
            x, self.sensor, {"hz": 30.0, **self.cfg["component_config"]})

    def test_shapes_validity_and_schema(self):
        for cid, item in self.comps.items():
            X, V, spec = item["X"], item["V"], item["spec"]
            self.assertEqual(X.shape[1:], V.shape[1:], cid)
            self.assertEqual(list(X.shape[1:]), spec["shape"], cid)
            self.assertIn(spec["physical_group"], set(TC.FIVE_GROUPS) |
                          {"reference"}, cid)
            self.assertIn(spec["output_config"], TC.OUTPUT_CONFIGS, cid)
            self.assertIn("operator_chain", spec)
            self.assertIn("params", spec)
            if spec["kind"] == "binary":
                self.assertTrue(set(np.unique(X)).issubset({0, 1}), cid)

    def test_load_region_ratio_identities(self):
        F = self.comps["field.full"]["X"]
        L, V_L = self.comps["load.total"]["X"], self.comps["load.total"]["V"]
        self.assertTrue(np.allclose(L, F.sum(axis=(3, 4)), atol=1e-4))
        Lr = self.comps["load.region"]["X"]
        self.assertTrue(np.allclose(Lr.sum(axis=-1), L, atol=1e-4))
        qr = self.comps["dist.region_ratio"]["X"]
        Vqr = self.comps["dist.region_ratio"]["V"]
        good = Vqr & (V_L[..., None])
        Lb = np.broadcast_to(L[..., None], qr.shape)
        self.assertTrue(np.allclose(
            qr[good], (Lr / np.where(np.abs(Lb) > 1e-8, Lb, 1.0))[good],
            atol=1e-4))
        # region ratio sums to 1 across regions where L>0
        good3 = Vqr.all(axis=-1) & V_L
        self.assertTrue(np.allclose(qr.sum(axis=-1)[good3], 1.0, atol=1e-4))

    def test_load_distribution_and_cop(self):
        F = self.comps["field.full"]["X"]
        q = self.comps["dist.relative"]["X"]
        Vq = self.comps["dist.relative"]["V"]
        L = self.comps["load.total"]["X"]
        self.assertTrue(np.allclose(
            np.where(Vq, F, 0.0),
            np.where(Vq, q * L[:, :, :, None, None], 0.0), atol=1e-4))
        good = Vq.any(axis=(3, 4))
        self.assertTrue(np.allclose(q[good].sum(axis=(-2, -1)), 1.0,
                                    atol=1e-4))
        cop = self.comps["dist.cop"]["X"]
        Vc = self.comps["dist.cop"]["V"]
        coords = self.sensor["coords"]
        # COP lies within coordinate min/max where valid
        valid = Vc[..., 0]
        self.assertTrue(np.all(cop[valid][:, 0] >= coords[..., 0].min() - 1e-4))
        self.assertTrue(np.all(cop[valid][:, 0] <= coords[..., 0].max() + 1e-4))
        self.assertTrue(np.all(cop[valid][:, 1] >= coords[..., 1].min() - 1e-4))
        self.assertTrue(np.all(cop[valid][:, 1] <= coords[..., 1].max() + 1e-4))
        # load moment symmetric positive semidefinite (2x2)
        K = self.comps["dist.load_moment"]["X"]
        VK = self.comps["dist.load_moment"]["V"]
        self.assertTrue(np.allclose(
            K[..., 0, 1][VK[..., 0, 0]], K[..., 1, 0][VK[..., 0, 0]],
            atol=1e-4))
        # relative field transform equals dist.relative
        qn = self.comps["norm.frame_total"]["X"]
        Vqn = self.comps["norm.frame_total"]["V"]
        self.assertTrue(np.allclose(q[Vq], qn[Vqn], atol=1e-6))

    def test_contact_mask_area_and_geometry(self):
        M = self.comps["mask.contact"]["X"].astype(bool)
        V = self.comps["mask.contact"]["V"]
        F = self.comps["field.full"]["X"]
        self.assertTrue(np.all(M[V] == (F[V] > 0.5)))
        # invalid/contactless cells are valid non-contact (0 not fake invalid)
        self.assertTrue(bool(V[0, 4, 0, 0, 0]))  # known zero cell valid frame
        self.assertFalse(bool(M[0, 4, 0, 0, 0]))
        Ac = self.comps["area.contact"]["X"]
        area = self.sensor["cell_area"]
        self.assertTrue(np.allclose(
            Ac, (M * area[None, None]).sum(axis=(3, 4)), atol=1e-4))
        mu = self.comps["contact.centroid"]["X"]
        Vm = self.comps["contact.centroid"]["V"]
        self.assertTrue(np.all(Vm[..., 0] == Vm[..., 1]))
        # no contact -> centroid invalid (0 stored, V false)
        no_contact = ~M.any(axis=(3, 4))
        self.assertFalse(Vm[..., 0][no_contact[:, :, :]].any())
        self.assertTrue(np.all(mu[no_contact] == 0))

    def test_temporal_integral_mean_diff(self):
        F = self.comps["field.full"]["X"]
        mean = self.comps["field.mean"]["X"]
        integ = self.comps["field.integral"]["X"]
        T = self.X.shape[1]
        dur = T / 30.0
        self.assertTrue(np.allclose(integ, mean * dur, atol=1e-4))
        diff = self.comps["field.diff"]["X"]
        self.assertTrue(np.allclose(
            diff, np.diff(F, axis=1) * 30.0, atol=1e-3))
        L = self.comps["load.total"]["X"]
        Lr = self.comps["load.rate"]["X"]
        self.assertTrue(np.allclose(
            Lr, np.diff(L, axis=1) * 30.0, atol=1e-3))
        snap = self.comps["field.snapshot"]["X"]
        idx = T // 2
        self.assertTrue(np.allclose(snap, F[:, idx], atol=1e-6))
        # validity of diff requires adjacent frames valid
        Vd = self.comps["field.diff"]["V"]
        self.assertEqual(Vd.shape[1], T - 1)

    def test_events_and_validity(self):
        ton = self.comps["time.first_contact"]["X"]
        Von = self.comps["time.first_contact"]["V"]
        toff = self.comps["time.last_contact"]["X"]
        Voff = self.comps["time.last_contact"]["V"]
        # known contact cell (sample 0, foot 0, cell 0,0) at t=1,2,3
        self.assertAlmostEqual(float(ton[0, 0, 0, 0]), 1 / 30.0, places=5)
        self.assertAlmostEqual(float(toff[0, 0, 0, 0]), 3 / 30.0, places=5)
        self.assertTrue(bool(Von[0, 0, 0, 0]))
        # zero foot never contacts -> event invalid, 0 placeholder not true event
        self.assertFalse(bool(Von[0, 1, 0, 0]))
        self.assertFalse(bool(Voff[0, 1, 0, 0]))
        dur = self.comps["time.contact_duration_map"]["X"]
        self.assertAlmostEqual(float(dur[0, 0, 0, 0]), 3 / 30.0, places=5)
        dmap = self.comps["time.contact_duration_map"]["V"]
        self.assertTrue(bool(dmap[0, 1, 0, 0]))  # 0 duration valid
        # foot duration = foot t_off - t_on where foot contact exists
        fd = self.comps["time.contact_duration_foot"]["X"]
        Vfd = self.comps["time.contact_duration_foot"]["V"]
        fe = self.ctx.foot_events()
        self.assertTrue(np.allclose(fd, fe["total_contact_duration"],
                                    atol=1e-6))
        self.assertTrue(np.allclose(
            fd, fe["V_total_contact_duration"] *
            fe["total_contact_duration"], atol=1e-6))
        self.assertTrue(bool(Vfd[0, 0]))
        # no-contact foot still has valid total contact duration 0
        self.assertTrue(bool(Vfd[0, 1]))
        self.assertAlmostEqual(float(fd[0, 1]), 0.0, places=6)
        # region diff pair validity
        rd = self.comps["time.region_load_diff"]
        self.assertEqual(rd["X"].shape[-1], rd["V"].shape[-1])
        e = self.ctx.cell_events()
        self.assertTrue(np.all(e["V_on"][e["V_on"]]))
        # peak time valid only where contact exists
        self.assertFalse(bool(self.comps["time.peak_time"]["V"][0, 1, 0, 0]))

    def test_bilateral_identities(self):
        L = self.comps["bilateral.split"]["X"]
        Lp = self.comps["bilateral.sum"]["X"][..., 0]
        Lm = self.comps["bilateral.diff"]["X"][..., 0]
        self.assertTrue(np.allclose(Lp, L[..., 0] + L[..., 1], atol=1e-4))
        self.assertTrue(np.allclose(Lm, L[..., 0] - L[..., 1], atol=1e-4))
        self.assertTrue(np.allclose(L[..., 0], (Lp + Lm) / 2, atol=1e-4))
        self.assertTrue(np.allclose(L[..., 1], (Lp - Lm) / 2, atol=1e-4))
        asym = self.comps["bilateral.asymmetry"]["X"][..., 0]
        Vas = self.comps["bilateral.asymmetry"]["V"][..., 0]
        good = Vas & (np.abs(Lp) > 1e-6)
        self.assertTrue(np.allclose(
            asym[good], Lm[good] / Lp[good], atol=1e-4))
        # event diff shape/validity
        self.assertEqual(self.comps["bilateral.event_diff"]["X"].shape[-1], 2)

    def test_normalization_transforms(self):
        # zscore: valid entries mean 0 std 1 per sample per foot
        z = self.comps["norm.zscore_field"]["X"]
        Vz = self.comps["norm.zscore_field"]["V"]
        for n in range(z.shape[0]):
            for f in range(2):
                m = Vz[n, :, f]
                if m.any():
                    vals = z[n, :, f][m]
                    self.assertAlmostEqual(float(vals.mean()), 0.0, places=4)
                    self.assertAlmostEqual(float(vals.std()), 1.0, places=3)
        self.assertIn("zscore_mean_std", self.refs)
        # zscore refs match recomputation
        zm = self.refs["zscore_mean_std"]
        self.assertEqual(zm.shape[-1], 2)
        # phase field: shape phase_steps and durations ref
        ph = self.comps["norm.phase_field"]
        self.assertEqual(ph["X"].shape[1],
                         self.cfg["component_config"]["phase_steps"])
        self.assertIn("phase_durations", self.refs)
        # no contact foot -> phase invalid
        self.assertFalse(bool(ph["V"][0, 0, 1].any()))
        # weight normalization unavailable when no weight -> all V false and
        # zeros, never treated as real zero
        nw = self.comps["norm.weight"]
        self.assertFalse(nw["V"].any())
        self.assertTrue(np.all(nw["X"] == 0))
        self.assertFalse(nw["spec"]["params"]["available"])

    def test_weight_normalization_requires_matching_unit(self):
        # matching unit/ref weight -> available and ratio correct
        sensor = _make_sensor(H=2, W=2, ref_weight={
            "value": 2.0, "unit": "unit", "source": "test"})
        x = np.ones((1, 3, 2, 2, 2), dtype=np.float32)
        comps, _ = TC.compute_components(
            x, sensor, config=self.cfg, component_ids=["norm.weight"])
        nw = comps["norm.weight"]
        self.assertTrue(nw["V"].all())
        self.assertTrue(np.allclose(nw["X"], 0.5))
        # mismatched unit -> unavailable
        sensor_bad = _make_sensor(H=2, W=2, ref_weight={
            "value": 2.0, "unit": "N", "source": "test"})
        comps_bad, _ = TC.compute_components(
            x, sensor_bad, config=self.cfg, component_ids=["norm.weight"])
        self.assertFalse(comps_bad["norm.weight"]["V"].any())

    def test_contact_threshold_relative_mode(self):
        sensor = _make_sensor(H=2, W=2, theta=None, theta_mode="relative_cell_p95")
        x = np.ones((1, 4, 2, 2, 2), dtype=np.float32)
        x[0, 3] = 10.0
        comps, _ = TC.compute_components(
            x, sensor, config=self.cfg, component_ids=["mask.contact"])
        M = comps["mask.contact"]["X"].astype(bool)
        self.assertTrue(M[0, 3].all())
        self.assertFalse(M[0, 0:3].any())

    def test_adc_unit_never_force(self):
        cfg = _config()
        # self-collected dataset metadata explicitly uncalibrated
        sensor = TC.get_sensor_meta("TactileSelfAction", cfg)
        self.assertFalse(sensor["unit_is_calibrated"])
        self.assertEqual(sensor["load_unit"], "ADC_amplitude")
        self.assertIsNone(sensor["reference_weight"])
        self.assertIn("ADC", sensor["physical_note"])
        self.assertEqual(sensor["coords"].shape, (2, 4, 12, 2))

    def test_invalid_entries_always_zero_all_components(self):
        # Issue #1: unified validity exit guarantees V==0 => X==0 for every
        # component, including differences/event deltas at validity edges.
        for cid, item in self.comps.items():
            X, V = item["X"], item["V"]
            self.assertTrue(np.all(X[~V] == 0), cid)
        # Constructed transition case: valid contact in one run, off frames
        # in between; differences have invalid entries at V transitions.
        sensor = _make_sensor(H=2, W=2, hz=10.0, theta=0.5)
        X = np.zeros((1, 8, 2, 2, 2), dtype=np.float32)
        X[0, 1:3, 0, 0, 0] = 1.0
        X[0, 5:7, 0, 0, 0] = 1.0
        comps, refs = TC.compute_components(
            X, sensor, config=self.cfg,
            component_ids=TC.component_catalog_ids(self.cfg),
            include_refs=True)
        for cid, item in comps.items():
            self.assertTrue(np.all(item["X"][~item["V"]] == 0), cid)
        # Specifically the components previously violating the invariant.
        for cid in ("dist.cop_velocity", "dist.rate", "time.region_load_diff"):
            self.assertIn(cid, comps)
            self.assertTrue(np.all(comps[cid]["X"][~comps[cid]["V"]] == 0),
                            cid)


class TestSplits(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(1)
        domains, sessions, labels = [], [], []
        for si in range(3):
            for rep in range(4):
                sess = f"S{si}_sess{rep}"
                for a in range(3):
                    for _ in range(4):
                        domains.append(f"S{si}")
                        sessions.append(f"{sess}_a{a}")
                        labels.append(a)
        self.meta = {
            "y": np.asarray(labels, dtype=np.int64),
            "session": np.asarray(sessions),
            "domain": np.asarray(domains),
        }

    def test_grouped_split_matches_misc_and_no_leakage(self):
        groups = self.meta["session"]
        for seed in range(5):
            a_out, a_in = splits.split_grouped_indices(groups, 20, seed)
            class D:
                def __init__(self, groups):
                    self.split_groups = groups
                    self.sessions = groups
                def __len__(self):
                    return len(self.split_groups)
                def __getitem__(self, i):
                    return (None, None)
            d = D(groups)
            o, i = misc.split_dataset_grouped(d, 20, seed)
            self.assertEqual(a_out, list(o.keys))
            self.assertEqual(a_in, list(i.keys))
        out, inn = splits.split_grouped_indices(groups, 20, 7)
        self.assertFalse(set(groups[out].tolist()) & set(groups[inn].tolist()))

    def test_shared_spec_hash_and_no_leakage(self):
        spec = splits.build_shared_split_spec(
            "TactileSelfAction", self.meta,
            env_names=["S0", "S1", "S2"], holdout_fraction=0.2,
            trial_seed=0)
        self.assertEqual(spec["hash"], splits.compute_spec_hash(spec))
        splits.validate_no_group_leakage(spec, self.meta)
        # determinism
        spec2 = splits.build_shared_split_spec(
            "TactileSelfAction", self.meta,
            env_names=["S0", "S1", "S2"], holdout_fraction=0.2,
            trial_seed=0)
        self.assertEqual(spec["hash"], spec2["hash"])
        # folds: test env not in train/val
        for f in spec["folds"]:
            test_env_idx = spec["envs"][f["test_env"]]
            self.assertFalse(set(test_env_idx["sample_indices"]) &
                             (set(f["train"]) | set(f["val"])))
        # tamper detection
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "split.json")
            splits.save_split_spec(p, spec)
            loaded = splits.load_split_spec(p)
            self.assertEqual(loaded["hash"], spec["hash"])
            loaded["seed"] = 999
            with open(p, "w") as f:
                json.dump(loaded, f)
            with self.assertRaises(ValueError):
                splits.load_split_spec(p)

    def test_session_folds_whole_sessions(self):
        folds = splits.session_fold_labels(
            self.meta["session"], self.meta["domain"], self.meta["y"],
            n_folds=5)
        # same session -> same fold
        sessions = self.meta["session"]
        for s in set(sessions.tolist()):
            vals = set(folds[sessions == s].tolist())
            self.assertEqual(len(vals), 1)
        # all folds nonempty
        self.assertEqual(set(folds.tolist()),
                         {f"fold{i}" for i in range(5)})

    def test_fold_reconstruction_indices_exclude_test_env(self):
        # Issue #5 (protocol): per-outer-fold source-only train/val.
        spec = splits.build_shared_split_spec(
            "TactileSelfAction", self.meta,
            env_names=["S0", "S1", "S2"], holdout_fraction=0.2,
            trial_seed=0)
        for f in spec["folds"]:
            k = f["fold"]
            tr, va = splits.fold_reconstruction_indices(spec, k)
            self.assertEqual(tr, sorted(int(x) for x in f["train"]))
            self.assertEqual(va, sorted(int(x) for x in f["val"]))
            # also through reconstruction_indices(fold_idx=k)
            tr2, va2 = splits.reconstruction_indices(spec, fold_idx=k)
            self.assertEqual((tr, va), (tr2, va2))
            test_env = f["test_env"]
            env = spec["envs"][test_env]
            test_all = set(env["in_indices"]) | set(env["out_indices"])
            self.assertFalse(set(tr) & test_all)
            self.assertFalse(set(va) & test_all)
            # train/val only come from non-test envs' in/out splits
            src_in, src_out = set(), set()
            for e in spec["envs"]:
                if e["env_idx"] == test_env:
                    continue
                src_in |= set(e["in_indices"])
                src_out |= set(e["out_indices"])
            self.assertEqual(set(tr), src_in)
            self.assertEqual(set(va), src_out)
            # no subject/session overlap with test env
            sessions = self.meta["session"]
            self.assertFalse(
                set(sessions[tr + va].tolist()) &
                set(sessions[env["in_indices"] + env["out_indices"]].tolist()))
        # Pooled mode remains available but is explicitly the pooled path
        tr_all, va_all = splits.reconstruction_indices(spec, fold_idx=None)
        self.assertEqual(
            set(tr_all), {x for e in spec["envs"] for x in e["in_indices"]})
        self.assertEqual(
            set(va_all), {x for e in spec["envs"] for x in e["out_indices"]})


def _write_synthetic_source_cache(root, dataset="TactileSelfAction"):
    rng = np.random.RandomState(42)
    ds_dir = os.path.join(root, dataset)
    os.makedirs(ds_dir, exist_ok=True)
    # 2 subjects x 2 sessions x 12 windows, T=6, 2x4x12
    N = 48
    T, H, W = 6, 4, 12
    X = rng.rand(N, T, 2, H, W).astype(np.float32)
    # deterministic contact events in some cells
    X[:, 1:3, 0, 0, 0] = 2.0
    X[:, 4:, 0, 0, 0] = 0.0
    y = np.tile(np.arange(2, dtype=np.int64), N // 2)
    sessions, domains = [], []
    for i in range(N):
        env = i // 24
        sess = i // 12
        sessions.append(f"session{sess}")
        domains.append(f"S{5 + env}")
    np.save(os.path.join(ds_dir, "X.npy"), X)
    np.savez(os.path.join(ds_dir, "meta.npz"), y=y.astype(np.int64),
             session=np.asarray(sessions), domain=np.asarray(domains))
    with open(os.path.join(ds_dir, "manifest.json"), "w") as f:
        json.dump({
            "dataset": dataset, "task_type": "classification",
            "input_shape": [T, 2, H, W], "num_classes": 2,
            "classes": ["a", "b"],
            "environments": ["S5", "S6"],
            "n_windows": N, "n_sessions": 4,
            "config": {"hz": 30.0, "window_sec": 0.2,
                       "stride_sec": 0.1, "T": T, "stride_frames": 3,
                       "normalization": "none", "scale": 1.0,
                       "source": "synthetic"},
        }, f)
    return ds_dir


class TestComponentPipelineSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.src = os.path.join(cls.root, "source")
        cls.out = os.path.join(cls.root, "components")
        _write_synthetic_source_cache(cls.src)
        cls.comp_ids = ["load.total", "dist.cop", "mask.contact",
                        "time.first_contact", "bilateral.sum",
                        "bilateral.event_diff", "norm.zscore_field",
                        "field.integral", "field.diff"]
        from domainbed.scripts import prepare_tactile_components as PTC
        args = SimpleNamespace(
            source_dir=cls.src, out_dir=cls.out,
            project_root=os.path.abspath(os.path.join(DOMAINBED_ROOT, "..")),
            config=None, components=cls.comp_ids, max_sessions=None,
            max_windows=None,
            holdout_fraction=0.2, trial_seed=0, save_split_file=None,
            save_split_file_per_dataset=False)
        cls.cfg = _config()
        cls.manifest = PTC.prepare_dataset("TactileSelfAction", args, cls.cfg)
        cls.cache_dir = os.path.join(cls.out, "TactileSelfAction_components")
        cls.cache = TC.ComponentCache(cls.cache_dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_cache_schema_and_manifest(self):
        self.assertTrue(os.path.exists(os.path.join(self.cache_dir,
                                                    "sensor.npz")))
        self.assertIn("refs.npz", os.listdir(self.cache_dir))
        m = self.cache.manifest
        self.assertEqual(m["dataset"], "TactileSelfAction")
        self.assertEqual(m["n_windows"], 48)
        self.assertIn("sensor_layout", m)
        self.assertIn("normalization_references", m)
        for cid in self.comp_ids:
            spec = m["components"][cid]
            self.assertIn("operator_chain", spec)
            self.assertIn("params", spec)
            self.assertIn("physical_group", spec)
            self.assertIn("output_config", spec)
            X, V = self.cache.get_component(cid)
            self.assertEqual(X.shape[1:], tuple(spec["shape"]))
            self.assertEqual(X.shape, V.shape)
        self.assertIn("zscore_mean_std", self.cache.refs)
        self.assertIn("window_mean_total_load", self.cache.refs)

    def test_component_dataset_packing_and_unpacking(self):
        from domainbed import datasets
        from domainbed import hparams_registry
        hparams = hparams_registry.default_hparams(
            "ERM", "TactileSelfActionComponents")
        ds = datasets.TactileSelfActionComponents(
            self.out, [], hparams)
        self.assertEqual(len(ds.datasets), 2)
        env = ds[0]
        self.assertEqual(env.component_specs[0]["component_id"],
                         self.comp_ids[0])
        x, y = env[0]
        total = sum(s["flat_dim"] for s in env.component_specs)
        self.assertEqual(x.shape, (total,))
        # featurizer accepts packed flat tensor and unpacks branches
        specs = ds.component_specs
        feat = networks.ComponentFeaturizer(ds.input_shape, {
            "tactile_component_specs": specs,
            "tactile_component_latent_dim": 8,
        })
        xb = torch.stack([env[i][0] for i in range(4)])
        z = feat(xb)
        self.assertEqual(z.shape[0], 4)
        self.assertEqual(z.shape[1], feat.n_outputs)
        # packed vs structured dict give identical concat output
        parts = feat._unpack(xb)
        z2 = feat({s["component_id"]: p for s, p in zip(specs, parts)})
        self.assertTrue(torch.allclose(z, z2, atol=1e-5))

    def test_encoders_four_structures_freeze_and_fusion(self):
        specs = [
            dict(component_id="sf", output_config="static_field",
                 shape=[2, 4, 4], kind="continuous", unit="u",
                 physical_group="load_magnitude", operator_chain=[],
                 params={}, offset=0),
            dict(component_id="tc", output_config="time_curve",
                 shape=[6, 2], kind="continuous", unit="u",
                 physical_group="load_magnitude", operator_chain=[],
                 params={}, offset=32),
            dict(component_id="st", output_config="spatiotemporal_field",
                 shape=[4, 2, 4, 4], kind="continuous", unit="u",
                 physical_group="load_magnitude", operator_chain=[],
                 params={}, offset=44),
            dict(component_id="ld", output_config="low_dim",
                 shape=[3], kind="continuous", unit="u",
                 physical_group="timing", operator_chain=[],
                 params={}, offset=172),
        ]
        total = 175
        for fusion in ("concat", "mean", "mlp"):
            feat = networks.ComponentFeaturizer((total,), {
                "tactile_component_specs": specs,
                "tactile_component_latent_dim": 8,
                "tactile_component_fusion": fusion,
            })
            x = torch.randn(5, total)
            z = feat(x)
            self.assertEqual(z.shape[0], 5)
            self.assertEqual(z.shape[1], feat.n_outputs)
            self.assertTrue(torch.isfinite(z).all())
        # identity low-dim encoder
        spec_id = dict(specs[3])
        spec_id["params"] = {"encoder_type": "identity"}
        feat = networks.ComponentFeaturizer((total,), {
            "tactile_component_specs": specs[:3] + [spec_id],
            "tactile_component_latent_dim": 8,
        })
        self.assertIn(3, feat.branch_output_dims)
        # frozen checkpoint load: weights unchanged and requires_grad False
        with tempfile.TemporaryDirectory() as td:
            # train a snapshot
            enc = networks.build_component_encoder(specs[0], latent_dim=8)
            enc2 = networks.build_component_encoder(specs[3], latent_dim=8)
            torch.save({"component_id": "sf", "spec": specs[0],
                        "latent_dim": 8,
                        "encoder_state_dict": enc.state_dict()},
                       os.path.join(td, "encoder_sf.pt"))
            torch.save({"component_id": "ld", "spec": specs[3],
                        "latent_dim": 8,
                        "encoder_state_dict": enc2.state_dict()},
                       os.path.join(td, "encoder_ld.pt"))
            with open(os.path.join(td, "index.json"), "w") as f:
                json.dump({"components": {
                    "sf": {"file": "encoder_sf.pt", "latent_dim": 8,
                           "component_id": "sf", "spec": specs[0]},
                    "ld": {"file": "encoder_ld.pt", "latent_dim": 8,
                           "component_id": "ld", "spec": specs[3]},
                }}, f)
            feat_f = networks.ComponentFeaturizer((total,), {
                "tactile_component_specs": specs,
                "tactile_component_latent_dim": 8,
                "tactile_encoder_ckpt": td,
            })
            self.assertTrue(feat_f.encoder_sources["sf"]["loaded"])
            self.assertTrue(feat_f.encoder_sources["sf"]["frozen"])
            self.assertFalse(any(p.requires_grad
                                 for p in feat_f.get_encoder("sf").parameters()))
            self.assertFalse(feat_f.get_encoder("sf").training)
            # output identical to manual frozen encoder
            x = torch.randn(3, total)
            with torch.no_grad():
                p = feat_f._unpack(x)[0]
                z_manual = enc.eval()(p)
                self.assertTrue(torch.allclose(
                    feat_f.encode_branches(x)[0], z_manual, atol=1e-6))
            self.assertTrue(feat_f.encoder_sources["sf"]["frozen"])

    def test_old_tactile_featurizers_no_regression(self):
        for shape in [(6, 2, 4, 12), (5, 2, 1, 16)]:
            x = torch.randn(3, *shape)
            for backbone in ("mlp", "moveport_cnn", "stcnn", "tcn"):
                f = networks.Featurizer(shape, {
                    "tactile_backbone": backbone,
                    "tactile_feature_dim": 16})
                z = f(x)
                self.assertEqual(z.shape, (3, 16), (shape, backbone))
                self.assertTrue(torch.isfinite(z).all())

    def test_masked_loss_ignores_invalid_entries(self):
        pred = torch.tensor([[[1.0, 100.0]]])
        tgt = torch.tensor([[[1.0, -50.0]]])
        V = torch.tensor([[[True, False]]])
        for kind in ("continuous", "event_time"):
            loss, n = PT.masked_reconstruction_loss(
                pred, tgt, V, kind, continuous_loss="mse")
            self.assertEqual(n, 1)
            self.assertAlmostEqual(float(loss), 0.0, places=5)
        # binary masked BCE only on valid
        p = torch.zeros(1, 2)
        t = torch.tensor([[1.0, 0.0]])
        V2 = torch.tensor([[True, False]])
        loss, n = PT.masked_reconstruction_loss(p, t, V2, "binary")
        self.assertEqual(n, 1)
        self.assertAlmostEqual(float(loss), float(np.log(2)), places=4)

    def test_analysis_helpers_and_one_step(self):
        # linear CKA sanity
        rng = np.random.RandomState(0)
        a = rng.randn(30, 5)
        self.assertAlmostEqual(CA.linear_cka(a, a), 1.0, places=5)
        b = rng.randn(30, 5)
        v = CA.linear_cka(a, b)
        self.assertGreaterEqual(v, -1e-6)
        self.assertLessEqual(v, 1.0 + 1e-6)
        # probes one step
        Xtr = rng.randn(20, 4).astype(np.float32)
        ytr = (Xtr[:, 0] > 0).astype(np.int64)
        yte = (Xtr[:10, 0] > 0).astype(np.int64)
        p = CA.fit_classifier_probe(Xtr, ytr, 2, family="linear",
                                    steps=1, device="cpu")
        r = CA.eval_classifier_probe(p, Xtr[:10], yte, 2)
        self.assertTrue(np.isfinite(r["loss"]))
        p2 = CA.fit_regression_probe(Xtr, Xtr[:, :1], family="mlp",
                                     steps=1, device="cpu")
        r2 = CA.eval_regression_probe(p2, Xtr[:10], Xtr[:10, :1])
        self.assertTrue(np.isfinite(r2["loss"]))

    def test_pretrain_and_analyze_cli_smoke(self):
        enc_dir = os.path.join(self.root, "encoders")
        split_path = os.path.join(self.root, "split.json")
        env = os.environ.copy()
        env["PYTHONPATH"] = DOMAINBED_ROOT + os.pathsep + env.get(
            "PYTHONPATH", "")
        # Default (no --fold, no diagnostic flag) must fail safely instead of
        # pooling all envs including the outer test subject.
        unsafe_out = os.path.join(self.root, "encoders_unsafe")
        pre_unsafe = [sys.executable, "-m",
                      "domainbed.scripts.pretrain_component_encoder",
                      "--components_dir", self.cache_dir,
                      "--components", "load.total",
                      "--out_dir", unsafe_out,
                      "--epochs", "1", "--max_steps", "1",
                      "--batch_size", "8", "--latent_dim", "8",
                      "--device", "cpu", "--seed", "0"]
        res_unsafe = subprocess.run(pre_unsafe, cwd=DOMAINBED_ROOT, env=env,
                                    capture_output=True, text=True)
        self.assertNotEqual(res_unsafe.returncode, 0,
                            res_unsafe.stdout + res_unsafe.stderr)
        self.assertIn("--fold", res_unsafe.stdout + res_unsafe.stderr)
        self.assertFalse(os.path.exists(
            os.path.join(unsafe_out, "index.json")))
        pre = [sys.executable, "-m",
               "domainbed.scripts.pretrain_component_encoder",
               "--components_dir", self.cache_dir,
               "--components", "load.total", "dist.cop",
               "time.first_contact", "mask.contact",
               "--out_dir", enc_dir,
               "--fold", "0",
               "--epochs", "1", "--max_steps", "1",
               "--batch_size", "8", "--latent_dim", "8",
               "--device", "cpu", "--save_split_file" if False else "--seed",
               "0"]
        res = subprocess.run(pre, cwd=DOMAINBED_ROOT, env=env,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertTrue(os.path.exists(os.path.join(enc_dir, "index.json")))
        self.assertTrue(os.path.exists(os.path.join(enc_dir,
                                                    "encoders.pt")))
        self.assertTrue(os.path.exists(os.path.join(enc_dir,
                                                    "train_log.jsonl")))
        idx = json.load(open(os.path.join(enc_dir, "index.json")))
        self.assertEqual(idx["dataset"], "TactileSelfAction")
        self.assertEqual(idx["training_mode"], "loso_fold")
        self.assertTrue(idx["formal_loso"])
        self.assertEqual(idx["fold"], 0)
        self.assertFalse(idx["leaks_test_env"])
        self.assertIn("load.total", idx["components"])
        ck = torch.load(os.path.join(
            enc_dir, idx["components"]["load.total"]["file"]),
            map_location="cpu")
        self.assertIn("encoder_state_dict", ck)
        self.assertIn("decoder_state_dict", ck)
        self.assertFalse(ck["config"].get("uses_labels", False))
        split_path = os.path.join(enc_dir, "split_spec.json")
        self.assertTrue(os.path.exists(split_path))
        # Fold 0 pretraining indices exclude the test environment entirely.
        spec = splits.load_split_spec(split_path)
        tr, va, usage = PT.resolve_train_val_indices(spec, fold=0)
        self.assertEqual(usage["training_mode"], "loso_fold")
        te = set(spec["envs"][splits.get_fold(spec, 0)["test_env"]]
                 ["in_indices"]) | \
            set(spec["envs"][splits.get_fold(spec, 0)["test_env"]]
                ["out_indices"])
        self.assertFalse(set(tr) & te)
        self.assertFalse(set(va) & te)
        self.assertEqual(len(tr), idx["n_train"])
        self.assertEqual(len(va), idx["n_val"])

        out_dir = os.path.join(self.root, "analysis")
        an = [sys.executable, "-m", "domainbed.scripts.analyze_components",
              "--components_dir", self.cache_dir,
              "--encoder_dir", enc_dir,
              "--out_dir", out_dir,
              "--split_file", split_path,
              "--components", "load.total", "dist.cop",
              "time.first_contact",
              "--tasks", "readout", "conditional", "combination",
              "recovery", "cka",
              "--probe_families", "linear", "mlp",
              "--probe_steps", "2", "--recovery_steps", "2",
              "--recovery_families", "linear",
              "--recovery_targets", "load.total",
              "--recovery_combo_sources", "dist.cop+time.first_contact",
              "--physical_targets", "window_mean_total_load",
              "--folds", "0",
              "--max_train", "24", "--max_val", "16", "--max_test", "16",
              "--max_cka_samples", "16", "--max_relation_samples", "8",
              "--latent_dim", "8", "--device", "cpu"]
        res2 = subprocess.run(an, cwd=DOMAINBED_ROOT, env=env,
                              capture_output=True, text=True)
        self.assertEqual(res2.returncode, 0, res2.stderr + res2.stdout)
        files = os.listdir(out_dir)
        for fn in ("readout.csv", "conditional_readouts.csv",
                   "combination_increments.csv", "recovery.csv",
                   "cka_matrix.csv", "summary.json", "config.json",
                   "split_spec.json"):
            self.assertIn(fn, files)
        summary = json.load(open(os.path.join(out_dir, "summary.json")))
        self.assertEqual(summary["split_hash"], splits.load_split_spec(
            split_path)["hash"])
        self.assertTrue(summary["encoder_modes"]["0"]["formal_loso"])
        self.assertEqual(summary["encoder_modes"]["0"]["fold"], 0)
        self.assertGreater(summary["counts"]["readout"], 0)
        self.assertGreater(summary["counts"]["cka"], 0)
        rec_rows = list(__import__("csv").DictReader(
            open(os.path.join(out_dir, "recovery.csv"))))
        roles = {r["source_role"] for r in rec_rows}
        self.assertIn("none", roles)
        self.assertIn("self", roles)
        self.assertIn("other", roles)
        # physical target present in readout
        ro = list(__import__("csv").DictReader(
            open(os.path.join(out_dir, "readout.csv"))))
        self.assertTrue(any(r["target"].startswith("physical:")
                            for r in ro))
        cond = list(__import__("csv").DictReader(
            open(os.path.join(out_dir, "conditional_readouts.csv"))))
        self.assertGreater(len(cond), 0)

        # Per-fold encoder root convention: analyze without explicit
        # --encoder_dir resolves pretrained_encoders/fold0 automatically.
        fold_root = os.path.join(self.cache_dir, "pretrained_encoders",
                                 "fold0")
        import shutil
        shutil.copytree(enc_dir, fold_root, dirs_exist_ok=True)
        # A fold-0 encoder must be rejected for fold 1 analysis unless the
        # mismatch is explicit; verify helper directly.
        spec2 = splits.load_split_spec(split_path)
        fold1 = splits.get_fold(spec2, 1)
        with self.assertRaises(ValueError):
            AC.resolve_fold_encoder_dir(enc_dir, 1, fold1,
                                        allow_diagnostic_encoder=False)
        enc_d0, meta0 = AC.resolve_fold_encoder_dir(
            os.path.join(self.cache_dir, "pretrained_encoders"), 0,
            splits.get_fold(spec2, 0),
            expected_dataset="TactileSelfAction",
            expected_split_hash=spec2["hash"],
            expected_env_name=spec2["env_names"][
                splits.get_fold(spec2, 0)["test_env"]])
        self.assertEqual(os.path.abspath(enc_d0), os.path.abspath(fold_root))
        self.assertEqual(meta0["training_mode"], "loso_fold")
        # Regression: same fold ordinal but a different held-out environment
        # identity (reordered environments) must be rejected even though both
        # enc_test_env and fold["test_env"] equal 0.
        idx0 = json.load(open(os.path.join(fold_root, "index.json")))
        true_env = spec2["env_names"][splits.get_fold(spec2, 0)["test_env"]]
        self.assertEqual(idx0.get("excluded_test_env_name"), true_env)
        self.assertEqual(idx0.get("test_env_name"), true_env)
        self.assertEqual(idx0.get("split_hash"), spec2["hash"])
        wrong_env = "OTHER_SUBJECT"
        self.assertNotEqual(wrong_env, true_env)
        with self.assertRaises(ValueError):
            AC.resolve_fold_encoder_dir(
                fold_root, 0, splits.get_fold(spec2, 0),
                expected_dataset="TactileSelfAction",
                expected_split_hash=spec2["hash"],
                expected_env_name=wrong_env)
        with self.assertRaises(ValueError):
            AC.resolve_fold_encoder_dir(
                fold_root, 0, splits.get_fold(spec2, 0),
                expected_dataset="TactileSelfAction",
                expected_split_hash="0" * 64,
                expected_env_name=true_env)
        with self.assertRaises(ValueError):
            AC.resolve_fold_encoder_dir(
                fold_root, 0, splits.get_fold(spec2, 0),
                expected_dataset="TactileMovePortAction",
                expected_split_hash=spec2["hash"],
                expected_env_name=true_env)
        # Non-official all-data diagnostic encoder requires explicit opt-in.
        diag_dir = os.path.join(self.root, "encoders_diag")
        pre_diag = [sys.executable, "-m",
                    "domainbed.scripts.pretrain_component_encoder",
                    "--components_dir", self.cache_dir,
                    "--components", "load.total",
                    "--out_dir", diag_dir,
                    "--all_data_diagnostic",
                    "--epochs", "1", "--max_steps", "1",
                    "--batch_size", "8", "--latent_dim", "8",
                    "--device", "cpu", "--seed", "0"]
        res_diag = subprocess.run(pre_diag, cwd=DOMAINBED_ROOT, env=env,
                                  capture_output=True, text=True)
        self.assertEqual(res_diag.returncode, 0,
                         res_diag.stderr + res_diag.stdout)
        idx_diag = json.load(open(os.path.join(diag_dir, "index.json")))
        self.assertEqual(idx_diag["training_mode"],
                         "all_data_diagnostic_non_official")
        self.assertTrue(idx_diag["leaks_test_env"])
        self.assertFalse(idx_diag["formal_loso"])
        with self.assertRaises(ValueError):
            AC.resolve_fold_encoder_dir(diag_dir, 0,
                                        splits.get_fold(spec2, 0),
                                        allow_diagnostic_encoder=False)
        _, diag_meta = AC.resolve_fold_encoder_dir(
            diag_dir, 0, splits.get_fold(spec2, 0),
            allow_diagnostic_encoder=True)
        self.assertTrue(diag_meta["diagnostic_override"])

    def test_train_py_component_one_step_tracking(self):
        # Build a tiny component cache with full env count? use 2 envs subset
        out_dir = os.path.join(self.root, "train_run")
        env = os.environ.copy()
        env["PYTHONPATH"] = DOMAINBED_ROOT + os.pathsep + env.get(
            "PYTHONPATH", "")
        cmd = [sys.executable, "-m", "domainbed.scripts.train",
               "--data_dir", self.out,
               "--dataset", "TactileSelfActionComponents",
               "--algorithm", "ERM",
               "--test_envs", "0",
               "--output_dir", out_dir,
               "--steps", "1", "--checkpoint_freq", "1",
               "--skip_model_save",
               "--hparams", json.dumps({
                   "batch_size": 8, "tactile_component_latent_dim": 8})]
        # dataset class has fixed 9 envs but subset cache has 2; test_envs 0
        res = subprocess.run(cmd, cwd=DOMAINBED_ROOT, env=env,
                             capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertTrue(os.path.exists(os.path.join(out_dir, "run_meta.json")))
        self.assertTrue(os.path.exists(os.path.join(out_dir,
                                                    "split_spec.json")))
        meta = json.load(open(os.path.join(out_dir, "run_meta.json")))
        self.assertIn("split_spec", meta)
        self.assertIsNotNone(meta["tracking"]["split"]["hash"])
        self.assertEqual(meta["tracking"]["components"]["component_ids"],
                         self.comp_ids)
        rec = json.loads(open(os.path.join(out_dir,
                                           "results.jsonl")).readlines()[-1])
        self.assertIn("tracking", rec)
        self.assertEqual(rec["tracking"]["split_hash"],
                         meta["tracking"]["split"]["hash"])
        self.assertTrue(os.path.exists(os.path.join(out_dir, "done")))


class TestUnderPressureLayoutAndUnits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _config()
        cls.root = os.path.abspath(os.path.join(DOMAINBED_ROOT, ".."))
        cls.meta = {
            "y": np.asarray([0, 0], dtype=np.int64),
            "session": np.asarray(["S1:HoppingLeftFootRightFoot",
                                   "S4:HoppingLeftFoot"]),
            "domain": np.asarray(["S1", "S4"]),
        }
        cls.md = TC.load_underpressure_metadata(
            cls.root, meta=cls.meta, config=cls.cfg, verify_npz=True)
        cls.sensor = TC.get_sensor_meta(
            "TactileUnderPressureAction", cls.cfg, cls.root,
            sample_metadata=cls.md)
        rng = np.random.RandomState(7)
        N, T = 2, 8
        X = (rng.rand(N, T, 2, 1, 16) * 2.0).astype(np.float32)
        # known contact pattern on sample0 foot0 cell0 at t=1..3
        X[0, :, 0, 0, 0] = 0.0
        X[0, 1:4, 0, 0, 0] = 2.0
        cls.X = X
        cls.sensor_with_hz = dict(cls.sensor)
        cls.sensor_with_hz["hz"] = 100.0
        cls.ids = TC.component_catalog_ids(cls.cfg)
        cls.comps, cls.refs = TC.compute_components(
            X, cls.sensor_with_hz, config=cls.cfg, component_ids=cls.ids,
            include_refs=True)

    def test_layout_coords_regions_adjacency_and_area_tables(self):
        sensor = TC.get_sensor_meta(
            "TactileUnderPressureAction", self.cfg, self.root)
        self.assertEqual(sensor["coords"].shape, (2, 1, 16, 2))
        self.assertEqual(sensor["coords_order"], ["AP", "ML"])
        coords = sensor["coords"]
        # left/right mirror ML, same AP and same channel index (no reversal)
        np.testing.assert_allclose(coords[0, ..., 0], coords[1, ..., 0],
                                   atol=1e-6)
        np.testing.assert_allclose(coords[0, ..., 1] + coords[1, ..., 1],
                                   1.0, atol=1e-6)
        # AP=0 heel, AP=1 toe: heel cells 0-3 before forefoot cells 8-15
        self.assertLess(coords[0, 0, :4, 0].max(), coords[0, 0, 8:, 0].min())
        self.assertEqual(sensor["region_names"],
                         ["heel", "midfoot", "forefoot"])
        masks = sensor["region_masks"].astype(bool)
        self.assertEqual(masks.shape, (3, 1, 16))
        flat = masks.reshape(3, 16)
        self.assertTrue(flat[0, 0:4].all() and flat[0, 4:].sum() == 0)
        self.assertTrue(flat[1, 4:8].all() and flat[1, :4].sum() == 0 and
                        flat[1, 8:].sum() == 0)
        self.assertTrue(flat[2, 8:].all() and flat[2, :8].sum() == 0)
        np.testing.assert_array_equal(sensor["region_id"],
                                      [0, 0, 0, 0, 1, 1, 1, 1,
                                       2, 2, 2, 2, 2, 2, 2, 2])
        # adjacency saved, symmetric, no self loops, 31 edges
        adj = sensor["adjacency"]
        self.assertEqual(adj.shape, (16, 16))
        self.assertTrue(np.array_equal(adj, adj.T))
        self.assertFalse(np.diag(adj).any())
        self.assertEqual(int(adj.sum() // 2), 31)
        entry = TC.sensor_manifest_entry(sensor)
        self.assertEqual(entry["adjacency"], adj.astype(int).tolist())
        self.assertEqual(entry["cell_area_sizes_available"], [4, 6])
        # area tables are per-size [2,1,16], not a global scalar
        by_size = sensor["cell_area_by_size"]
        self.assertEqual(set(by_size), {4, 6})
        for size, arr in by_size.items():
            self.assertEqual(arr.shape, (2, 1, 16))
            self.assertAlmostEqual(float(arr.sum() / 2.0),
                                   157.13664 if size == 4 else 187.36676,
                                   places=3)
        # without sample metadata area must remain explicit NaN placeholder,
        # never a fabricated global scalar; operators refuse to use it
        self.assertTrue(sensor["cell_area_requires_sample"])
        self.assertTrue(np.isnan(sensor["cell_area"]).all())
        with self.assertRaises(ValueError):
            TC.ComponentContext(self.X, sensor)

    def test_per_sample_area_units_and_load_identity(self):
        sensor = self.sensor
        self.assertEqual(sensor["load_unit"], "N")
        self.assertEqual(sensor["cell_area_unit"], "cm^2")
        self.assertEqual(sensor["cell_area_mode"], "per_sample_insole_size")
        self.assertEqual(sensor["cell_area"].shape, (2, 2, 1, 16))
        np.testing.assert_array_equal(sensor["cell_area_sizes"], [6, 4])
        np.testing.assert_array_equal(sensor["cell_area"][0],
                                      sensor["cell_area_by_size"][6])
        np.testing.assert_array_equal(sensor["cell_area"][1],
                                      sensor["cell_area_by_size"][4])
        # areas are not a single global scalar across samples
        self.assertFalse(np.allclose(sensor["cell_area"][0],
                                     sensor["cell_area"][1]))
        # weights: w_N = weight_kg * 9.80665
        np.testing.assert_allclose(
            sensor["reference_weight_by_sample"],
            np.asarray([91.0, 65.0]) * 9.80665, rtol=1e-5)
        self.assertEqual(sensor["reference_weight"]["unit"], "N")
        self.assertTrue(sensor["reference_weight"]["per_sample"])

        # tensor stays native 16 cells; no 2D interpolation/grid placement
        F = self.comps["field.full"]["X"]
        self.assertEqual(F.shape[1:], (8, 2, 1, 16))
        expected = self.X * sensor["cell_area"][:, None, :, :, :]
        self.assertTrue(np.allclose(F, expected, atol=1e-5))
        L = self.comps["load.total"]["X"]
        self.assertTrue(np.allclose(L, F.sum(axis=(3, 4)), atol=1e-4))
        Lr = self.comps["load.region"]["X"]
        self.assertTrue(np.allclose(Lr.sum(axis=-1), L, atol=1e-4))
        # units
        self.assertEqual(self.comps["load.total"]["spec"]["unit"], "N")
        self.assertEqual(self.comps["load.region"]["spec"]["unit"], "N")
        self.assertEqual(self.comps["area.contact"]["spec"]["unit"], "cm^2")
        self.assertEqual(self.comps["field.integral"]["spec"]["unit"], "N*s")
        self.assertEqual(self.comps["field.diff"]["spec"]["unit"], "N/s")
        self.assertEqual(self.comps["load.region_rate"]["spec"]["unit"],
                         "N/s")
        self.assertEqual(self.comps["contact.centroid"]["spec"]["unit"],
                         sensor["coords_unit"])
        # contact mask thresholds raw pressure N/cm^2 (not load F)
        M = self.comps["mask.contact"]["X"].astype(bool)
        self.assertTrue(np.array_equal(
            M, (self.X > 0.1) & np.isfinite(self.X)))
        # contact area = sum M_i * per-sample A_i
        Ac = self.comps["area.contact"]["X"]
        self.assertTrue(np.allclose(
            Ac, (M.astype(np.float32) *
                 sensor["cell_area"][:, None, :, :, :]).sum(axis=(3, 4)),
            atol=1e-4))
        # contact centroid uses per-sample area weights
        ctx = TC.ComponentContext(self.X, sensor, {
            "hz": 100.0, **self.cfg["component_config"]})
        g = ctx.contact_geometry()
        mu = self.comps["contact.centroid"]["X"]
        Vm = self.comps["contact.centroid"]["V"]
        self.assertTrue(np.allclose(mu[Vm], g["centroid"][Vm], atol=1e-5))
        # region share sums to 1 across regions
        qr = self.comps["dist.region_ratio"]["X"]
        Vqr = self.comps["dist.region_ratio"]["V"]
        good = Vqr.all(axis=-1)
        self.assertTrue(good.any())
        self.assertTrue(np.allclose(qr[good].sum(axis=-1), 1.0, atol=1e-4))
        # COP coordinates lie inside native cell coordinate bounds
        cop = self.comps["dist.cop"]["X"]
        Vcop = self.comps["dist.cop"]["V"]
        coords = sensor["coords"]
        for d in range(2):
            vals = cop[..., d][Vcop[..., d]]
            self.assertGreaterEqual(vals.min(), coords[..., d].min() - 1e-4)
            self.assertLessEqual(vals.max(), coords[..., d].max() + 1e-4)

    def test_new_components_events_and_normalization_recovery(self):
        comps, refs = self.comps, self.refs
        self.assertEqual(len(self.ids), 45)
        for cid, item in comps.items():
            X, V, spec = item["X"], item["V"], item["spec"]
            self.assertEqual(X.shape[1:], V.shape[1:], cid)
            self.assertEqual(list(X.shape[1:]), spec["shape"], cid)
            self.assertIn(spec["output_config"], TC.OUTPUT_CONFIGS, cid)
        # new checklist components
        self.assertEqual(comps["load.region_rate"]["X"].shape[1], 7)
        lrr = comps["load.region_rate"]["X"]
        lr = comps["load.region"]["X"]
        self.assertTrue(np.allclose(lrr, np.diff(lr, axis=1) * 100.0,
                                    atol=1e-4))
        d = comps["field.diff"]["X"]
        rmax = comps["field.rate_max"]["X"]
        rmin = comps["field.rate_min"]["X"]
        Vr = comps["field.rate_max"]["V"]
        self.assertTrue(np.allclose(rmax[Vr], d.max(axis=1)[Vr], atol=1e-5))
        self.assertTrue(np.allclose(rmin[Vr], d.min(axis=1)[Vr], atol=1e-5))
        L = comps["load.total"]["X"]
        self.assertTrue(np.allclose(
            comps["bilateral.left"]["X"][..., 0], L[..., 0], atol=1e-5))
        self.assertTrue(np.allclose(
            comps["bilateral.right"]["X"][..., 0], L[..., 1], atol=1e-5))
        # region diff pair names follow region names
        names = comps["time.region_load_diff"]["spec"]["params"]["pair_names"]
        self.assertEqual(names, ["forefoot_minus_midfoot_first_contact",
                                 "midfoot_minus_heel_first_contact"])
        # event boundary flags recorded
        for k in ("cell_contact_at_window_start",
                  "cell_contact_at_window_end",
                  "foot_contact_at_window_start",
                  "foot_contact_at_window_end"):
            self.assertIn(k, refs)
        # per-sample weight transform + restore refs
        nw = comps["norm.weight"]
        Vnw = nw["V"]
        w = self.sensor["reference_weight_by_sample"]
        self.assertTrue(nw["spec"]["params"]["available"])
        self.assertTrue(nw["spec"]["params"]["per_sample"])
        self.assertTrue(np.allclose(
            nw["X"][Vnw],
            (self.comps["field.full"]["X"] /
             w[:, None, None, None, None])[Vnw], atol=1e-5))
        np.testing.assert_allclose(refs["weight_reference"], w)
        restored = np.where(
            Vnw, nw["X"] * refs["weight_reference"][:, None, None, None, None],
            0.0)
        F = comps["field.full"]["X"]
        self.assertTrue(np.allclose(restored[Vnw], F[Vnw], atol=1e-4))
        # frame total restore
        q = comps["norm.frame_total"]["X"]
        Vq = comps["norm.frame_total"]["V"]
        Lref = refs["frame_total_reference_L"]
        restored = np.where(Vq, q * Lref[:, :, :, None, None], 0.0)
        self.assertTrue(np.allclose(restored[Vq], F[Vq], atol=1e-4))
        # region ratio restore
        qr = comps["norm.region_ratio"]["X"]
        Vqr = comps["norm.region_ratio"]["V"]
        Lr_ref = refs["region_ratio_reference_Lr"]
        # q_r * L = L_r ; restore from q_r and L
        restored_lr = np.where(Vqr, qr * Lref[:, :, :, None], 0.0)
        self.assertTrue(np.allclose(restored_lr[Vqr], Lr_ref[Vqr],
                                    atol=1e-4))
        # coord scale restore (identity configured here)
        nc = comps["norm.coord_cop"]["X"]
        Vnc = comps["norm.coord_cop"]["V"]
        raw = refs["coord_cop_reference_raw_cop"]
        back = (nc * refs["coord_scale_reference_scale"][None, None, None, :]
                + refs["coord_scale_reference_origin"][None, None, None, :])
        self.assertTrue(np.allclose(back[Vnc], raw[Vnc], atol=1e-5))
        # zscore restore
        z = comps["norm.zscore_field"]["X"]
        Vz = comps["norm.zscore_field"]["V"]
        ms = refs["zscore_mean_std"]
        mean = ms[:, :, 0][:, None, :, None, None]
        std = ms[:, :, 1][:, None, :, None, None]
        restored = np.where(Vz, z * std + mean, 0.0)
        self.assertTrue(np.allclose(restored[Vz], F[Vz], atol=1e-3))
        # phase refs
        self.assertIn("phase_durations", refs)
        self.assertIn("phase_intervals_frames", refs)
        self.assertEqual(refs["phase_intervals_frames"].shape, (2, 2, 2))
        self.assertEqual(comps["norm.phase_field"]["X"].shape[1],
                         self.cfg["component_config"]["phase_steps"])
        # known contact cell event timing at 100 Hz
        ton = comps["time.first_contact"]["X"]
        self.assertAlmostEqual(float(ton[0, 0, 0, 0]), 0.01, places=6)

    def test_missing_size_raises_and_partial_weight_invalid(self):
        bad = {"y": np.asarray([0]), "session": np.asarray(["S99:foo"]),
               "domain": np.asarray(["S99"])}
        with self.assertRaises(ValueError):
            TC.load_underpressure_metadata(
                self.root, meta=bad, config=self.cfg, verify_npz=False)
        # partial missing weight: no fabrication, V_k=0 for missing sample
        meta4 = {
            "y": np.asarray([0, 0]),
            "session": np.asarray(["S1:HoppingLeftFootRightFoot", "SX:foo"]),
            "domain": np.asarray(["S1", "SX"]),
            "subject": np.asarray(["S1", "SX"]),
            "insole_size": np.asarray([6, 4]),
            "weight_kg": np.asarray([91.0, np.nan]),
        }
        md = TC.load_underpressure_metadata(
            self.root, meta=meta4, config=self.cfg, verify_npz=False)
        sensor = TC.get_sensor_meta(
            "TactileUnderPressureAction", self.cfg, self.root,
            sample_metadata=md)
        sensor["hz"] = 100.0
        comps, refs = TC.compute_components(
            self.X, sensor, config=self.cfg, component_ids=["norm.weight"],
            include_refs=True)
        nw = comps["norm.weight"]
        p = nw["spec"]["params"]
        self.assertTrue(p["available"])
        self.assertEqual(p["n_samples_valid"], 1)
        self.assertEqual(p["n_samples_missing"], 1)
        self.assertTrue(nw["V"][0].any())
        self.assertFalse(nw["V"][1].any())
        self.assertTrue(np.all(nw["X"][1] == 0))
        self.assertTrue(bool(sensor["weight_norm_missing_note"]))
        self.assertFalse(bool(refs["weight_reference_valid"][1]))

    def test_underpressure_all_components_invalid_zero(self):
        # Issue #1: all 45 UnderPressure components obey V==0 => X==0.
        for cid, item in self.comps.items():
            self.assertTrue(np.all(item["X"][~item["V"]] == 0), cid)
        # Explicitly check previously nonzero invalid positions are zero now.
        for cid in ("dist.cop_velocity", "dist.rate",
                    "time.region_load_diff"):
            item = self.comps[cid]
            self.assertTrue(np.all(item["X"][~item["V"]] == 0), cid)

    def test_per_sample_metadata_reorder_subset_repeat_order(self):
        # Issue #4: explicit selection state (never inferred from lengths)
        # supports reordering, subsets and repeated indices for per-sample
        # area / reference weight / subject metadata.
        cfg = self.cfg
        root = self.root
        full = TC.load_underpressure_metadata(
            root, meta=self.meta, config=cfg, verify_npz=True)
        self.assertFalse(full["sample_indices_applied"])
        self.assertIsNone(full["selected_indices"])
        self.assertEqual(full["n_samples"], 2)
        for idx in ([1, 0], [1], [0, 0, 1], [1, 1]):
            idx_arr = np.asarray(idx, dtype=np.int64)
            md = TC.load_underpressure_metadata(
                root, meta=self.meta, indices=idx_arr, config=cfg,
                verify_npz=True)
            self.assertTrue(md["sample_indices_applied"])
            self.assertEqual(md["selected_indices"], idx)
            self.assertEqual(md["n_samples"], len(idx))
            np.testing.assert_array_equal(md["insole_size"],
                                          full["insole_size"][idx_arr])
            np.testing.assert_allclose(md["weight_kg"],
                                       full["weight_kg"][idx_arr])
            np.testing.assert_array_equal(md["subject"],
                                          full["subject"][idx_arr])
            np.testing.assert_allclose(md["reference_weight_N"],
                                       full["reference_weight_N"][idx_arr])

        # get_sensor_meta applies sample_indices to full metadata arrays in
        # requested order, including same-length reordering [1, 0].
        si = np.asarray([1, 0], dtype=np.int64)
        sensor = TC.get_sensor_meta(
            "TactileUnderPressureAction", cfg, root,
            sample_meta=self.meta, sample_indices=si)
        self.assertTrue(sensor["per_sample_metadata_selection_applied"])
        self.assertEqual(sensor["per_sample_metadata_selected_indices"],
                         [1, 0])
        by_size = sensor["cell_area_by_size"]
        np.testing.assert_array_equal(sensor["cell_area_sizes"], [4, 6])
        np.testing.assert_array_equal(sensor["cell_area"][0], by_size[4])
        np.testing.assert_array_equal(sensor["cell_area"][1], by_size[6])
        np.testing.assert_allclose(
            sensor["reference_weight_by_sample"],
            full["reference_weight_N"][si], rtol=1e-5)
        # Full (unsliced) precomputed metadata + sample_indices also indexes
        # explicitly and produces identical order.
        sensor2 = TC.get_sensor_meta(
            "TactileUnderPressureAction", cfg, root,
            sample_metadata=full, sample_indices=si)
        np.testing.assert_array_equal(sensor2["cell_area"], sensor["cell_area"])
        np.testing.assert_allclose(
            sensor2["reference_weight_by_sample"],
            sensor["reference_weight_by_sample"], rtol=1e-6)
        # Already-selected metadata with a *different* requested selection
        # raises instead of silently keeping original order.
        selected_md = TC.load_underpressure_metadata(
            root, meta=self.meta, indices=si, config=cfg, verify_npz=True)
        with self.assertRaises(ValueError):
            TC.get_sensor_meta(
                "TactileUnderPressureAction", cfg, root,
                sample_metadata=selected_md,
                sample_indices=np.asarray([0, 1], dtype=np.int64))


class TestMultiContactEventSegmentation(unittest.TestCase):
    """Issue #3: window contact span vs single contiguous contact event."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = _config()
        cls.sensor = _make_sensor(H=1, W=3, hz=10.0, theta=0.5)
        cls.sensor["hz"] = 10.0
        T = 8
        cls.sequences = {
            "multi": [0, 1, 1, 0, 0, 1, 1, 0],
            "single": [0, 0, 1, 1, 1, 0, 0, 0],
            "boundary_start": [1, 1, 0, 0, 0, 0, 0, 0],
            "boundary_end": [0, 0, 0, 0, 0, 0, 1, 1],
        }
        order = ["multi", "single", "boundary_start", "boundary_end"]
        cls.order = order
        X = np.zeros((len(order), T, 2, 1, 3), dtype=np.float32)
        for n, key in enumerate(order):
            seq = np.asarray(cls.sequences[key], dtype=np.float32)
            # cell 0 always follows sequence; cell 1 follows for multi/single
            X[n, :, 0, 0, 0] = seq
            if key in ("multi", "single"):
                X[n, :, 0, 0, 1] = seq
        cls.X = X
        cls.ids = [
            "mask.contact", "field.full", "area.contact",
            "time.first_contact",
            "time.last_contact", "time.contact_duration_map",
            "time.peak_time_foot", "time.contact_duration_foot",
            "time.post_contact_peak_region", "time.region_load_diff",
            "bilateral.event_diff", "norm.phase_field",
        ]
        cls.comps, cls.refs = TC.compute_components(
            X, cls.sensor, config=cls.cfg, component_ids=cls.ids,
            include_refs=True)
        cls.ctx = TC.ComponentContext(
            X, cls.sensor, {"hz": 10.0, **cls.cfg["component_config"]})

    def test_run_counts_and_metadata_refs(self):
        fe = self.ctx.foot_events()
        # foot0 run counts: multi=2, others=1; foot1 no contact -> 0
        np.testing.assert_array_equal(fe["n_contacts"][:, 0], [2, 1, 1, 1])
        np.testing.assert_array_equal(fe["n_contacts"][:, 1], [0, 0, 0, 0])
        np.testing.assert_array_equal(fe["V_single_event"][:, 0],
                                      [False, True, True, True])
        np.testing.assert_array_equal(
            fe["invalid_reason_code"][:, 0], [2, 0, 0, 0])
        np.testing.assert_array_equal(
            fe["invalid_reason_code"][:, 1], [1, 1, 1, 1])
        # window span keeps first/last contact and includes the off gap
        self.assertAlmostEqual(
            float(fe["window_first_contact_time"][0, 0]), 0.1, places=6)
        self.assertAlmostEqual(
            float(fe["window_last_contact_time"][0, 0]), 0.6, places=6)
        self.assertAlmostEqual(
            float(fe["window_contact_span"][0, 0]), 0.5, places=6)
        # single-event quantities are invalid for multi-contact sequence
        self.assertEqual(float(fe["single_event_duration"][0, 0]), 0.0)
        self.assertEqual(float(fe["single_event_on_time"][0, 0]), 0.0)
        # Mainline fixed-window total contact duration sums all contact frames:
        # multi=4 frames, single=3, boundary start/end=2, no contact=0 valid.
        np.testing.assert_allclose(
            fe["total_contact_duration"][:, 0], [0.4, 0.3, 0.2, 0.2],
            atol=1e-6)
        self.assertTrue(fe["V_total_contact_duration"].all())
        self.assertEqual(float(fe["total_contact_duration"][0, 1]), 0.0)
        self.assertTrue(bool(fe["V_total_contact_duration"][0, 1]))
        # no contact: first/last observed contact times undefined (V=0)
        self.assertFalse(bool(fe["V_window_contact"][0, 1]))
        self.assertEqual(float(fe["window_first_contact_time"][0, 1]), 0.0)
        self.assertEqual(float(fe["window_last_contact_time"][0, 1]), 0.0)
        # refs record n_contacts and window/single metadata
        self.assertIn("foot_n_contacts", self.refs)
        self.assertIn("cell_n_contacts", self.refs)
        self.assertIn("region_n_contacts", self.refs)
        np.testing.assert_array_equal(
            self.refs["foot_n_contacts"][:, 0], [2, 1, 1, 1])
        np.testing.assert_array_equal(
            self.refs["foot_single_event_valid"][:, 0],
            [False, True, True, True])
        np.testing.assert_array_equal(
            self.refs["foot_single_event_invalid_reason_code"][:, 0],
            [2, 0, 0, 0])
        self.assertAlmostEqual(
            float(self.refs["foot_window_contact_span"][0, 0]), 0.5,
            places=6)
        # cell 0 follows the foot contact runs
        ce = self.ctx.cell_events()
        np.testing.assert_array_equal(
            ce["n_contacts"][:, 0, 0, 0], [2, 1, 1, 1])
        self.assertEqual(int(ce["invalid_reason_code"][0, 0, 0, 0]), 2)
        # region 0/1 each follow single cell contact runs
        rs = self.ctx.region_contact_stats()
        np.testing.assert_array_equal(
            rs["n_contacts"][:, 0, 0], [2, 1, 1, 1])
        np.testing.assert_array_equal(
            rs["n_contacts"][:, 0, 1], [2, 1, 0, 0])

    def test_single_event_operators_never_span_off_gap(self):
        # Mainline window statistics: multi-contact remains valid and sums all
        # contact frames (never first->last span masquerading as duration).
        dur = self.comps["time.contact_duration_foot"]
        self.assertTrue(dur["V"].all())
        np.testing.assert_allclose(
            dur["X"][:, 0], [0.4, 0.3, 0.2, 0.2], atol=1e-6)
        self.assertEqual(float(dur["X"][0, 1]), 0.0)  # no contact -> 0 valid
        self.assertEqual(dur["spec"]["params"]["event_scope"],
                         "fixed_window_foot_total_contact_duration")
        # cell duration map sums all contact frames; multi-contact valid,
        # no-contact cell valid zero.
        cd = self.comps["time.contact_duration_map"]
        self.assertTrue(cd["V"].all())
        self.assertAlmostEqual(float(cd["X"][0, 0, 0, 0]), 0.4, places=6)
        self.assertAlmostEqual(float(cd["X"][1, 0, 0, 0]), 0.3, places=6)
        self.assertAlmostEqual(float(cd["X"][2, 0, 0, 0]), 0.2, places=6)
        self.assertAlmostEqual(float(cd["X"][3, 0, 0, 0]), 0.2, places=6)
        self.assertEqual(float(cd["X"][1, 0, 0, 2]), 0.0)
        self.assertEqual(float(cd["X"][0, 1, 0, 0]), 0.0)
        self.assertEqual(cd["spec"]["params"]["event_scope"],
                         "fixed_window_cell_total_contact_duration")
        # window first/last observed contact times (multi-contact valid,
        # no-contact V=0; not true touchdown/landing).
        fc = self.comps["time.first_contact"]
        lc = self.comps["time.last_contact"]
        self.assertTrue(bool(fc["V"][0, 0, 0, 0]))
        self.assertAlmostEqual(float(fc["X"][0, 0, 0, 0]), 0.1, places=6)
        self.assertTrue(bool(lc["V"][0, 0, 0, 0]))
        self.assertAlmostEqual(float(lc["X"][0, 0, 0, 0]), 0.6, places=6)
        self.assertFalse(bool(fc["V"][:, 1, 0, 0].any()))  # foot1 no contact
        self.assertFalse(bool(lc["V"][:, 1, 0, 0].any()))
        self.assertEqual(fc["spec"]["params"]["event_scope"],
                         "fixed_window_first_observed_contact_time")
        self.assertEqual(lc["spec"]["params"]["event_scope"],
                         "fixed_window_last_observed_contact_time")
        # peak time foot remains a valid window reduction
        pf = self.comps["time.peak_time_foot"]
        self.assertTrue(bool(pf["V"][0, 0]))
        self.assertEqual(pf["spec"]["params"]["event_scope"],
                         "window_reduction_peak_time")
        # Event-only post-contact regional peak: multi invalid, single valid.
        pr = self.comps["time.post_contact_peak_region"]
        self.assertFalse(bool(pr["V"][0, 0].any()))
        self.assertTrue(np.all(pr["X"][0, 0] == 0))
        self.assertTrue(bool(pr["V"][1, 0, 0]))
        self.assertTrue(bool(pr["V"][1, 0, 1]))
        self.assertFalse(bool(pr["V"][1, 0, 2]))
        self.assertEqual(pr["spec"]["params"]["event_scope"],
                         "single_contact_event")
        self.assertEqual(pr["spec"]["params"]["multi_event_reason"],
                         "multi_contact_span")
        # Event-only regional loading difference: valid iff both regions
        # have exactly one contiguous contact run.
        rd = self.comps["time.region_load_diff"]
        # pairs default [[2,1],[1,0]]: pair0 = region2-region1,
        # pair1 = region1-region0
        self.assertFalse(bool(rd["V"][0, 0, 0]))
        self.assertFalse(bool(rd["V"][0, 0, 1]))
        self.assertTrue(np.all(rd["X"][0, 0] == 0))
        self.assertFalse(bool(rd["V"][1, 0, 0]))
        self.assertEqual(float(rd["X"][1, 0, 0]), 0.0)
        self.assertTrue(bool(rd["V"][1, 0, 1]))
        self.assertAlmostEqual(float(rd["X"][1, 0, 1]), 0.0, places=6)
        # all components obey unified invalid-zero invariant
        for cid, item in self.comps.items():
            self.assertTrue(np.all(item["X"][~item["V"]] == 0), cid)

    def test_area_duration_discrete_identity(self):
        # Discrete identity: dt * sum_t A_c(t) == sum_i a_i * D_i, valid for
        # multi-contact and no-contact, with real or proxy areas.
        dt = 1.0 / 10.0
        Ac = self.comps["area.contact"]["X"]       # N,T,2
        D = self.comps["time.contact_duration_map"]["X"]  # N,2,H,W
        area = self.sensor["cell_area"]            # 2,H,W (unit proxy)
        lhs = dt * Ac.sum(axis=1)                  # N,2
        rhs = (D * area[None]).sum(axis=(2, 3))
        np.testing.assert_allclose(lhs, rhs, atol=1e-5)
        # Non-uniform per-cell areas (still static [2,H,W]).
        sensor = dict(self.sensor)
        area2 = np.asarray(
            [[[0.5, 1.5, 2.0]], [[0.7, 0.3, 1.2]]], dtype=np.float32)
        sensor["cell_area"] = area2
        comps2, _ = TC.compute_components(
            self.X, sensor, config=self.cfg,
            component_ids=["area.contact", "time.contact_duration_map"],
            include_refs=True)
        Ac2 = comps2["area.contact"]["X"]
        D2 = comps2["time.contact_duration_map"]["X"]
        lhs2 = dt * Ac2.sum(axis=1)
        rhs2 = (D2 * area2[None]).sum(axis=(2, 3))
        self.assertTrue(np.allclose(lhs2, rhs2, atol=1e-5))
        # Hand check for multi-contact sequence: 4 contact frames of cells 0+1.
        expected_foot0 = 4 * dt * float(area2[0, 0, 0] + area2[0, 0, 1])
        self.assertAlmostEqual(float(lhs2[0, 0]), expected_foot0, places=6)
        self.assertAlmostEqual(float(rhs2[0, 0]), expected_foot0, places=6)
        # no-contact foot: both sides 0 (valid)
        self.assertEqual(float(lhs2[0, 1]), 0.0)
        self.assertEqual(float(rhs2[0, 1]), 0.0)

    def test_phase_resampling_and_boundary_flags(self):
        ph = self.comps["norm.phase_field"]
        # multi-contact sequence is invalid and never spans its off gap
        self.assertFalse(bool(ph["V"][0, :, 0].any()))
        self.assertTrue(np.all(ph["X"][0, :, 0] == 0))
        # single event resampled validly
        self.assertTrue(bool(ph["V"][1, :, 0].any()))
        self.assertFalse(bool(ph["V"][1, :, 1].any()))
        pi = self.ctx.contact_phase_intervals()
        self.assertFalse(bool(pi["valid"][0, 0]))
        self.assertTrue(bool(pi["valid"][1, 0]))
        np.testing.assert_array_equal(pi["n_contacts"][:, 0],
                                      [2, 1, 1, 1])
        np.testing.assert_array_equal(
            pi["invalid_reason_code"][:, 0], [2, 0, 0, 0])
        self.assertAlmostEqual(float(pi["durations"][1, 0]), 0.2,
                               places=6)
        self.assertIn("phase_invalid_reason_code", self.refs)
        self.assertEqual(int(self.refs["phase_invalid_reason_code"][0, 0]), 2)
        self.assertEqual(int(self.refs["phase_invalid_reason_code"][1, 0]), 0)
        self.assertEqual(
            ph["spec"]["params"]["multi_event_policy"],
            "single_event_only_invalidated_V0_X0_never_span_gap")
        self.assertEqual(ph["spec"]["params"]["invalid_reason_codes"]["2"],
                         "multi_contact_span")
        # boundary truncation flags for single events (not multi)
        flags = self.ctx.event_boundary_flags()
        np.testing.assert_array_equal(
            flags["foot_single_event_touches_window_boundary"][:, 0],
            [False, False, True, True])
        np.testing.assert_array_equal(
            flags["foot_contact_at_window_start"][:, 0],
            [False, False, True, False])
        np.testing.assert_array_equal(
            flags["foot_contact_at_window_end"][:, 0],
            [False, False, False, True])
        # single boundary event still phase-valid (>=2 contact frames)
        self.assertTrue(bool(pi["valid"][2, 0]))
        self.assertTrue(bool(pi["valid"][3, 0]))


class TestPerSampleMetadataSelection(unittest.TestCase):
    """Issue #4: explicit selection marker, no length-based inference."""

    def setUp(self):
        self.cfg = _config()
        self.T, self.H, self.W = 2, 2, 2
        sensor = _make_sensor(H=self.H, W=self.W, hz=10.0, theta=0.5)
        sensor["reference_weight"] = {
            "mode": "per_sample", "per_sample": True,
            "unit": sensor["load_unit"], "source": "test"}
        sensor["reference_weight_by_sample"] = np.asarray(
            [10.0, 20.0, 30.0], dtype=np.float32)
        full_area = np.empty((3, 2, self.H, self.W), dtype=np.float32)
        for i in range(3):
            full_area[i] = float(i + 1)
        sensor["cell_area"] = full_area
        sensor["hz"] = 10.0
        self.full_area = full_area
        self.full_weight = np.asarray([10.0, 20.0, 30.0],
                                      dtype=np.float32)
        self.sensor = sensor

    def _ones(self, n):
        return np.ones((n, self.T, 2, self.H, self.W), dtype=np.float32)

    def test_reorder_subset_repeat_area_and_weight_order(self):
        for idx in ([1, 0], [2], [1, 1, 0], [0, 2]):
            idx_arr = np.asarray(idx, dtype=np.int64)
            X = self._ones(len(idx))
            ctx = TC.ComponentContext(
                X, self.sensor,
                {"hz": 10.0, **self.cfg["component_config"]},
                sample_indices=idx_arr)
            np.testing.assert_allclose(
                ctx.cell_area, self.full_area[idx_arr])
            np.testing.assert_allclose(
                ctx.weight_by_sample, self.full_weight[idx_arr])
            comps, _ = TC.compute_components(
                X, self.sensor, config=self.cfg,
                component_ids=["field.full", "norm.weight"],
                sample_indices=idx_arr)
            # area-weighted load and per-sample reference-weight ratio follow
            # the requested sample order exactly (including same-length swap)
            expected_field = np.broadcast_to(
                self.full_area[idx_arr][:, None, :, :, :],
                comps["field.full"]["X"].shape)
            np.testing.assert_allclose(
                comps["field.full"]["X"], expected_field, atol=1e-6)
            expected_ratio = (self.full_area[idx_arr] /
                              self.full_weight[idx_arr][:, None, None, None])
            np.testing.assert_allclose(
                comps["norm.weight"]["X"],
                np.broadcast_to(expected_ratio[:, None, :, :, :],
                                comps["norm.weight"]["X"].shape),
                atol=1e-6)

    def test_presliced_marker_no_double_index(self):
        sliced = dict(self.sensor)
        si = np.asarray([1, 0], dtype=np.int64)
        sliced["cell_area"] = self.full_area[si].copy()
        sliced["reference_weight_by_sample"] = self.full_weight[si].copy()
        sliced["per_sample_metadata_selection_applied"] = True
        sliced["per_sample_metadata_selected_indices"] = [1, 0]
        X = self._ones(2)
        # Same explicit selection is recognized as already applied -> no
        # double indexing.
        ctx = TC.ComponentContext(
            X, sliced, {"hz": 10.0, **self.cfg["component_config"]},
            sample_indices=si)
        np.testing.assert_allclose(ctx.cell_area, self.full_area[si])
        np.testing.assert_allclose(ctx.weight_by_sample,
                                   self.full_weight[si])
        # Different selection against pre-sliced metadata raises explicitly.
        with self.assertRaises(ValueError):
            TC.ComponentContext(
                X, sliced, {"hz": 10.0, **self.cfg["component_config"]},
                sample_indices=np.asarray([0, 1], dtype=np.int64))


class TestActualSmokeCaches(unittest.TestCase):
    """Issues #1/#2 on the rebuilt real smoke caches."""

    @classmethod
    def setUpClass(cls):
        cls.root = os.path.abspath(os.path.join(DOMAINBED_ROOT, ".."))
        cls.base = os.path.join(cls.root, "data",
                                "domainbed_tactile_components")

    def test_all_smoke_caches_valid_invalid_entries_zero(self):
        for ds in ("TactileSelfAction", "TactileUnderPressureAction",
                   "TactileMovePortAction"):
            cache_dir = os.path.join(self.base, f"{ds}_components")
            self.assertTrue(
                os.path.isdir(cache_dir),
                f"Missing smoke cache {cache_dir}; rebuild with "
                f"prepare_tactile_components")
            cache = TC.ComponentCache(cache_dir)
            self.assertEqual(cache.manifest.get("cache_version"), 2)
            self.assertEqual(len(cache.component_ids), 45)
            for cid in cache.component_ids:
                X, V = cache.get_component(cid)
                self.assertTrue(np.all(X[~V] == 0),
                                f"{ds}:{cid} has nonzero invalid entries")
            # Window contact duration statistics valid for multi-contact
            # windows and obey dt * sum_t A_c(t) = sum_i a_i * D_i.
            Ac, _ = cache.get_component("area.contact")
            D, VD = cache.get_component("time.contact_duration_map")
            self.assertTrue(bool(VD.all()), ds)
            hz = float(cache.manifest["config"]["hz"])
            dt = 1.0 / hz
            area = cache.sensor["cell_area"]
            if area.ndim == 4:
                lhs = dt * Ac.sum(axis=1)          # N,2
                rhs = (D * area).sum(axis=(2, 3))  # N,2
            else:
                lhs = dt * Ac.sum(axis=1)          # N,2
                rhs = (D * area[None]).sum(axis=(2, 3))
            np.testing.assert_allclose(
                lhs, rhs, atol=1e-4,
                err_msg=f"{ds} area-duration discrete identity mismatch")
            if ds == "TactileUnderPressureAction":
                # These components had nonzero invalid values before the fix.
                for cid in ("dist.cop_velocity", "dist.rate",
                            "time.region_load_diff"):
                    X, V = cache.get_component(cid)
                    self.assertTrue(bool((~V).any()))
                    self.assertTrue(np.all(X[~V] == 0), cid)
                # Fixed-window total contact durations are valid for all
                # windows including multi-contact ones.
                for cid in ("time.contact_duration_map",
                            "time.contact_duration_foot"):
                    _, V = cache.get_component(cid)
                    self.assertTrue(bool(V.all()), cid)
            if ds == "TactileMovePortAction":
                self.assertEqual(cache.sensor["active_mask_source"],
                                 "all_cells")
                self.assertEqual(cache.sensor["active_mask"].shape,
                                 (2, 11, 31))
                self.assertEqual(
                    int(cache.sensor["active_mask"].sum()), 682)
                self.assertTrue(cache.sensor["active_mask"].all())
                # full 682-cell grid participates in z-score stats scope
                self.assertIn("T*H*W",
                              cache.spec("norm.zscore_field")["params"]
                              ["stats_scope"])
                self.assertNotIn(
                    "derived_from_cache_positive",
                    json.dumps(cache.manifest.get("sensor_layout", {})))


class TestThreeDatasetConfigsAndComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = _config()
        cls.root = os.path.abspath(os.path.join(DOMAINBED_ROOT, ".."))
        cls.ids = TC.component_catalog_ids(cls.cfg)

    def test_self_collected_regions_fix_and_units(self):
        sensor = TC.get_sensor_meta("TactileSelfAction", self.cfg, self.root)
        self.assertFalse(sensor["unit_is_calibrated"])
        self.assertEqual(sensor["unit"], "ADC_amplitude")
        self.assertEqual(sensor["load_unit"], "ADC_amplitude")
        self.assertEqual(sensor["coords"].shape, (2, 4, 12, 2))
        self.assertEqual(sensor["region_names"], ["toe", "midfoot", "heel"])
        masks = sensor["region_masks"].astype(bool).reshape(3, 4, 12)
        # corrected longitudinal W column thirds, 16 cells = 4 rows x 4 cols
        for r, (c0, c1) in enumerate([(0, 4), (4, 8), (8, 12)]):
            exp = np.zeros((4, 12), dtype=bool)
            exp[:, c0:c1] = True
            self.assertTrue(np.array_equal(masks[r], exp))
            self.assertEqual(int(masks[r].sum()), 16)
        self.assertIsNone(sensor["reference_weight"])
        self.assertEqual(sensor["cell_area_unit"],
                         "normalized_cell_area_proxy")
        rng = np.random.RandomState(3)
        X = rng.rand(2, 6, 2, 4, 12).astype(np.float32)
        sensor = dict(sensor)
        sensor["hz"] = 30.0
        comps, refs = TC.compute_components(
            X, sensor, config=self.cfg, component_ids=self.ids,
            include_refs=True)
        self.assertEqual(len(comps), 45)
        # uncalibrated ADC: never N/Pa
        for cid in ("field.full", "load.total", "load.region", "load.peak",
                    "load.rate", "load.region_rate", "field.integral"):
            unit = comps[cid]["spec"]["unit"]
            self.assertNotIn("N", unit)
            self.assertNotIn("Pa", unit)
            self.assertIn("ADC_amplitude", unit)
        self.assertEqual(comps["area.contact"]["spec"]["unit"],
                         "normalized_cell_area_proxy")
        # proxy area 1.0 -> F equals raw ADC amplitude
        self.assertTrue(np.allclose(comps["field.full"]["X"], X, atol=1e-5))
        self.assertTrue(np.allclose(
            comps["load.total"]["X"], X.sum(axis=(3, 4)), atol=1e-4))
        # weight normalization unavailable: all V false, zeros, reason
        self.assertFalse(comps["norm.weight"]["V"].any())
        self.assertTrue(np.all(comps["norm.weight"]["X"] == 0))
        self.assertFalse(comps["norm.weight"]["spec"]["params"]["available"])
        names = comps["time.region_load_diff"]["spec"]["params"]["pair_names"]
        self.assertEqual(names, ["heel_minus_midfoot_first_contact",
                                 "midfoot_minus_toe_first_contact"])

    def test_moveport_config_active_mask_and_units(self):
        # data/preprocessing convention: keep the full 2x11x31=682 grid,
        # including zero-valued cells; never derive an active mask from cache
        # statistics (no derived_from_cache_positive path exists).
        cfg = _config()
        mp_layout = cfg["datasets"]["TactileMovePortAction"]["sensor_layout"]
        self.assertEqual(mp_layout["active_mask_source"], "all_cells")
        self.assertNotIn("derived_from_cache_positive",
                         json.dumps(mp_layout))
        from domainbed.scripts import prepare_tactile_components as PTC
        self.assertFalse(hasattr(PTC, "_derive_active_mask_streaming"))
        rng = np.random.RandomState(4)
        X = (rng.rand(2, 6, 2, 11, 31) * 2.0).astype(np.float32)
        # create zero-valued cells on some positions
        X[:, :, 0, 0, 0] = 0.0
        X[:, :, 1, 10, 30] = 0.0
        sensor = TC.get_sensor_meta(
            "TactileMovePortAction", cfg, self.root)
        self.assertEqual(sensor["coords"].shape, (2, 11, 31, 2))
        self.assertEqual(sensor["load_unit"], "psi_cell_proxy")
        self.assertEqual(sensor["cell_area_unit"], "pressure_cell_proxy")
        self.assertFalse(sensor["cell_area_explicit"])
        self.assertTrue(np.allclose(sensor["cell_area"], 1.0))
        self.assertEqual(sensor["active_mask_source"], "all_cells")
        self.assertEqual(sensor["active_mask"].shape, (2, 11, 31))
        self.assertEqual(int(sensor["active_mask"].sum()), 682)
        self.assertTrue(sensor["active_mask"].all())
        self.assertEqual(sensor["region_names"],
                         ["col_0_9", "col_10_20", "col_21_30"])
        rm = sensor["region_masks"].astype(bool)
        self.assertTrue(rm[0, :, 0:10].all() and rm[0, :, 10:].sum() == 0)
        self.assertTrue(rm[1, :, 10:21].all())
        self.assertTrue(rm[2, :, 21:31].all())
        # coordinates: AP along W=31 col, ML along H=11 row
        coords = sensor["coords"]
        np.testing.assert_allclose(coords[0, 0, 0], [0.0, 0.0])
        np.testing.assert_allclose(coords[0, 0, 30], [1.0, 0.0])
        np.testing.assert_allclose(coords[0, 10, 0], [0.0, 1.0])
        sensor = dict(sensor)
        sensor["hz"] = 60.0
        comps, refs = TC.compute_components(
            X, sensor, config=cfg, component_ids=self.ids,
            include_refs=True)
        self.assertEqual(len(comps), 45)
        # equal-weight proxy: F == raw psi over all 682 cells (no filtering)
        self.assertTrue(np.allclose(comps["field.full"]["X"], X, atol=1e-5))
        self.assertEqual(comps["load.total"]["spec"]["unit"],
                         "psi_cell_proxy")
        self.assertEqual(comps["field.integral"]["spec"]["unit"],
                         "psi_cell_proxy*s")
        self.assertEqual(comps["area.contact"]["spec"]["unit"],
                         "pressure_cell_proxy")
        for cid in ("field.full", "load.total", "load.region",
                    "load.peak", "load.region_rate"):
            self.assertNotEqual(comps[cid]["spec"]["unit"], "N")
        # zero-valued cells remain valid grid cells (non-contact, V=1) and
        # participate in z-score statistics over the full 682-cell grid.
        Vm = comps["mask.contact"]["V"]
        self.assertTrue(bool(Vm[:, :, 0, 0, 0].all()))
        self.assertTrue(np.allclose(
            comps["mask.contact"]["X"][:, :, 0, 0, 0], 0))
        Vfull = comps["field.full"]["V"]
        self.assertTrue(bool(Vfull[:, :, 0, 0, 0].all()))
        # z-score mean/std stats scope covers T*H*W = T*682 valid cells
        zspec = comps["norm.zscore_field"]["spec"]["params"]
        self.assertIn("T*H*W", zspec["stats_scope"])
        Vz = comps["norm.zscore_field"]["V"]
        # all 682 cells are valid where foot-level std > eps
        self.assertTrue((Vz[:, :, :, :] | ~Vfull).all())
        self.assertTrue(bool(Vz[:, :, 0, 0, 0].all()))
        for cid, item in comps.items():
            V = item["V"]
            self.assertTrue(np.all(item["X"][~V] == 0), cid)
        # no weight reference
        self.assertFalse(comps["norm.weight"]["V"].any())

    def test_prepare_underpressure_and_moveport_smoke(self):
        from domainbed.scripts import prepare_tactile_components as PTC
        from domainbed import tactile_components as TC  # noqa: F401
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "source")
            out = os.path.join(td, "components")
            # ---- UnderPressure synthetic cache (sizes 6 and 4) ----
            up_dir = os.path.join(src, "TactileUnderPressureAction")
            os.makedirs(up_dir)
            N, T = 12, 10
            rng = np.random.RandomState(11)
            X = rng.rand(N, T, 2, 1, 16).astype(np.float32)
            y = np.tile(np.arange(2, dtype=np.int64), N // 2)
            sessions = np.asarray(
                ["S1:HoppingLeftFootRightFoot"] * 6 +
                ["S4:HoppingLeftFoot"] * 6)
            domains = np.asarray(["S1"] * 6 + ["S4"] * 6)
            np.save(os.path.join(up_dir, "X.npy"), X)
            np.savez(os.path.join(up_dir, "meta.npz"), y=y,
                     session=sessions, domain=domains)
            with open(os.path.join(up_dir, "manifest.json"), "w") as f:
                json.dump({
                    "dataset": "TactileUnderPressureAction",
                    "task_type": "classification",
                    "input_shape": [T, 2, 1, 16], "num_classes": 2,
                    "classes": ["a", "b"], "environments": ["S1", "S4"],
                    "n_windows": N, "n_sessions": 2,
                    "config": {"hz": 100.0, "window_sec": 0.1,
                               "stride_sec": 0.05, "T": T,
                               "stride_frames": 5, "scale": 1.0,
                               "source": "synthetic"}}, f)
            # ---- MovePort synthetic cache (11x31, some inactive cells) ----
            mp_dir = os.path.join(src, "TactileMovePortAction")
            os.makedirs(mp_dir)
            Nm, Tm = 6, 8
            Xm = (rng.rand(Nm, Tm, 2, 11, 31) * 2.0).astype(np.float32)
            Xm[:, :, 0, 0, 0] = 0.0
            Xm[:, :, 1, 10, 30] = 0.0
            ym = np.tile(np.arange(2, dtype=np.int64), Nm // 2)
            sess_m = np.asarray([f"S1:still:ips_{i}.csv" for i in range(Nm)])
            dom_m = np.asarray(["S1"] * Nm)
            np.save(os.path.join(mp_dir, "X.npy"), Xm)
            np.savez(os.path.join(mp_dir, "meta.npz"), y=ym,
                     session=sess_m, domain=dom_m)
            with open(os.path.join(mp_dir, "manifest.json"), "w") as f:
                json.dump({
                    "dataset": "TactileMovePortAction",
                    "task_type": "classification",
                    "input_shape": [Tm, 2, 11, 31], "num_classes": 2,
                    "classes": ["a", "b"], "environments": ["S1"],
                    "n_windows": Nm, "n_sessions": Nm,
                    "config": {"hz": 60.0, "window_sec": 0.1,
                               "stride_sec": 0.05, "T": Tm,
                               "stride_frames": 3, "scale": 1.0,
                               "source": "synthetic"}}, f)

            comp_subset = [
                "field.full", "load.total", "load.region", "load.region_rate",
                "mask.contact", "area.contact", "dist.relative", "dist.cop",
                "contact.centroid", "contact.moment", "time.first_contact",
                "field.rate_max", "bilateral.left", "norm.weight",
                "norm.frame_total", "norm.zscore_field", "norm.phase_field",
            ]
            common = dict(
                source_dir=src, out_dir=out, project_root=self.root,
                config=None, components=comp_subset, max_sessions=None,
                max_windows=None,
                holdout_fraction=0.2, trial_seed=0, save_split_file=None,
                save_split_file_per_dataset=False)
            m_up = PTC.prepare_dataset(
                "TactileUnderPressureAction", SimpleNamespace(**common),
                self.cfg)
            cache_up = TC.ComponentCache(
                os.path.join(out, "TactileUnderPressureAction_components"))
            self.assertEqual(m_up["cache_version"], 2)
            self.assertEqual(cache_up.sensor["cell_area"].shape,
                             (N, 2, 1, 16))
            self.assertEqual(cache_up.sensor["load_unit"], "N")
            self.assertEqual(cache_up.sensor["cell_area_unit"], "cm^2")
            self.assertEqual(cache_up.sensor["region_names"],
                             ["heel", "midfoot", "forefoot"])
            self.assertEqual(cache_up.sensor["adjacency"].shape, (16, 16))
            self.assertEqual(cache_up.sensor["cell_area_by_size"][6].shape,
                             (2, 1, 16))
            # per-sample metadata in meta/refs/manifest
            self.assertEqual(set(cache_up.meta["insole_size"].tolist()),
                             {4, 6})
            self.assertIn("subject", cache_up.meta)
            self.assertIn("weight_kg", cache_up.meta)
            self.assertIn("subject", cache_up.refs)
            self.assertIn("weight_kg", cache_up.refs)
            self.assertIn("insole_size", cache_up.refs)
            self.assertIn("reference_weight_N", cache_up.refs)
            sm = m_up["sample_metadata"]
            self.assertIsNotNone(sm)
            self.assertEqual(sm["insole_size"]["by_subject"]["S1"]
                             ["insole_size"], 6)
            self.assertEqual(sm["insole_size"]["by_subject"]["S4"]
                             ["insole_size"], 4)
            # load identity in cache with per-sample area
            F, _ = cache_up.get_component("field.full")
            self.assertTrue(np.allclose(
                F, X * cache_up.sensor["cell_area"][:, None, :, :, :],
                atol=1e-5))
            self.assertEqual(cache_up.spec("load.total")["unit"], "N")
            self.assertEqual(cache_up.spec("area.contact")["unit"], "cm^2")
            self.assertIn("weight_reference", cache_up.refs)
            self.assertIn("frame_total_reference_L", cache_up.refs)
            self.assertIn("phase_durations", cache_up.refs)
            self.assertTrue(np.allclose(
                cache_up.refs["weight_reference"],
                cache_up.sensor["reference_weight_by_sample"]))

            # ---- MovePort prepare smoke ----
            m_mp = PTC.prepare_dataset(
                "TactileMovePortAction", SimpleNamespace(**common), self.cfg)
            cache_mp = TC.ComponentCache(
                os.path.join(out, "TactileMovePortAction_components"))
            self.assertEqual(m_mp["cache_version"], 2)
            self.assertEqual(cache_mp.sensor["coords"].shape, (2, 11, 31, 2))
            self.assertEqual(cache_mp.sensor["load_unit"], "psi_cell_proxy")
            self.assertEqual(cache_mp.sensor["active_mask_source"],
                             "all_cells")
            self.assertEqual(int(cache_mp.sensor["active_mask"].sum()), 682)
            self.assertTrue(cache_mp.sensor["active_mask"].all())
            self.assertEqual(cache_mp.spec("load.total")["unit"],
                             "psi_cell_proxy")
            Fm, _ = cache_mp.get_component("field.full")
            self.assertTrue(np.allclose(Fm, Xm, atol=1e-5))
            self.assertIn("field.rate_max", cache_mp.component_ids)
            self.assertEqual(cache_mp.spec("load.region")["shape"],
                             [Tm, 2, 3])
            self.assertIsNone(m_mp["sample_metadata"])


if __name__ == "__main__":
    unittest.main()
