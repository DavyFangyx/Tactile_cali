"""Tests for the new stage-1 axis operators, stage-2 decoupling pairings,
contact-interval base objects, protocols and evaluation interfaces."""
from __future__ import annotations

import copy
import unittest

import numpy as np

from domainbed import tactile_axis_operators as OPS
from domainbed import tactile_stage1_axis_objects as S1
from domainbed import tactile_stage2_decoupling as S2
from domainbed import tactile_stage2_evaluation as EV


def _coords_grid(H, W):
    hh, ww = np.meshgrid(np.arange(H, dtype=float),
                         np.arange(W, dtype=float), indexing="ij")
    c = np.stack([hh, ww], axis=-1)
    return np.stack([c, c], axis=0)


def _ctx(F, V=None, M=None, *, dt=0.5, H=None, W=None, cell_area=None,
         coords=None, region_masks=None, region_names=None,
         active_mask=None, load_unit="load_u", dataset=None, **kwargs):
    F = np.asarray(F, dtype=float)
    if F.ndim == 3:
        F = np.stack([F, F], axis=1)
    T, _, Hh, Ww = F.shape
    V = np.ones_like(F, dtype=bool) if V is None else np.asarray(V, bool)
    if M is not None:
        M = np.asarray(M, bool)
    if cell_area is None:
        cell_area = np.ones((2, Hh, Ww))
    if coords is None:
        coords = _coords_grid(Hh, Ww)
    if region_masks is None:
        region_masks = np.ones((1, Hh, Ww), dtype=bool)
        region_names = region_names or ["all"]
    return OPS.AxisFieldContext(
        F, V, M, dt=dt, cell_area=cell_area, coords=coords,
        coords_order=("AP", "ML"), coords_unit="coord_u",
        region_masks=region_masks, region_names=region_names,
        active_mask=active_mask, load_unit=load_unit, dataset=dataset,
        **kwargs)


def _simple_field(T=5, H=3, W=3, dt=0.5):
    F = np.zeros((T, 2, H, W), dtype=float)
    for t in range(T):
        F[t, 0] = (np.arange(H * W).reshape(H, W) + 1) * 0.5 + t
        F[t, 1] = 1.0 + t + 0.2 * np.arange(H * W).reshape(H, W)
    M = F > 3.5
    return _ctx(F, M=M, dt=dt)


class TestStage1Operators(unittest.TestCase):
    def test_grid_gradient_central_boundary_signs_and_values(self):
        H, W = 4, 5
        hh = np.arange(H)[:, None] * np.ones((1, W))
        ww = np.ones((H, 1)) * np.arange(W)[None, :]
        F = (2.0 * hh + 3.0 * ww).astype(float)
        F = np.stack([F, F], axis=0)[None]  # [1,2,H,W]
        ctx = _ctx(F, M=np.zeros_like(F, bool), dt=1.0)
        gh = ctx.grid_gradient_component("h")
        gw = ctx.grid_gradient_component("w")
        self.assertEqual(gh.status, "defined")
        self.assertEqual(gw.status, "defined")
        self.assertEqual(gh.unit, "load_u/grid_cell")
        self.assertEqual(gw.unit, "load_u/grid_cell")
        np.testing.assert_allclose(gh.value[0, 0], np.full((H, W), 2.0))
        np.testing.assert_allclose(gw.value[0, 0], np.full((H, W), 3.0))
        # explicit sign check with nonuniform field
        F2 = np.zeros((1, 2, 3, 3))
        F2[0, 0] = np.array([[0.0, 1.0, 4.0],
                             [2.0, 5.0, 9.0],
                             [7.0, 8.0, 10.0]])
        ctx2 = _ctx(F2, M=np.zeros_like(F2, bool), dt=1.0)
        g = ctx2.grid_gradient_component("h").value[0, 0]
        # row 0 one-sided F(1)-F(0)
        np.testing.assert_allclose(g[0], F2[0, 0, 1] - F2[0, 0, 0])
        # row 1 central (F(2)-F(0))/2
        np.testing.assert_allclose(g[1], (F2[0, 0, 2] - F2[0, 0, 0]) / 2.0)
        # row 2 backward F(2)-F(1)
        np.testing.assert_allclose(g[2], F2[0, 0, 2] - F2[0, 0, 1])

    def test_grid_gradient_valid_zero_participates_and_missing_invalid(self):
        F = np.ones((3, 2, 3, 3)) * 2.0
        V = np.ones_like(F, bool)
        M = np.zeros_like(F, bool)  # valid non-contact zeros not present
        M[:, 0, 1, 1] = True
        M[:, 0, 1, 0] = True
        # make one cell a valid non-contact zero; it must participate as 0
        F[:, 0, 1, 0] = 0.0
        M[:, 0, 1, 0] = False
        ctx = _ctx(F, V=V, M=M, dt=1.0)
        g = ctx.grid_gradient_component("w").value
        # interior (1,1) uses (1,2)=2 and (1,0)=0 -> (2-0)/2=1
        np.testing.assert_allclose(g[:, 0, 1, 1], 1.0)
        # missing cell invalidates gradient components requiring it
        V2 = np.ones_like(F, bool)
        V2[:, 0, 0, 2] = False
        ctx2 = _ctx(F, V=V2, M=M, dt=1.0)
        gw2 = ctx2.grid_gradient_component("w")
        gh2 = ctx2.grid_gradient_component("h")
        # col boundary w=2 at row0 requires (0,2) & (0,1) -> invalid
        self.assertFalse(gw2.valid[0, 0, 0, 2])
        self.assertTrue(np.isnan(gw2.value[0, 0, 0, 2]))
        # missing output position itself invalid
        self.assertFalse(gh2.valid[0, 0, 0, 2])
        # center missing at interior: output invalid; required neighbor invalid
        V3 = np.ones_like(F, bool)
        V3[:, 0, 1, 1] = False
        ctx3 = _ctx(F, V=V3, M=M, dt=1.0)
        gw3 = ctx3.grid_gradient_component("w")
        self.assertFalse(gw3.valid[:, 0, 1, 1].any())
        # neighbor missing invalidates adjacent central stencil
        V4 = np.ones_like(F, bool)
        V4[:, 0, 1, 2] = False
        ctx4 = _ctx(F, V=V4, M=M, dt=1.0)
        gw4 = ctx4.grid_gradient_component("w")
        self.assertFalse(gw4.valid[:, 0, 1, 1].any())
        # layout-out cell not zero-filled
        active = np.ones((2, 3, 3), bool)
        active[0, 0, 0] = False
        ctx5 = _ctx(F, V=V, M=M, active_mask=active, dt=1.0)
        gw5 = ctx5.grid_gradient_component("w")
        self.assertFalse(gw5.valid[:, 0, 0, 0].any())
        self.assertTrue(np.isnan(gw5.value[:, 0, 0, 0]).all())

    def test_underpressure_grid_gradient_layout_not_applicable(self):
        F = np.ones((3, 2, 1, 16))
        ctx = _ctx(F, M=np.zeros_like(F, bool), dt=0.1,
                   dataset="TactileUnderPressureAction")
        for comp in ("h", "w"):
            res = ctx.grid_gradient_component(comp)
            self.assertEqual(res.status, "layout_not_applicable")
            self.assertFalse(res.meta.get("computed", True))
            self.assertFalse(res.valid.any())
            self.assertTrue(np.isnan(res.value).all())
            self.assertEqual(res.unit, "load_u/grid_cell")
        reg = S1.STAGE1_OBJECT_REGISTRY
        for oid in ("spatial.grad_grid_row", "spatial.grad_grid_col"):
            self.assertIn("TactileUnderPressureAction",
                          reg[oid]["layout_exception"])
        objs = S1.compute_stage1_objects(ctx)
        self.assertEqual(objs["spatial.grad_grid_row"].status,
                         "layout_not_applicable")
        self.assertEqual(objs["spatial.grad_grid_col"].status,
                         "layout_not_applicable")

    def test_population_std_ddof0_and_weighted_stats_preserved(self):
        F = np.zeros((3, 2, 2, 2))
        F[:, 0, 0, 0] = [1.0, 2.0, 6.0]
        F[:, 0, 0, 1] = [0.0, 10.0, 10.0]
        F[:, 0, 1, :] = 1.0
        ctx = _ctx(F, M=np.ones_like(F, bool), dt=1.0)
        std = ctx.field_std()
        expected = np.std(F[:, 0, 0, 0], ddof=0)
        sample = np.std(F[:, 0, 0, 0], ddof=1)
        self.assertAlmostEqual(float(std.value[0, 0, 0]), expected,
                               places=12)
        self.assertNotAlmostEqual(expected, sample)
        self.assertEqual(std.meta["ddof"], 0)
        # weighted mean/std preserves supplied weights and differs from equal
        vals = np.array([0.0, 10.0])
        w = np.array([1.0, 3.0])
        mu, sd, W = OPS.weighted_mean_std_pop(vals, w)
        self.assertAlmostEqual(float(mu), 7.5)
        self.assertAlmostEqual(float(sd), np.sqrt(18.75))
        self.assertAlmostEqual(float(W), 4.0)
        # unethymic equal weight would be 5.0
        self.assertNotAlmostEqual(float(mu), 5.0)

    def test_mask_dedup_relations_and_unequal_area_not_merged(self):
        T = 5
        F = np.ones((T, 2, 2, 2))
        F[:, 0, 0, 0] = [0, 0, 5, 5, 5]
        M = np.zeros((T, 2, 2, 2), bool)
        M[:, 0, 0, 0] = [0, 0, 1, 1, 1]
        area = np.ones((2, 2, 2))
        area[0] = np.array([[1.0, 4.0], [9.0, 16.0]])
        ctx = _ctx(F, M=M, dt=0.5, cell_area=area)
        rho = ctx.mask_mean().value
        direct_std, direct_valid, _ = OPS.time_std(
            M.astype(float), ctx.V, dt=ctx.dt)
        derived = ctx.mask_std_time_derived().value
        np.testing.assert_allclose(derived, np.sqrt(rho * (1 - rho)))
        np.testing.assert_allclose(derived[direct_valid],
                                   direct_std[direct_valid], atol=1e-12)
        # area weighted spatial std identity with unequal areas per frame
        std_sp = ctx.spatial_mask_std_derived()
        area_clean = ctx._clean_area_field()
        p_w = (area_clean[:, 0] * M[:, 0]).sum(axis=(1, 2)) / \
            area_clean[:, 0].sum(axis=(1, 2))
        expected = np.sqrt(p_w * (1.0 - p_w))
        np.testing.assert_allclose(std_sp.value[:, 0], expected, atol=1e-12)
        # unequal areas per frame: create frame with one contact cell at
        # differing areas -> p differs; unweighted std differs
        M2 = np.zeros((2, 2, 1, 2), bool)
        M2[:, 0, 0, 0] = True
        F2 = np.ones((2, 2, 1, 2))
        area2 = np.ones((2, 1, 2))
        area2[0] = np.array([[1.0, 3.0]])
        ctx2 = _ctx(F2, M=M2, cell_area=area2, dt=1.0)
        dia = ctx2.spatial_mask_std_derived().value[0, 0]
        p = 1.0 / 4.0
        self.assertAlmostEqual(float(dia), np.sqrt(p * (1 - p)), places=12)
        self.assertNotAlmostEqual(float(dia), 0.5, places=3)
        checks = S1.check_stage1_native_identities(ctx2)
        self.assertTrue(checks["relations"]["eq_mask_space_std_dedup"]["passed"])
        diag = checks["relations"]["eq_mask_space_std_dedup"].get(
            "unweighted_cell_std_max_abs_diff_from_area_weighted")
        self.assertIsNotNone(diag)
        self.assertGreater(diag, 1e-6)

    def test_time_integral_mean_diff_missing_not_zero(self):
        T = 4
        F = np.ones((T, 2, 1, 1))
        F[:, 0, 0, 0] = [1.0, 2.0, 100.0, 4.0]
        V = np.ones_like(F, bool)
        V[2, 0, 0, 0] = False  # missing, value 100 must be excluded not 0
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=0.5)
        mean = ctx.field_mean()
        self.assertAlmostEqual(float(mean.value[0, 0, 0]), (1 + 2 + 4) / 3)
        integ = ctx.field_integral()
        self.assertAlmostEqual(float(integ.value[0, 0, 0]),
                               (1 + 2 + 4) * 0.5)
        self.assertAlmostEqual(float(
            integ.meta["effective_support_seconds"][0, 0, 0]), 1.5)
        # J = D_eff * mean per element
        self.assertAlmostEqual(float(integ.value[0, 0, 0]),
                               1.5 * float(mean.value[0, 0, 0]))
        # instance D uses N*dt even with partial missing
        dres = ctx.instance_duration()
        self.assertAlmostEqual(float(dres.value), 2.0)

    def test_time_forward_difference_no_missing_bridging_and_endpoints(self):
        F = np.zeros((4, 2, 1, 1))
        F[:, 0, 0, 0] = [1.0, 3.0, 7.0, 11.0]
        V = np.ones_like(F, bool)
        V[1, 0, 0, 0] = False
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=0.5)
        d = ctx.field_diff()
        self.assertEqual(d.value.shape, (3, 2, 1, 1))
        # intervals 0->1 and 1->2 invalid, 2->3 valid = (11-7)/0.5
        self.assertFalse(d.valid[:, 0, 0, 0][0])
        self.assertFalse(d.valid[:, 0, 0, 0][1])
        self.assertTrue(d.valid[2, 0, 0, 0])
        self.assertAlmostEqual(float(d.value[2, 0, 0, 0]), 8.0)
        self.assertTrue(np.isnan(d.value[0, 0, 0, 0]))
        # no bridging: derivative across missing 1->3 is not produced
        F2 = np.zeros((3, 2, 1, 1))
        F2[:, 0, 0, 0] = [1.0, 5.0, 9.0]
        F2[:, 1, 0, 0] = [1.0, 5.0, 9.0]
        V2 = np.ones_like(F2, bool)
        V2[1, 0, 0, 0] = False
        ctx2 = _ctx(F2, V=V2, M=np.zeros_like(F2, bool), dt=1.0)
        d2 = ctx2.field_diff()
        self.assertFalse(d2.valid[:, 0, 0, 0].any())
        self.assertTrue(d2.valid[:, 1, 0, 0].all())

    def test_contact_undefined_zero_denominator_and_single_cell_sigma(self):
        T = 3
        F0 = np.zeros((T, 2, 2, 2))
        M0 = np.zeros((T, 2, 2, 2), bool)
        ctx0 = _ctx(F0, M=M0, dt=0.5)
        sig = ctx0.load_nonsmoothness()
        self.assertEqual(sig.status, "undefined")
        self.assertFalse(sig.valid.any())
        self.assertEqual(sig.meta["reason_counts"]["no_contact_valid_support"],
                         T * 2)
        cc = ctx0.contact_center()
        self.assertEqual(cc.status, "undefined")
        self.assertFalse(cc.valid.any())
        self.assertEqual(ctx0.contact_area().value.sum(), 0.0)
        self.assertTrue(ctx0.contact_area().valid.all())
        self.assertFalse(ctx0.field_first_contact().valid.any())
        self.assertFalse(ctx0.field_last_contact().valid.any())
        cop = ctx0.cop()
        self.assertEqual(cop.status, "undefined")
        self.assertFalse(cop.valid.any())
        # single contact cell -> sigma 0 valid with count recorded
        F1 = np.ones((2, 2, 2, 2)) * 4.0
        M1 = np.zeros_like(F1, bool)
        M1[:, 0, 0, 0] = True
        ctx1 = _ctx(F1, M=M1, dt=0.5)
        sig1 = ctx1.load_nonsmoothness()
        self.assertTrue(sig1.valid[0, 0])
        self.assertEqual(float(sig1.value[0, 0]), 0.0)
        self.assertEqual(int(sig1.meta["n_contact_cells"][0, 0]), 1)
        self.assertEqual(sig1.meta["n_single_contact_cell_frame_feet"], 2)

    def test_missing_participation_and_contact_mask_threshold_rule(self):
        # valid raw values are low; invalid raw value is huge and must be
        # excluded from per-cell p95 (otherwise threshold would block contact)
        raw = np.array([1.0, 1000.0, 1.0]).reshape(3, 1, 1, 1)
        raw = np.concatenate([raw, raw], axis=1)
        V = np.ones_like(raw, bool)
        V[1, 0, 0, 0] = False
        M, meta = OPS.compute_contact_mask(
            raw, V, theta=0.2, theta_mode="relative_cell_p95",
            theta_frac=0.2)
        # valid p95 = 1 -> thr 0.2 -> raw 1 > 0.2 contact on valid frames
        self.assertTrue(M[0, 0, 0, 0])
        self.assertFalse(M[1, 0, 0, 0])
        self.assertTrue(M[2, 0, 0, 0])
        # foot1 has all frames valid including huge raw -> p95 large
        self.assertFalse(M[0, 1, 0, 0])
        self.assertEqual(meta["theta_mode"], "relative_cell_p95")
        # fixed threshold strict >
        Mf, _ = OPS.compute_contact_mask(
            np.array([[[1.0]]]), np.ones((1, 1, 1), bool),
            theta=1.0, theta_mode="fixed")
        self.assertFalse(Mf.any())
        # invalid raw value itself is never contact
        self.assertFalse(M[1, 0, 0, 0])

    def test_regions_and_area_weighting_by_config(self):
        F = np.ones((2, 2, 2, 3))
        F[:, 0, 0, :] = 5.0
        F[:, 0, 1, :] = 2.0
        area = np.ones((2, 2, 3))
        area[0] = 2.0
        M = np.ones((2, 2, 2, 3), bool)
        rm = np.zeros((2, 2, 3), bool)
        rm[0, :, 0:2] = True  # region a cols 0,1
        rm[1, :, 2] = True    # region b col 2
        ctx = _ctx(F, M=M, cell_area=area, region_masks=rm,
                   region_names=["a", "b"], dt=1.0)
        rl = ctx.region_load()
        self.assertEqual(rl.value.shape, (2, 2, 2))
        self.assertAlmostEqual(float(rl.value[0, 0, 0]),
                               (5.0 * 2 + 2.0 * 2))
        self.assertAlmostEqual(float(rl.value[0, 0, 1]), 5.0 + 2.0)
        ra = ctx.region_contact_area()
        self.assertAlmostEqual(float(ra.value[0, 0, 0]), 4 * 2.0)
        self.assertAlmostEqual(float(ra.value[0, 0, 1]), 2 * 2.0)
        # valid-support rule: missing cell excluded, not zero-filled; other
        # valid active cells in the region still contribute.
        V = np.ones_like(F, bool)
        V[0, 0, 0, 0] = False
        ctx2 = _ctx(F, V=V, M=M, cell_area=area, region_masks=rm,
                    region_names=["a", "b"], dt=1.0)
        rl2 = ctx2.region_load()
        self.assertTrue(rl2.valid[0, 0, 0])
        # region a originally 5+5+2+2=14; missing row0col0 value 5 -> 9
        self.assertAlmostEqual(float(rl2.value[0, 0, 0]), 9.0)
        self.assertTrue(rl2.valid[0, 0, 1])
        self.assertAlmostEqual(float(rl2.value[0, 0, 1]), 7.0)
        ra2 = ctx2.region_contact_area()
        self.assertTrue(ra2.valid[0, 0, 0])
        # 4 cells * area 2; one missing cell excluded -> 3 * 2 = 6
        self.assertAlmostEqual(float(ra2.value[0, 0, 0]), 6.0)
        # a frame-foot with no valid active cell is undefined, not zero
        Vnone = np.zeros_like(F, bool)
        ctx_none = _ctx(F, V=Vnone, M=M, cell_area=area, region_masks=rm,
                        region_names=["a", "b"], dt=1.0)
        self.assertFalse(ctx_none.load_total().valid.any())
        self.assertFalse(ctx_none.region_load().valid.any())
        self.assertTrue(np.isnan(ctx_none.load_total().value).all())

    def test_bilateral_objects_and_degeneracy(self):
        F = np.zeros((3, 2, 1, 1))
        F[:, 0, 0, 0] = [2.0, 0.0, 4.0]
        F[:, 1, 0, 0] = [2.0, 0.0, 1.0]
        V = np.ones_like(F, bool)
        V[2, 0, 0, 0] = False  # missing left on frame 2
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=0.5)
        b = ctx.bilateral_objects()
        self.assertAlmostEqual(float(b["bilateral.load_sum"].value[0]), 4.0)
        self.assertAlmostEqual(float(b["bilateral.load_diff"].value[0]), 0.0)
        self.assertAlmostEqual(float(b["bilateral.load_asymmetry"].value[0]),
                               0.0)
        # L_+=0 -> alpha undefined, not 0
        self.assertFalse(b["bilateral.load_asymmetry"].valid[1])
        self.assertTrue(np.isnan(b["bilateral.load_asymmetry"].value[1]))
        self.assertEqual(b["bilateral.load_asymmetry"].meta[
            "n_zero_total_frames"], 1)
        # missing foot frame invalidates sum/diff/alpha (not missing=0)
        for k in ("bilateral.load_sum", "bilateral.load_diff",
                  "bilateral.load_asymmetry"):
            self.assertFalse(b[k].valid[2])
            self.assertTrue(np.isnan(b[k].value[2]))

    def test_registry_and_single_contact_event_interval_notes(self):
        rep = S1.validate_stage1_registry()
        self.assertTrue(rep["valid"], rep["errors"])
        reg = S1.STAGE1_OBJECT_REGISTRY
        for oid in S1.STAGE1_REPRESENTATIVE_OBJECT_IDS:
            e = reg[oid]
            for k in ("value_branch", "axis", "operator_family", "parent_object_id",
                      "path", "coordinate_rule", "time_reference", "unit",
                      "valid_condition", "output_structure", "shape_desc",
                      "layout_exception", "implementation", "status",
                      "coverage_fields"):
                self.assertIn(k, e, f"{oid} missing {k}")
        # fixed names
        self.assertEqual(reg["time.field_mean"]["symbol"], "Fbar")
        self.assertEqual(reg["time.field_integral"]["symbol"], "J")
        self.assertEqual(reg["time.contact_occupancy_ratio"]["symbol"], "rho")
        self.assertEqual(reg["time.contact_cumulative_duration"]["symbol"], "C")
        self.assertEqual(reg["instance.duration_support"]["name"], "D")
        self.assertIn("event.contact_intervals", reg)
        self.assertIn("event.foot_contact_state", reg)
        for oid in ("time.temporal_centroid", "time.temporal_expansion"):
            self.assertEqual(reg[oid]["status"],
                             "not_in_first_batch_scope")
            self.assertIn("event.contact_intervals",
                          reg[oid]["notes"])
        self.assertTrue(all(
            v["relation_type"] == "compression"
            for v in S1.STAGE1_COMPRESSION_RELATIONS.values()))
        self.assertTrue(all(
            v["relation_type"] == "equivalence"
            for v in S1.STAGE1_EQUIVALENCE_RELATIONS.values()))
        self.assertEqual(
            S1.STAGE1_JOINT_REVERSIBLE_RELATIONS["joint_D_Fbar_to_J"][
                "relation_type"], "joint_reversible")
        self.assertIn("joint_sum_alpha_to_LR",
                      S1.STAGE1_JOINT_REVERSIBLE_RELATIONS)
        # stage2 registry
        rep2 = S2.validate_stage2_registry()
        self.assertTrue(rep2["valid"], rep2["errors"])
        self.assertEqual(rep2["pairing_ids"],
                         ["S1", "S2", "S3", "T1", "T2", "T3", "T4", "T5",
                          "T6", "B1", "D1", "D2"])


class TestContactIntervalsBase(unittest.TestCase):
    def _seq_ctx(self, states, dt=0.5):
        T = len(states)
        F = np.ones((T, 2, 1, 1))
        M = np.zeros((T, 2, 1, 1), bool)
        V = np.ones((T, 2, 1, 1), bool)
        for t, s in enumerate(states):
            if s == 1:
                M[t, 0, 0, 0] = True
            elif s == 0:
                M[t, 0, 0, 0] = False
            elif s == "missing":
                V[t, 0, 0, 0] = False
                M[t, 0, 0, 0] = False
        return _ctx(F, V=V, M=M, dt=dt)

    def test_example_two_intervals_and_foot_independence(self):
        states = [0, 0, 1, 1, 1, 0, 0, 1, 1, 0]
        T = len(states)
        F = np.ones((T, 2, 1, 1))
        M = np.zeros((T, 2, 1, 1), bool)
        for t, s in enumerate(states):
            M[t, 0, 0, 0] = bool(s)
        # right foot independent sequence with one interval on frames 0-1
        for t in (0, 1):
            M[t, 1, 0, 0] = True
        ctx = _ctx(F, M=M, dt=0.5)
        res = ctx.contact_intervals()
        self.assertEqual(res.status, "defined")
        ivals = res.meta["intervals"]
        left = [x for x in ivals if x["foot"] == "left"]
        right = [x for x in ivals if x["foot"] == "right"]
        self.assertEqual([(x["start_frame"], x["end_frame"]) for x in left],
                         [(2, 4), (7, 8)])
        self.assertEqual([x["n_contact_frames"] for x in left], [3, 2])
        self.assertEqual([x["observed_duration_seconds"] for x in left],
                         [1.5, 1.0])
        for x in left:
            self.assertFalse(x["truncated"])
        self.assertEqual([(x["start_frame"], x["end_frame"]) for x in right],
                         [(0, 1)])
        self.assertTrue(right[0]["truncated"])
        self.assertEqual(right[0]["start_endpoint"], "recording_boundary")
        self.assertFalse(right[0]["truncated_end"])
        # state values: left contact 1, right noncontact 0 valid
        st = ctx.foot_contact_state()
        self.assertTrue(st.valid[:, 0].all())
        np.testing.assert_allclose(st.value[:, 0],
                                   np.array(states, dtype=float))

    def test_no_smoothing_single_frame_and_all_zero_foot(self):
        # 1 0 1 not merged; single frame interval supported
        ctx = self._seq_ctx([1, 0, 1])
        res = ctx.contact_intervals()
        left = [x for x in res.meta["intervals"] if x["foot"] == "left"]
        self.assertEqual([(x["start_frame"], x["end_frame"]) for x in left],
                         [(0, 0), (2, 2)])
        self.assertEqual([x["n_contact_frames"] for x in left], [1, 1])
        self.assertEqual([x["observed_duration_seconds"] for x in left],
                         [0.5, 0.5])
        # all-zero right foot: defined empty intervals
        right = [x for x in res.meta["intervals"] if x["foot"] == "right"]
        self.assertEqual(right, [])
        pf = res.meta["per_foot"]["right"]
        self.assertEqual(pf["n_intervals"], 0)
        self.assertTrue(pf["all_zero_valid_noncontact"])
        # all-zero both feet
        ctx0 = self._seq_ctx([0, 0, 0])
        res0 = ctx0.contact_intervals()
        self.assertEqual(res0.status, "defined")
        self.assertEqual(res0.meta["n_intervals"], 0)
        self.assertEqual(res0.value.shape, (0, 7))

    def test_missing_truncation_no_bridging_and_missing_not_0_or_1(self):
        # 1 1 missing 1 1 -> two intervals, not merged; both truncated
        ctx = self._seq_ctx([1, 1, "missing", 1, 1], dt=0.25)
        res = ctx.contact_intervals()
        left = [x for x in res.meta["intervals"] if x["foot"] == "left"]
        self.assertEqual([(x["start_frame"], x["end_frame"]) for x in left],
                         [(0, 1), (3, 4)])
        self.assertTrue(left[0]["truncated"])
        self.assertTrue(left[0]["truncated_end"])
        self.assertEqual(left[0]["end_endpoint"], "missing_observation")
        self.assertEqual(left[0]["start_endpoint"], "recording_boundary")
        self.assertEqual(left[1]["start_endpoint"], "missing_observation")
        self.assertTrue(left[1]["truncated_start"])
        self.assertEqual(left[1]["end_endpoint"], "recording_boundary")
        st = ctx.foot_contact_state()
        # missing frame stored NaN/valid False, not 0 or 1
        self.assertFalse(st.valid[2, 0])
        self.assertTrue(np.isnan(st.value[2, 0]))
        # multi-cell foot: one valid contact + another invalid -> state 1;
        # one valid noncontact + another invalid -> missing unknown
        T = 2
        F = np.ones((T, 2, 1, 2))
        M = np.zeros_like(F, bool)
        V = np.ones_like(F, bool)
        M[:, 0, 0, 0] = True
        V[:, 0, 0, 1] = False
        ctx2 = _ctx(F, V=V, M=M, dt=1.0)
        st2 = ctx2.foot_contact_state()
        self.assertTrue(st2.valid[:, 0].all())
        np.testing.assert_allclose(st2.value[:, 0], [1.0, 1.0])
        M[:, 0, 0, 0] = False
        ctx3 = _ctx(F, V=V, M=M, dt=1.0)
        st3 = ctx3.foot_contact_state()
        self.assertFalse(st3.valid[:, 0].any())
        self.assertTrue(np.isnan(st3.value[:, 0]).all())

    def test_boundary_all_contact_truncated_and_partition_consistency(self):
        ctx = self._seq_ctx([1, 1, 1], dt=0.5)
        res = ctx.contact_intervals()
        left = [x for x in res.meta["intervals"] if x["foot"] == "left"]
        self.assertEqual(len(left), 1)
        x = left[0]
        self.assertTrue(x["truncated"])
        self.assertTrue(x["truncated_start"] and x["truncated_end"])
        self.assertEqual(x["start_endpoint"], "recording_boundary")
        self.assertEqual(x["end_endpoint"], "recording_boundary")
        self.assertEqual(x["observed_duration_seconds"], 1.5)
        checks = S1.check_stage1_native_identities(ctx)
        rel = checks["relations"]["contact_interval_partition_consistency"]
        self.assertTrue(rel["passed"])
        self.assertEqual(checks["failed_relations"], [])


class TestStage1NativeIdentities(unittest.TestCase):
    def test_identities_pass_full_and_condition_not_met_on_partial_missing(self):
        ctx = _simple_field(T=5, H=3, W=3, dt=0.5)
        objs = S1.compute_stage1_objects(ctx)
        checks = S1.check_stage1_native_identities(ctx, objs)
        self.assertTrue(checks["all_checked_passed"], checks)
        self.assertEqual(checks["failed_relations"], [])
        for rid, rel in checks["relations"].items():
            if rel.get("condition_met"):
                self.assertTrue(rel.get("passed"), rid)
        # partial missing with different per-cell time support -> sum/mean
        # commutation and D-based identities condition_not_met; not merged
        F = np.ones((4, 2, 2, 2)) * 2.0
        V = np.ones_like(F, bool)
        V[0, 0, 0, 0] = False  # only cell (0,0) has 3 valid frames
        ctx2 = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=0.5)
        objs2 = S1.compute_stage1_objects(ctx2)
        checks2 = S1.check_stage1_native_identities(ctx2, objs2)
        rel_sum = checks2["relations"]["eq_sum_mean_commute"]
        self.assertFalse(rel_sum["condition_met"])
        self.assertEqual(rel_sum["status"], "condition_not_met")
        self.assertIsNone(rel_sum["passed"])
        self.assertEqual(checks2["relations"]["joint_D_Fbar_to_J"]["status"],
                         "condition_not_met")
        self.assertEqual(checks2["relations"]["joint_D_rho_to_C"]["status"],
                         "condition_not_met")
        # mask dedup still holds on partial support (same valid support)
        self.assertTrue(checks2["relations"][
            "eq_mask_time_std_dedup"]["passed"])

    def test_contact_interval_object_consistent_with_state(self):
        T = 4
        F = np.ones((T, 2, 1, 1))
        M = np.zeros_like(F, bool)
        M[1, 0, 0, 0] = True
        ctx = _ctx(F, M=M, dt=0.5)
        objs = S1.compute_stage1_objects(ctx)
        self.assertEqual(objs["event.contact_intervals"].status, "defined")
        self.assertEqual(objs["event.contact_intervals"].meta["n_intervals"], 1)


class TestStage2Pairings(unittest.TestCase):
    def test_all_pairings_recovery_and_metadata(self):
        ctx = _simple_field(T=5, H=3, W=3, dt=0.5)
        pairs = S2.build_all_pairings(ctx)
        self.assertEqual(list(pairs.keys()), list(S2.PAIRING_IDS))
        for pid, res in pairs.items():
            self.assertEqual(res.status, "defined", (pid, res.status,
                                                     res.reason))
            self.assertTrue(res.executed)
            self.assertEqual(res.recovery["status"], "passed",
                             (pid, res.recovery))
            self.assertTrue(res.recovery["passed"])
            self.assertLess(res.recovery["max_abs_error"], 1e-8)
            self.assertIn("tolerance", res.recovery)
            self.assertIn("rtol", res.recovery)
            self.assertIn("atol", res.recovery)
            self.assertIn("mother", res.units)
            self.assertIn("remainder", res.units)
            self.assertIn("recovery", res.units)
            self.assertTrue(res.broadcast)
            self.assertIsNotNone(res.remainder_dimensions)
            self.assertGreater(res.remainder.n_valid(), 0)
            self.assertIsNotNone(res.mother)
            self.assertGreaterEqual(len(res.factors), 1)
        # standardization pairings save raw std and actual divisor
        for pid in ("T2", "T3", "T4"):
            res = pairs[pid]
            self.assertIsNotNone(res.raw_std)
            self.assertIsNotNone(res.actual_divisor)
            self.assertEqual(res.standardization["epsilon"], 1e-6)
            self.assertEqual(res.epsilon if hasattr(res, "epsilon") else
                             res.standardization["epsilon"], 1e-6)
            self.assertIn("raw_std", res.standardization)
            self.assertIn("actual_divisor", res.standardization)
            finite = np.isfinite(res.actual_divisor)
            self.assertTrue(np.all(res.actual_divisor[finite] >= 1e-6 - 1e-15))
        # T3/T4 factor subterms
        for pid in ("T3", "T4"):
            self.assertEqual(set(pairs[pid].factor_subterms.keys()),
                             {"mean", "std", "joint"})
            self.assertEqual([f.object_id for f in pairs[pid].factors][:2],
                             (["time.field_mean", "time.field_std"]
                              if pid == "T3" else
                              ["time.load_total_mean",
                               "time.load_total_std"]))
        # S3 sum of remainder 1 diagnostic
        self.assertLess(res.recovery["max_abs_error"], 1e-8)

    def test_epsilon_absolute_floor_constant_group_and_recovery(self):
        T = 4
        F = np.zeros((T, 2, 1, 2))
        # foot0 cell0: constant nonzero -> sigma 0 floor applied
        F[:, 0, 0, 0] = 5.0
        # foot0 cell1: large amplitude + tiny variation sigma=1e-5 > eps
        F[:, 0, 0, 1] = 1000.0 + np.arange(T) * 1e-5 / 3.0 * 0  # set below
        vals = 1000.0 + np.array([-1.5, -0.5, 0.5, 1.5]) * 1e-5
        F[:, 0, 0, 1] = vals
        # foot1: single valid frame -> sigma 0 floor applied
        F[:, 1, 0, 0] = [1.0, 2.0, 3.0, 4.0]
        F[:, 1, 0, 1] = 2.0
        V = np.ones_like(F, bool)
        V[1:, 1, 0, 1] = False
        M = np.zeros_like(F, bool)
        ctx = _ctx(F, V=V, M=M, dt=0.5, region_masks=np.ones((1, 1, 2), bool))
        pairs = S2.build_all_pairings(ctx)
        for pid in ("T2", "T3"):
            res = pairs[pid]
            raw = res.raw_std
            div = res.actual_divisor
            # constant cell raw std 0 -> divisor 1e-6
            self.assertEqual(float(raw[0, 0, 0]), 0.0)
            self.assertEqual(float(div[0, 0, 0]), 1e-6)
            # tiny variation cell raw std 1e-5 > 1e-6 -> NOT floored
            self.assertLess(float(raw[0, 0, 1]), 1.2e-5)
            self.assertGreater(float(raw[0, 0, 1]), 1.0e-5)
            self.assertEqual(float(div[0, 0, 1]), float(raw[0, 0, 1]))
            # single valid observation cell sigma 0 -> floor applied
            self.assertEqual(float(raw[1, 0, 1]), 0.0)
            self.assertEqual(float(div[1, 0, 1]), 1e-6)
            self.assertTrue(res.states["has_constant_group"])
            self.assertTrue(res.states["epsilon_floor_applied"])
            self.assertGreaterEqual(
                res.states["n_epsilon_floor_applied_cells"], 2)
            self.assertEqual(res.recovery["status"], "passed")
            self.assertTrue(res.recovery["passed"])
            # recovery formula with saved divisor holds on valid support
            R = res.remainder.value
            if pid == "T2":
                # T2 does not subtract mean: constant cell R = 5/1e-6
                self.assertAlmostEqual(float(R[0, 0, 0, 0]),
                                       5.0 / 1e-6, places=3)
            else:
                # T3 constant cell residual is 0
                self.assertAlmostEqual(float(R[0, 0, 0, 0]), 0.0)
                self.assertAlmostEqual(
                    float(res.factor_subterms["mean"].value[0, 0, 0]), 5.0)
            # T2/T3 remainder invalid on missing foot1 cell times
            self.assertFalse(res.remainder.valid[1, 1, 0, 1])
            self.assertTrue(np.isnan(res.remainder.value[1, 1, 0, 1]))
            # manual recovery using saved actual divisor (epsilon floor cell)
            Rm = res.remainder.value
            if pid == "T2":
                rec_manual = div[0, 0, 0] * Rm[:, 0, 0, 0]
            else:
                mu_val = res.factor_subterms["mean"].value[0, 0, 0]
                rec_manual = div[0, 0, 0] * Rm[:, 0, 0, 0] + mu_val
            np.testing.assert_allclose(rec_manual, F[:, 0, 0, 0],
                                       atol=1e-12)
            # unfloored cell actual divisor equals saved raw std
            self.assertEqual(float(div[0, 0, 1]),
                             float(raw[0, 0, 1]))
        # T4 same per-foot curve constant / unfloored check
        res_t4 = pairs["T4"]
        self.assertEqual(res_t4.standardization["epsilon"], 1e-6)
        self.assertTrue(np.all(res_t4.actual_divisor >= 1e-6 - 1e-15))
        self.assertEqual(res_t4.recovery["status"], "passed")
        # T2 no mean subtraction: shifting F by constant preserves sigma
        # but shifts remainder; T3 remainder invariant
        Fshift = F.copy() + 100.0
        ctxs = _ctx(Fshift, V=V, M=M, dt=0.5,
                    region_masks=np.ones((1, 1, 2), bool))
        ps = S2.build_all_pairings(ctxs)
        np.testing.assert_allclose(ps["T2"].raw_std, pairs["T2"].raw_std,
                                   atol=1e-8)
        # unfloored cell T2 temporal std of R equals 1; T3 mean of R ~0
        R2 = ps["T2"].remainder
        rstd, rv, _ = OPS.time_std(R2.value, R2.valid, dt=0.5)
        mask_ok = rv & (ps["T2"].raw_std >= 1e-6)
        if mask_ok.any():
            np.testing.assert_allclose(rstd[mask_ok], 1.0, atol=1e-8)
        R3 = ps["T3"].remainder
        rmean, rm, _ = OPS.time_mean(R3.value, R3.valid, dt=0.5)
        self.assertTrue(np.all(np.abs(rmean[rm]) < 1e-10))

    def test_zero_denominator_and_missing_states_no_zero_fill(self):
        # all zero field valid
        F0 = np.zeros((3, 2, 2, 2))
        M0 = np.zeros_like(F0, bool)
        ctx0 = _ctx(F0, M=M0, dt=1.0)
        p0 = S2.build_all_pairings(ctx0)
        for pid in ("S1", "S2", "T6", "B1"):
            self.assertEqual(p0[pid].status, "undefined",
                             (pid, p0[pid].status, p0[pid].reason))
            self.assertTrue(p0[pid].executed)
            self.assertFalse(p0[pid].remainder.valid.any())
            self.assertTrue(np.isnan(p0[pid].remainder.value).all())
            self.assertGreater(
                p0[pid].states["n_zero_denominator_elements"], 0)
            self.assertIsNone(p0[pid].recovery["passed"])
            self.assertEqual(p0[pid].recovery["status"],
                             "not_checked_no_valid_elements")
        # T6 with some zero max cells -> undefined only those cells?
        F = np.ones((2, 2, 2, 2))
        F[:, 1, 1, 1] = 0.0
        ctx = _ctx(F, M=np.ones_like(F, bool), dt=1.0)
        p = S2.build_pairing("T6", ctx)
        self.assertTrue(p.remainder.valid[:, 1, 0, 0].all())
        self.assertFalse(p.remainder.valid[:, 1, 1, 1].any())
        self.assertEqual(p.states["n_zero_denominator_elements"], 2)
        # S1 missing cell at one frame -> load invalid that frame, remainder
        # invalid at valid cells of that frame, no zero fill
        Fm = np.ones((3, 2, 2, 2))
        V = np.ones_like(Fm, bool)
        V[1, 0, 0, 0] = False
        ctxm = _ctx(Fm, V=V, M=np.zeros_like(Fm, bool), dt=1.0)
        s1 = S2.build_pairing("S1", ctxm)
        self.assertEqual(s1.status, "defined")
        # valid-support rule: at frame 1 missing cell is invalid (no zero
        # fill), but other valid cells of the same foot remain defined using
        # the load total over valid active cells.
        self.assertFalse(s1.remainder.valid[1, 0, 0, 0])
        self.assertTrue(np.isnan(s1.remainder.value[1, 0, 0, 0]))
        self.assertTrue(s1.remainder.valid[1, 0, 0, 1])
        self.assertTrue(s1.remainder.valid[1, 0, 1, 0])
        self.assertTrue(s1.remainder.valid[1, 0, 1, 1])
        self.assertTrue(s1.remainder.valid[0, 0].all())
        self.assertTrue(s1.remainder.valid[2, 0].all())
        self.assertEqual(s1.states["n_missing_factor_elements"], 0)
        # every mother-valid cell is defined; the missing cell itself is not
        # part of mother_valid and is never zero-filled
        self.assertTrue(s1.states["fully_defined_on_mother_support"])
        self.assertEqual(s1.remainder.meta["meta"] if False else
                         s1.factors[0].meta[
                             "complete_active_cell_support_required"], False)
        # T1 missing time excluded from mean, remainder invalid at missing
        t1 = S2.build_pairing("T1", ctxm)
        self.assertEqual(t1.recovery["status"], "passed")
        self.assertFalse(t1.remainder.valid[1, 0, 0, 0])
        self.assertAlmostEqual(float(t1.factor_subterms.get("mean", t1.factors[0]).value[0, 0, 0]), 1.0)

    def test_s3_common_support_restriction_and_no_merge(self):
        F = np.ones((4, 2, 2, 2)) * 2.0
        V = np.ones_like(F, bool)
        V[0, 0, 0, 0] = False
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=1.0)
        s3 = S2.build_pairing("S3", ctx)
        self.assertEqual(s3.status, "defined")
        self.assertTrue(s3.support[
            "S3_support_restricted_to_common_complete_frames"])
        self.assertEqual(s3.support["S3_common_complete_frames_per_foot"],
                         [3, 4])
        self.assertTrue(s3.recovery["passed"])
        self.assertLess(s3.support[
            "S3_remainder_sum_equals_1_max_abs_deviation"], 1e-10)
        self.assertTrue(s3.support["S3_remainder_not_merged_with_mean_of_q"])
        # stage1 per-cell mean for cell (0,0) excludes frame 0 -> differs
        m1 = ctx.field_mean().value
        self.assertAlmostEqual(float(s3.mother.value[0, 0, 0]), 2.0)
        self.assertAlmostEqual(float(m1[0, 0, 0]), 2.0)

    def test_t5_cop_support_only_no_interpolation(self):
        T = 4
        F = np.ones((T, 2, 1, 1)) * 2.0
        # left foot total zero at frames 1,2 -> COP undefined there
        F[1:3, 0, 0, 0] = 0.0
        M = np.zeros_like(F, bool)
        ctx = _ctx(F, M=M, dt=0.5)
        t5 = S2.build_pairing("T5", ctx)
        self.assertEqual(t5.status, "defined")
        self.assertTrue(t5.support["cop_support_only"])
        self.assertFalse(t5.support["interpolation_used"])
        self.assertEqual(t5.support["n_cop_valid_frames_per_foot"],
                         [2, 4])
        self.assertEqual(t5.support["n_cop_undefined_frames_per_foot"],
                         [2, 0])
        # remainder invalid on undefined COP frames (no interpolation)
        self.assertFalse(t5.remainder.valid[1, 0].any())
        self.assertFalse(t5.remainder.valid[2, 0].any())
        self.assertTrue(np.isnan(t5.remainder.value[1, 0]).all())
        self.assertTrue(t5.remainder.valid[:, 1].all())
        # mean uses only valid frames (2,3), equals COP there since constant
        cm = t5.factor_subterms.get("mean", t5.factors[0])
        self.assertTrue(cm.valid[0].all())
        self.assertAlmostEqual(float(cm.value[0, 0]), 0.0)
        self.assertTrue(t5.recovery["passed"])
        # all frames zero load -> empty COP support -> pairing unavailable
        F0 = np.zeros_like(F)
        ctx0 = _ctx(F0, M=M, dt=0.5)
        t50 = S2.build_pairing("T5", ctx0)
        self.assertEqual(t50.status, "pairing_unavailable")
        self.assertFalse(t50.executed)
        self.assertEqual(t50.reason, "cop_defined_support_empty")

    def test_b1_shares_zero_denominator_and_alpha_equivalence(self):
        F = np.zeros((4, 2, 1, 1))
        F[:, 0, 0, 0] = [3.0, 0.0, 4.0, 2.0]
        F[:, 1, 0, 0] = [1.0, 0.0, 2.0, 1.0]
        V = np.ones_like(F, bool)
        V[3, 0, 0, 0] = False  # missing foot frame
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=1.0)
        b1 = S2.build_pairing("B1", ctx)
        self.assertEqual(b1.status, "defined")
        # frame 1 L_+=0 -> undefined zero denominator, shares invalid
        self.assertFalse(b1.remainder.valid[1].all())
        self.assertTrue(np.isnan(b1.remainder.value[1]).all())
        self.assertGreaterEqual(b1.states["n_zero_denominator_elements"], 2)
        # frame 3 missing foot -> invalid pair, not filled
        self.assertFalse(b1.remainder.valid[3].all())
        self.assertTrue(np.isnan(b1.remainder.value[3]).all())
        # valid frames shares sum 1; alpha equivalence error small
        self.assertLess(b1.support[
            "share_sum_equals_1_max_abs_deviation"], 1e-12)
        self.assertLess(b1.support["alpha_equivalence_max_abs_error"], 1e-12)
        self.assertTrue(b1.recovery["passed"])
        self.assertEqual(b1.factors[0].object_id, "bilateral.load_sum")

    def test_d1_d2_unavailable_on_partial_missing_and_defined_full(self):
        F = np.ones((4, 2, 2, 2)) * 2.0
        V = np.ones_like(F, bool)
        # partial missing one cell/time -> non-uniform effective support
        V[1, 0, 0, 0] = False
        ctx = _ctx(F, V=V, M=np.ones_like(F, bool), dt=0.5)
        for pid in ("D1", "D2"):
            res = S2.build_pairing(pid, ctx)
            self.assertEqual(res.status, "pairing_unavailable")
            self.assertFalse(res.executed)
            self.assertIn("non_uniform_time_support",
                          res.reason)
            self.assertIsNone(res.remainder.value)
            self.assertEqual(res.recovery["status"],
                             "not_executed_pairing_unavailable")
            self.assertIsNone(res.recovery["passed"])
            self.assertFalse(res.support["common_uniform_time_support"])
            self.assertTrue(res.support["pairing_skipped"])
        # full valid support -> defined and equals mean / rho
        ctx2 = _ctx(F, M=np.ones_like(F, bool), dt=0.5)
        d1 = S2.build_pairing("D1", ctx2)
        d2 = S2.build_pairing("D2", ctx2)
        self.assertEqual(d1.status, "defined")
        self.assertEqual(d2.status, "defined")
        self.assertAlmostEqual(float(d1.remainder.value[0, 0, 0]), 2.0)
        self.assertAlmostEqual(float(d2.remainder.value[0, 0, 0]), 1.0)
        np.testing.assert_allclose(
            d1.remainder.value[ctx2.active_mask],
            ctx2.field_mean().value[ctx2.active_mask], atol=1e-12)
        np.testing.assert_allclose(
            d2.remainder.value[ctx2.active_mask],
            ctx2.mask_mean().value[ctx2.active_mask], atol=1e-12)
        self.assertLess(d1.support[
            "equals_stage1_mean_or_rho_max_abs_diff"], 1e-12)
        self.assertLess(d2.support[
            "equals_stage1_mean_or_rho_max_abs_diff"], 1e-12)
        self.assertTrue(d1.recovery["passed"])
        self.assertTrue(d2.recovery["passed"])
        # uniform partial support (same valid mask for all active cells):
        # use actual effective support D_eff = n_valid * dt, not a strict
        # full-support-only skip.
        V_uni = np.ones_like(F, bool)
        V_uni[1, :, :, :] = False  # frame 1 missing uniformly for all cells
        ctx_uni = _ctx(F, V=V_uni, M=np.ones_like(F, bool), dt=0.5)
        d1u = S2.build_pairing("D1", ctx_uni)
        d2u = S2.build_pairing("D2", ctx_uni)
        self.assertEqual(d1u.status, "defined")
        self.assertEqual(d2u.status, "defined")
        self.assertTrue(d1u.support["uses_effective_uniform_D"])
        self.assertAlmostEqual(float(d1u.support["D_scale_used"]),
                               3 * 0.5)
        self.assertTrue(d1u.recovery["passed"])
        self.assertTrue(d2u.recovery["passed"])
        np.testing.assert_allclose(
            d1u.remainder.value[ctx_uni.active_mask],
            ctx_uni.field_mean().value[ctx_uni.active_mask], atol=1e-12)
        np.testing.assert_allclose(
            d2u.remainder.value[ctx_uni.active_mask],
            ctx_uni.mask_mean().value[ctx_uni.active_mask], atol=1e-12)

    def test_t4_and_t2_t3_zero_denom_constant_and_missing_states(self):
        T = 3
        F = np.ones((T, 2, 1, 1)) * 2.0
        F[:, 0, 0, 0] = [1.0, 2.0, 4.0]
        V = np.ones_like(F, bool)
        V[2, 1, 0, 0] = False  # right foot one missing frame
        ctx = _ctx(F, V=V, M=np.zeros_like(F, bool), dt=0.5)
        pairs = S2.build_all_pairings(ctx)
        for pid in ("T2", "T3", "T4"):
            res = pairs[pid]
            self.assertEqual(res.standardization["ddof"], 0)
            self.assertEqual(res.standardization["epsilon"], 1e-6)
            self.assertTrue(res.recovery["passed"])
            self.assertIn("standardization_axis", res.support)
        # right foot constant curve -> T4 sigma 0 floor divisor 1e-6
        t4 = pairs["T4"]
        self.assertEqual(float(t4.raw_std[1]), 0.0)
        self.assertEqual(float(t4.actual_divisor[1]), 1e-6)
        self.assertGreaterEqual(t4.states["n_epsilon_floor_applied_cells"], 1)
        self.assertTrue(t4.states["has_constant_group"])
        # manual recovery of right constant foot with actual divider 1e-6
        rec_r = (t4.actual_divisor[1] * t4.remainder.value[:, 1] +
                 t4.factor_subterms["mean"].value[1])
        ok_r = t4.remainder.valid[:, 1]
        np.testing.assert_allclose(rec_r[ok_r], F[ok_r, 1, 0, 0],
                                   atol=1e-12)
        # T4 right foot missing frame remainder invalid there
        self.assertFalse(t4.remainder.valid[2, 1])
        self.assertTrue(np.isnan(t4.remainder.value[2, 1]))
        # T2/T3 missing frame invalid in remainder
        for pid in ("T2", "T3"):
            self.assertFalse(pairs[pid].remainder.valid[2, 1, 0, 0])
            self.assertTrue(np.isnan(
                pairs[pid].remainder.value[2, 1, 0, 0]))


class TestProtocolsAndEvaluation(unittest.TestCase):
    def _records(self):
        recs = []
        idx = 0
        for s_i, subj in enumerate(("S1", "S2", "S3")):
            for a_i, act in enumerate(("walk", "run")):
                for rep in range(4):
                    recs.append({
                        "instance_id": f"{subj}_{act}_{rep}",
                        "subject": subj,
                        "class_name": act,
                        "label": a_i,
                        "recording_id": f"{subj}_{act}_rec{rep}",
                        "split_group": f"{subj}_{act}_rec{rep}",
                    })
                    idx += 1
        return recs

    def test_task_loso_and_identity_protocol_isolation(self):
        recs = self._records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        self.assertEqual(task["protocol"], "task_loso")
        self.assertEqual(task["held_out_subject"], "S3")
        self.assertEqual(task["status"], "sufficient")
        train_sub = set(task["splits"]["train"]["subjects"])
        val_sub = set(task["splits"]["val"]["subjects"])
        test_sub = set(task["splits"]["test"]["subjects"])
        self.assertNotIn("S3", train_sub | val_sub)
        self.assertEqual(test_sub, {"S3"})
        self.assertFalse(task["splits"]["train"]["instance_ids"] and
                         set(task["splits"]["train"]["instance_ids"]) &
                         set(task["splits"]["test"]["instance_ids"]))
        ident = EV.build_identity_protocol(
            recs, held_out_subject="S3", per_action=True,
            val_fraction=0.25, seed=0, min_recordings_per_split=1)
        self.assertEqual(ident["protocol"], "identity_cross_recording")
        self.assertEqual(ident["status"], "sufficient")
        self.assertEqual(ident["evaluated_identities"], ["S1", "S2"])
        self.assertNotIn("S3", ident["evaluated_identities"])
        # no recording appears in multiple splits; identities in train
        inst_by_id = {r["instance_id"]: r for r in ident["instances"]}
        rec_sides = {}
        for side in ("train", "val", "test"):
            for iid in ident["splits"][side]["instance_ids"]:
                r = inst_by_id[iid]
                self.assertNotEqual(r["subject"], "S3")
                rec_sides.setdefault((r["subject"], r["recording_id"]),
                                     set()).add(side)
        self.assertTrue(all(len(v) == 1 for v in rec_sides.values()))
        self.assertTrue(set(ident["splits"]["test"]["subjects"]) <=
                        set(ident["splits"]["train"]["subjects"]))
        # every stratum split recording-disjoint
        for row in ident["support"]["strata"]:
            self.assertTrue(row["recording_disjoint_across_splits"])
        val = EV.validate_protocol_isolation(task, ident)
        self.assertTrue(val["valid"], val["errors"])
        self.assertTrue(val["checks"]["task_protocol"][
            "held_out_subject_not_in_task_train_val"])
        self.assertTrue(val["checks"]["identity_protocol"][
            "evaluated_test_identities_present_in_train"])
        self.assertTrue(val["checks"]["identity_protocol"][
            "no_recording_sliced_across_splits"])
        self.assertTrue(val["checks"]["cross_protocol"][
            "identity_uses_no_task_held_out_subject_instances"])
        # split assignments differ in kind between protocols
        self.assertNotEqual(task["split_unit"], ident["split_unit"])

    def test_identity_insufficient_support_no_same_recording_split(self):
        # S1 action walk has only 2 independent recordings -> insufficient
        recs = []
        for subj in ("S1", "S2"):
            for rep in range(4):
                recs.append({
                    "instance_id": f"{subj}_walk_{rep}",
                    "subject": subj, "class_name": "walk", "label": 0,
                    "recording_id": f"{subj}_walk_rec{rep}",
                    "split_group": f"{subj}_walk_rec{rep}",
                })
        # S1 run has 1 recording with 3 instances -> must NOT be split
        for k in range(3):
            recs.append({
                "instance_id": f"S1_run_{k}", "subject": "S1",
                "class_name": "run", "label": 1,
                "recording_id": "S1_run_rec0",
                "split_group": "S1_run_rec0",
            })
        ident = EV.build_identity_protocol(
            recs, held_out_subject="S3", per_action=True,
            seed=0, min_recordings_per_split=1)
        rows = ident["support"]["strata"]
        run_rows = [r for r in rows if r["action"] == "run"]
        self.assertEqual(len(run_rows), 1)
        self.assertEqual(run_rows[0]["status"],
                         "insufficient_independent_recordings")
        self.assertFalse(run_rows[0]["evaluable"])
        self.assertGreaterEqual(ident["support"]["n_strata_insufficient"], 1)
        # no run instance appears in any split
        all_split_ids = set()
        for side in ("train", "val", "test"):
            all_split_ids |= set(ident["splits"][side]["instance_ids"])
        self.assertFalse(any("S1_run_" in x for x in all_split_ids))
        self.assertEqual(ident["status"], "sufficient")
        # missing recording_id cannot be split
        recs2 = [{"instance_id": f"S1_walk_{i}", "subject": "S1",
                  "class_name": "walk", "label": 0}
                 for i in range(3)]
        ident2 = EV.build_identity_protocol(
            recs2, held_out_subject="S3", seed=0)
        self.assertEqual(ident2["status"], "insufficient_data")
        self.assertEqual(
            ident2["support"]["strata"][0]["reason"],
            "missing_recording_id")
        ev = EV.evaluate_branch_on_protocol(
            ident2, {"a": {r["instance_id"]: np.array([1.0, 2.0])
                           for r in recs2}},
            target_kind="classification",
            class_names=ident2["classes"] or ["S1"],
            branch_spec={"template": "LowDimEncoder"})
        self.assertEqual(ev["status"], "insufficient_data")
        self.assertFalse(ev["evaluated"])
        self.assertFalse(ev["labels_used_for_encoder_fit"])

    def test_common_support_intersection_and_exclusion_reasons(self):
        recs = self._records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        tr_ids = task["splits"]["train"]["instance_ids"]
        va_ids = task["splits"]["val"]["instance_ids"]
        te_ids = task["splits"]["test"]["instance_ids"]
        # branch theta missing one train id, R missing one test id
        evalX = set(tr_ids + va_ids + te_ids)
        evalTh = set(evalX) - {tr_ids[0]}
        evalR = set(evalX) - {te_ids[0]}
        evalJoint = set(evalX) - {tr_ids[1]}
        support = EV.build_common_support(
            task, {"X": evalX, "theta": evalTh, "R": evalR,
                   "joint": evalJoint},
            branches=("X", "theta", "R", "joint"))
        self.assertEqual(support["status"], "sufficient")
        self.assertEqual(support["common_counts"]["train"],
                         len(tr_ids) - 2)
        self.assertEqual(support["common_counts"]["test"],
                         len(te_ids) - 1)
        self.assertNotIn(tr_ids[0],
                         support["common_instance_ids"]["train"])
        self.assertNotIn(te_ids[0],
                         support["common_instance_ids"]["test"])
        self.assertGreater(support["exclusion_reason_counts"]["train"][
            "theta"].get("not_evaluable", 0), 0)
        # empty support -> insufficient_data
        support2 = EV.build_common_support(
            task, {"X": set(), "theta": evalTh, "R": evalR,
                   "joint": evalJoint},
            branches=("X", "theta", "R", "joint"))
        self.assertEqual(support2["status"], "insufficient_data")
        self.assertTrue(any("empty_common" in r for r in support2["reasons"]))
        # explicit reasons dict
        ev_map = {iid: (iid != tr_ids[0], "test_exclusion_reason")
                  for iid in evalX}
        sup3 = EV.build_common_support(
            task, {"X": ev_map, "theta": evalTh, "R": evalR,
                   "joint": evalJoint},
            branches=("X", "theta", "R", "joint"))
        self.assertEqual(sup3["exclusion_reason_counts"]["train"]["X"].get(
            "test_exclusion_reason"), 1)

    def test_linear_readout_metrics_no_label_leakage_and_deltas(self):
        recs = self._records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        all_ids = [r["instance_id"] for r in recs]
        rng = np.random.RandomState(0)
        # small lowdim arrays; features correlated with label somewhat
        items = {}
        for r in recs:
            lbl = 0 if r["class_name"] == "walk" else 1
            feat = np.array([float(lbl) + 0.1 * rng.randn(),
                             1.0 + 0.2 * rng.randn(),
                             float(lbl) * 0.5 + 0.1 * rng.randn()],
                            dtype=float)
            items[r["instance_id"]] = feat
        branch_specs = {"X": {"template": "LowDimEncoder"},
                        "theta": {"template": "LowDimEncoder"},
                        "R": {"template": "LowDimEncoder"},
                        "joint": {"template": "LowDimEncoder"}}
        branch_items = {"X": items, "theta": items, "R": items,
                        "joint": items}
        ro_cfg = {"steps": 8, "lr": 0.05, "eval_every": 4,
                  "nonlinear_readout": False}
        res = EV.evaluate_pairing_protocol(
            task, branch_items, target_kind="classification",
            class_names=task["classes"], labels_by_id=task[
                "label_by_instance_id"],
            branch_specs=branch_specs,
            readout_config=ro_cfg, encoder_config={"max_epochs": 1},
            device="cpu", seed=0)
        self.assertTrue(res["evaluated"], res.get("reason"))
        self.assertEqual(res["status"], "evaluated")
        for b in ("X", "theta", "R", "joint"):
            br = res["branches"][b]
            self.assertEqual(br["status"], "evaluated")
            self.assertFalse(br["labels_used_for_encoder_fit"])
            self.assertFalse(br["encoder"]["labels_used_for_encoder_fit"])
            self.assertFalse(br["encoder"]["identities_used_for_encoder_fit"])
            self.assertIn("ce", br["metrics"]["test"])
            self.assertIn("accuracy", br["metrics"]["test"])
            self.assertIn("macro_f1_present_classes",
                          br["metrics"]["test"])
            self.assertIn("class_coverage_fraction",
                          br["metrics"]["test"])
            self.assertIsNotNone(br["U_Q"])
            self.assertEqual(br["readout"]["primary_arch"], "linear")
        deltas = res["deltas"]
        R_X = res["losses_R_Q"]["X"]
        R_th = res["losses_R_Q"]["theta"]
        R_R = res["losses_R_Q"]["R"]
        R_j = res["losses_R_Q"]["joint"]
        self.assertAlmostEqual(deltas["Delta_Q_R_vs_X"], R_X - R_R)
        self.assertAlmostEqual(deltas["Delta_Q_theta_given_R"],
                               R_R - R_j)
        self.assertAlmostEqual(deltas["Delta_Q_R_given_theta"],
                               R_th - R_j)
        self.assertAlmostEqual(deltas["Delta_Q_best"],
                               min(R_th, R_R) - R_j)
        self.assertAlmostEqual(deltas["joint_increment_over_best_single"],
                               min(R_th, R_R) - R_j)
        self.assertTrue(res["labels_isolated_from_encoders"])
        # common support exclusion: drop theta item on one train instance
        tr0 = task["splits"]["train"]["instance_ids"][0]
        bi2 = {k: dict(v) for k, v in branch_items.items()}
        bi2["theta"].pop(tr0)
        res2 = EV.evaluate_pairing_protocol(
            task, bi2, target_kind="classification",
            class_names=task["classes"], labels_by_id=task[
                "label_by_instance_id"], branch_specs=branch_specs,
            readout_config=ro_cfg, encoder_config={"max_epochs": 1},
            device="cpu", seed=0)
        self.assertNotIn(tr0, res2["branches"]["X"]["instance_ids"]["train"])
        self.assertNotIn(tr0, res2["branches"]["joint"]["instance_ids"]["train"])
        self.assertEqual(
            res2["branches"]["X"]["instance_ids"],
            res2["branches"]["joint"]["instance_ids"])
        # identity protocol evaluation uses identity splits and labels
        ident = EV.build_identity_protocol(
            recs, held_out_subject="S3", per_action=True,
            val_fraction=0.25, seed=0, min_recordings_per_split=1)
        items_id = {}
        rng2 = np.random.RandomState(1)
        for r in recs:
            subj = 0 if r["subject"] == "S1" else 1
            items_id[r["instance_id"]] = np.array(
                [float(subj) + 0.05 * rng2.randn(),
                 float(subj) * 0.3 + 0.05 * rng2.randn()])
        ev_id = EV.evaluate_branch_on_protocol(
            ident, items_id, target_kind="classification",
            class_names=ident["classes"],
            labels_by_id=ident["label_by_instance_id"],
            branch_spec={"template": "LowDimEncoder"},
            readout_config=ro_cfg, encoder_config={"max_epochs": 1},
            device="cpu", seed=0)
        self.assertTrue(ev_id["evaluated"])
        self.assertEqual(ev_id["target"], "S")
        self.assertFalse(ev_id["labels_used_for_encoder_fit"])

    def test_regression_readout_interface(self):
        recs = self._records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        rng = np.random.RandomState(3)
        items = {}
        labels = {}
        for r in recs:
            tgt = 1.0 + (0.5 if r["subject"] == "S1" else
                         (-0.5 if r["subject"] == "S2" else 0.0)) + \
                0.05 * rng.randn()
            items[r["instance_id"]] = np.array(
                [tgt + 0.02 * rng.randn(), float(rng.randn())])
            labels[r["instance_id"]] = float(tgt)
        ro_cfg = {"steps": 5, "lr": 0.05, "eval_every": 5,
                  "nonlinear_readout": False}
        ev = EV.evaluate_branch_on_protocol(
            task, items, target_kind="regression", labels_by_id=labels,
            branch_spec={"template": "LowDimEncoder"},
            readout_config=ro_cfg, encoder_config={"max_epochs": 1},
            device="cpu", seed=0)
        self.assertTrue(ev["evaluated"])
        m = ev["metrics"]["test"]
        for k in ("mse", "mae", "r2"):
            self.assertIn(k, m)
        self.assertIsNotNone(m["mse"])
        self.assertIsNotNone(m["mae"])
        self.assertIsNotNone(m["r2"])
        self.assertIsNotNone(ev["U_Q"])
        self.assertFalse(ev["labels_used_for_encoder_fit"])
        # constant target -> R2 undefined recorded explicitly
        labels_const = {k: 2.0 for k in labels}
        ev2 = EV.evaluate_branch_on_protocol(
            task, items, target_kind="regression",
            labels_by_id=labels_const,
            branch_spec={"template": "LowDimEncoder"},
            readout_config=ro_cfg, encoder_config={"max_epochs": 1},
            device="cpu", seed=0)
        self.assertIsNone(ev2["metrics"]["test"]["r2"])
        self.assertEqual(ev2["metrics"]["test"]["r2_status"],
                         "constant_target_undefined_r2")

    def test_subterm_branches_and_joint_common_support(self):
        recs = self._records()
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        rng = np.random.RandomState(4)
        base = {r["instance_id"]: np.array([rng.randn(), rng.randn()])
                for r in recs}
        bi = {b: dict(base) for b in ("X", "theta", "R", "joint")}
        bi["theta_mean"] = dict(base)
        bi["theta_std"] = dict(base)
        specs = {b: {"template": "LowDimEncoder"}
                 for b in bi}
        res = EV.evaluate_pairing_protocol(
            task, bi, target_kind="classification",
            class_names=task["classes"],
            labels_by_id=task["label_by_instance_id"],
            branch_specs=specs, readout_config={
                "steps": 4, "eval_every": 4, "nonlinear_readout": False},
            encoder_config={"max_epochs": 1},
            subterm_branch_names=["theta_mean", "theta_std"],
            native_recovery={"status": "passed", "max_abs_error": 1e-9},
            device="cpu", seed=0)
        self.assertIn("theta_mean", res["factor_subterms"])
        self.assertIn("theta_std", res["factor_subterms"])
        self.assertEqual(res["native_recovery"]["status"], "passed")
        self.assertTrue(res["factor_subterms"]["theta_mean"]["evaluated"])


class TestProtocolAuditFixes(unittest.TestCase):
    def test_external_common_ids_cannot_leak_across_splits(self):
        recs = []
        for subj in ("S1", "S2", "S3"):
            for act, lab in (("walk", 0), ("run", 1)):
                for rep in range(4):
                    recs.append({
                        "instance_id": f"{subj}_{act}_{rep}",
                        "subject": subj, "class_name": act, "label": lab,
                        "recording_id": f"{subj}_{act}_rec{rep}",
                        "split_group": f"{subj}_{act}_rec{rep}",
                    })
        task = EV.build_task_loso_protocol(
            recs, held_out_subject="S3", val_fraction=0.25, seed=0)
        rng = np.random.RandomState(0)
        items = {r["instance_id"]:
                 np.array([rng.randn(), rng.randn()])
                 for r in recs}
        test_id = task["splits"]["test"]["instance_ids"][0]
        bad_common = {
            "train": task["splits"]["train"]["instance_ids"] + [test_id],
            "val": task["splits"]["val"]["instance_ids"],
            "test": task["splits"]["test"]["instance_ids"],
        }
        with self.assertRaises(ValueError):
            EV.evaluate_branch_on_protocol(
                task, items, target_kind="classification",
                class_names=task["classes"],
                labels_by_id=task["label_by_instance_id"],
                common_ids_by_side=bad_common,
                branch_spec={"template": "LowDimEncoder"},
                readout_config={"steps": 2, "eval_every": 2,
                                "nonlinear_readout": False},
                encoder_config={"max_epochs": 1}, device="cpu", seed=0)
        # unknown/duplicate ids are also rejected, and valid subsets accepted
        dup_common = {k: list(v) for k, v in bad_common.items()}
        dup_common["train"] = task["splits"]["train"]["instance_ids"][:2] * 2
        with self.assertRaises(ValueError):
            EV.evaluate_branch_on_protocol(
                task, items, target_kind="classification",
                class_names=task["classes"],
                labels_by_id=task["label_by_instance_id"],
                common_ids_by_side=dup_common,
                branch_spec={"template": "LowDimEncoder"},
                readout_config={"steps": 2, "eval_every": 2,
                                "nonlinear_readout": False},
                encoder_config={"max_epochs": 1}, device="cpu", seed=0)
        good_common = {side: list(task["splits"][side]["instance_ids"])
                       for side in ("train", "val", "test")}
        res = EV.evaluate_branch_on_protocol(
            task, items, target_kind="classification",
            class_names=task["classes"],
            labels_by_id=task["label_by_instance_id"],
            common_ids_by_side=good_common,
            branch_spec={"template": "LowDimEncoder"},
            readout_config={"steps": 2, "eval_every": 2,
                            "nonlinear_readout": False},
            encoder_config={"max_epochs": 1}, device="cpu", seed=0)
        self.assertTrue(res["evaluated"])

    def test_t5_registry_does_not_claim_complete_active_support(self):
        spec = S2.PAIRING_SPECS["T5"]
        joined = " ".join(str(spec.get(k, "")) for k in
                          ("valid_condition", "support_rule",
                           "denominator_rule"))
        self.assertNotIn("complete active", joined)
        self.assertNotIn("1e-8", joined)
        self.assertIn("valid active", joined)

    def test_expansion_units_are_coord_squared(self):
        ctx = _simple_field(T=4, H=3, W=3)
        self.assertEqual(ctx.load_expansion().unit, "coord_u^2")
        self.assertEqual(ctx.contact_expansion().unit, "coord_u^2")
        self.assertEqual(
            S1.STAGE1_OBJECT_REGISTRY["spatial.load_expansion"]["unit"],
            "coord_unit^2")
        self.assertEqual(
            S1.STAGE1_OBJECT_REGISTRY["spatial.contact_expansion"]["unit"],
            "coord_unit^2")

    def test_task_protocol_rejects_split_spec_leakage(self):
        instances = [
            {"instance_id": "S1_walk_0", "subject": "S1",
             "class_name": "walk", "recording_id": "S1_rec0",
             "split_group": "S1_rec0"},
            {"instance_id": "S1_run_0", "subject": "S1",
             "class_name": "run", "recording_id": "S1_rec1",
             "split_group": "S1_rec1"},
            {"instance_id": "S2_walk_0", "subject": "S2",
             "class_name": "walk", "recording_id": "S2_rec0",
             "split_group": "S2_rec0"},
            {"instance_id": "S2_run_0", "subject": "S2",
             "class_name": "run", "recording_id": "S2_rec1",
             "split_group": "S2_rec1"},
            {"instance_id": "S3_walk_0", "subject": "S3",
             "class_name": "walk", "recording_id": "S3_rec0",
             "split_group": "S3_rec0"},
        ]
        base_spec = {
            "task_id": "synthetic",
            "split_hash": "hash",
            "instances": instances,
            "folds": [{
                "fold": 0,
                "held_out_identity": {"type": "subject", "subject": "S3"},
                "train_indices": [0, 2],
                "val_indices": [1, 3],
                "test_indices": [4],
            }],
        }
        prot = EV.build_task_protocol_from_split_spec(
            base_spec, fold=0, class_names=["walk", "run"])
        self.assertTrue(prot["protocol_isolation"][
            "test_subject_excluded_from_train_val"])
        # Leaking held-out subject into source train must raise.
        leak = copy.deepcopy(base_spec)
        leak["folds"][0]["train_indices"] = [0, 2, 4]
        leak["folds"][0]["test_indices"] = []
        with self.assertRaises(ValueError):
            EV.build_task_protocol_from_split_spec(
                leak, fold=0, class_names=["walk", "run"])
        # Overlapping split sides must raise.
        overlap = copy.deepcopy(base_spec)
        overlap["folds"][0]["val_indices"] = [1, 2, 3]
        with self.assertRaises(ValueError):
            EV.build_task_protocol_from_split_spec(
                overlap, fold=0, class_names=["walk", "run"])


if __name__ == "__main__":
    unittest.main()
