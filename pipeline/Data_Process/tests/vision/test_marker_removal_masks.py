"""Focused tests for the offset marker-removal contract."""

from __future__ import annotations

from dataclasses import replace
import hashlib
from types import SimpleNamespace
import unittest

import numpy as np

from Data_Process.vision.marker_removal.cli import build_parser
from Data_Process.vision.marker_removal.config import DEFAULT_METHOD_ID, METHOD_1_ID, METHOD_IDS, get_method
from Data_Process.vision.marker_removal.masks import (
    LocalMarkerThresholds,
    build_repair_mask,
    local_bright_marker_mask,
    method_local_marker_thresholds,
    nearest_offset_bright_component_mask,
)


def local_config(method_id: str = METHOD_1_ID, **method_overrides):
    return SimpleNamespace(method=replace(get_method(method_id), **method_overrides), edge_distance_px=8)


def offset_fixtures():
    """Deterministic original-pixel fixtures, including dark/bright overlaps."""
    rng = np.random.default_rng(20261025)
    for index in range(64):
        image = rng.integers(0, 120, size=(81, 91, 3), dtype=np.uint8)
        image[30:33, 48:51] = 220
        image[45, 60] = 230
        human = np.zeros(image.shape[:2], dtype=np.uint8)
        human[4:-4, 5:-5] = 255
        human[20:24, 30:40] = 0
        if index % 13 == 0:
            human[:] = 0
        if index % 17 == 0:
            human = None
        depth = rng.uniform(-1, 3, size=7)
        yield dict(session="fixture", camera_id=1, visual_frame=index, mocap_frame=0.25,
                   image_path=None, image=image, image_shape=image.shape[:2],
                   marker_ids=tuple(range(7)),
                   marker_names=("HEAD", "FHEAD", "LSHOULDER", "RSHOULDER", "MARKER", "BHEAD", "FOOT"),
                   valid=(rng.random(7) > 0.2) & (depth > 0), camera_depth=depth,
                   projected=rng.uniform((-10, -10), (100, 90), size=(7, 2)), human_mask=human)


class MarkerRemovalMaskTests(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((31, 31, 3), dtype=np.uint8)
        self.human_limit = np.full((31, 31), 255, dtype=np.uint8)

    def test_original_offset_fixture_mask_digest_is_preserved(self):
        # Obtained from the unmodified 2_Code_preprocess implementation; all
        # 64 masks, statistics and marker rows were also compared directly.
        digest = hashlib.sha256()
        for fixture in offset_fixtures():
            mask, _stats, _rows = build_repair_mask(**fixture, config=local_config())
            digest.update(mask.tobytes())
        self.assertEqual(digest.hexdigest(),
                         "1fec8e6cb44232be29375506fafcb55ac6d1df9c57fec1863c709374a572e7fb")

    def test_method_presets_freeze_the_verified_parameters(self) -> None:
        method_1 = get_method(METHOD_1_ID)

        self.assertEqual(method_1.projection_radius_px, 5)
        self.assertEqual(method_1.offset_component_search_radius_px, 25)
        self.assertEqual(method_1.offset_component_expand_px, 5)
        self.assertEqual(method_1.local_bright_expand_px, 5)

    def test_seed_connected_halo_is_kept_when_it_touches_projection_core(self) -> None:
        self.image[15, 15] = (100, 100, 100)
        self.image[15, 16] = (70, 70, 70)

        mask = local_bright_marker_mask(self.image, self.human_limit, 15, 15, local_config())

        self.assertIsNotNone(mask)
        assert mask is not None
        self.assertGreater(mask[15, 15], 0)
        self.assertGreater(mask[15, 16], 0)

    def test_support_without_seed_is_not_kept(self) -> None:
        self.image[15, 15] = (80, 80, 80)

        mask = local_bright_marker_mask(self.image, self.human_limit, 15, 15, local_config())

        self.assertIsNone(mask)

    def test_cli_exposes_only_method_1_and_threads_source_and_shift(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["S5051", "remove", "--mocap-time-shift", "0.17",
                                  "--human-mask-source", "canonical"])
        self.assertEqual(args.method, DEFAULT_METHOD_ID)
        self.assertEqual(args.mocap_time_shift, 0.17)
        self.assertEqual(args.human_mask_source, "canonical")
        self.assertEqual(METHOD_IDS, (METHOD_1_ID,))
        with self.assertRaises(SystemExit):
            parser.parse_args(["S5051", "remove", "--method", "method_2_projection"])

    def test_distribution_derived_local_prior_is_fixed_by_method_contract(self) -> None:
        thresholds = method_local_marker_thresholds(get_method(METHOD_1_ID))

        self.assertEqual(thresholds, LocalMarkerThresholds(85, 95, 65, 75, 60))

    def test_method_1_selects_only_the_closest_single_offset_component(self) -> None:
        image = np.zeros((81, 81, 3), dtype=np.uint8)
        image[40, 50] = (220, 220, 220)
        image[40, 60] = (220, 220, 220)
        thresholds = LocalMarkerThresholds(200, 200, 180, 180, 40)
        config = local_config()

        selected, distance = nearest_offset_bright_component_mask(
            image,
            np.full((81, 81), 255, dtype=np.uint8),
            40,
            40,
            config,
            thresholds,
        )

        self.assertIsNotNone(selected)
        assert selected is not None
        self.assertEqual(int(selected[40, 50]), 255)
        self.assertEqual(int(selected[40, 60]), 0)
        self.assertEqual(distance, 10.0)

    def test_offset_component_never_crosses_the_human_mask_boundary(self) -> None:
        image = np.zeros((81, 81, 3), dtype=np.uint8)
        image[40, 50] = (220, 220, 220)
        thresholds = LocalMarkerThresholds(200, 200, 180, 180, 40)

        selected, distance = nearest_offset_bright_component_mask(
            image,
            np.zeros((81, 81), dtype=np.uint8),
            40,
            40,
            local_config(),
            thresholds,
        )

        self.assertIsNone(selected)
        self.assertTrue(np.isnan(distance))

    def test_final_repair_mask_stays_inside_the_human_mask_boundary(self) -> None:
        image = np.zeros((15, 15, 3), dtype=np.uint8)
        human_mask = np.zeros((15, 15), dtype=np.uint8)
        human_mask[4:11, 4:11] = 255

        repair_mask, _stats, _rows = build_repair_mask(
            session="S5051",
            camera_id=1,
            visual_frame=1,
            mocap_frame=1.0,
            image_path=None,  # The unit only verifies the generated mask.
            image=image,
            image_shape=image.shape[:2],
            marker_ids=(0,),
            marker_names=("MARKER",),
            valid=np.array([True]),
            camera_depth=np.array([1.0]),
            projected=np.array([[4.0, 7.0]]),
            human_mask=human_mask,
            config=local_config(),
        )

        self.assertGreater(int(np.count_nonzero(repair_mask)), 0)
        self.assertFalse(np.any(repair_mask[human_mask == 0]))



if __name__ == "__main__":
    unittest.main()
