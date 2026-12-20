from __future__ import annotations

import unittest

from Data_Process.vision.mocap_camera_alignment.spatial_transform import (
    BODY0_MARKER_IDS,
    MARKER_TARGET_IDS_BY_SOURCE_BY_DATE,
    marker_layout_name_for_date,
    marker_target_ids_for_date,
)


class DateSpecificBody0MappingTest(unittest.TestCase):
    def test_verified_08xx_mappings(self) -> None:
        expected = {
            "20260804": (10, 11, 9, 8, 7, 4, 1, 2, 6, 0, 5, 3),
            "20260807": (3, 4, 0, 1, 5, 11, 8, 6, 2, 9, 7, 10),
            "20260808": (10, 9, 11, 8, 2, 0, 1, 7, 5, 4, 6, 3),
            "20260810": (11, 9, 5, 8, 0, 3, 4, 6, 1, 2, 10, 7),
        }
        for date, mapping in expected.items():
            with self.subTest(date=date):
                self.assertEqual(marker_target_ids_for_date(date), mapping)
                self.assertEqual(set(mapping), set(BODY0_MARKER_IDS))
                self.assertEqual(
                    marker_layout_name_for_date(date),
                    f"flipped180_{date}_marker_id_permuted",
                )

    def test_all_configured_mappings_are_permutations(self) -> None:
        for date, mapping in MARKER_TARGET_IDS_BY_SOURCE_BY_DATE.items():
            with self.subTest(date=date):
                self.assertEqual(len(mapping), len(BODY0_MARKER_IDS))
                self.assertEqual(set(mapping), set(BODY0_MARKER_IDS))

    def test_unknown_date_remains_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "No validated Body_0 marker mapping"):
            marker_target_ids_for_date("20990101")


if __name__ == "__main__":
    unittest.main()
