from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from Data_Process.vision.mocap_camera_alignment.bvh_motion import JOINT_ORDER, SKELETON_EDGES, load_bvh_motion


def native_bvh() -> str:
    children = {name: [] for name in JOINT_ORDER}
    for parent, child in SKELETON_EDGES:
        children[parent].append(child)

    def joint(name: str, depth: int = 0) -> str:
        offset = "2 3 4" if name == "Spine" else "1 0 0"
        channels = "6 Xposition Yposition Zposition Zrotation Xrotation Yrotation" if depth == 0 else "3 Zrotation Xrotation Yrotation"
        header = f"{'ROOT' if depth == 0 else 'JOINT'} {name}\n{{\nOFFSET {offset}\nCHANNELS {channels}\n"
        return header + "".join(joint(child, depth + 1) for child in children[name]) + "}\n"

    first = [10, 20, 30, 0, 0, 0] + [0] * (22 * 3)
    second = [20, 20, 30, 90, 0, 0] + [0] * (22 * 3)
    return "HIERARCHY\n" + joint("Hips") + "MOTION\nFrames: 2\nFrame Time: 0.01\n" + "\n".join(" ".join(map(str, row)) for row in (first, second)) + "\n"


class NativeBvhTest(unittest.TestCase):
    def load(self, text: str):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "S9991_Skeleton0.bvh"
            path.write_text(text)
            return load_bvh_motion(path)

    def test_native_offsets_parent_rotation_and_interpolation(self):
        motion = self.load(native_bvh())
        self.assertEqual(motion.joint_names, JOINT_ORDER)
        self.assertEqual(motion.frame_time, 0.01)
        np.testing.assert_allclose(motion.frame_positions(0)["Spine"], [13, 23, 34])
        np.testing.assert_allclose(motion.frame_positions(1)["Spine"], [18, 22, 34])
        np.testing.assert_allclose(motion.frame_positions_interpolated(0.5)["Spine"], [15.5, 22.5, 34])

    def test_rotation_follows_declared_channel_order(self):
        text = native_bvh().replace("20 20 30 90 0 0", "20 20 30 90 90 0")
        motion = self.load(text)
        np.testing.assert_allclose(motion.frame_positions(1)["Spine"], [25, 22, 33], atol=1e-10)

    def test_rejects_incomplete_or_nonfinite_motion(self):
        for text in (native_bvh().replace("Frames: 2", "Frames: 3"),
                     native_bvh().replace("JOINT Spine\n", "JOINT Unknown\n"),
                     native_bvh().replace("10 20 30", "nan 20 30")):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                self.load(text)
