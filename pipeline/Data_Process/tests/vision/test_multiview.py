"""Physical stereo fixtures for the camera-order regression, not stored-date lookups."""
import unittest
import cv2
import numpy as np
from Data_Process.vision.calibration.multiview import corner_variants, reorder_pose, select_order
from Data_Process.vision.calibration.world_candidates import Intrinsics, checkerboard_object_points


class MultiViewOrderTests(unittest.TestCase):
    def setUp(self):
        self.intr = Intrinsics(np.array([[1100.,0,800],[0,1100.,620],[0,0,1.]]), np.zeros(5))
        self.ra = cv2.Rodrigues(np.array([.1,.2,-.1]))[0]
        self.ta = np.array([-15.,-10.,200.])
        self.rb = cv2.Rodrigues(np.array([.15,-.25,.08]))[0]
        self.tb = np.array([50.,-12.,180.])
        obj = checkerboard_object_points()
        self.pairs = []
        for k in range(6):
            r = cv2.Rodrigues(np.array([.06*k,-.04*k,.08*k]))[0]
            points = obj @ r.T + np.array([8*k,-4*k,3*k])
            project = lambda R,t: cv2.projectPoints(points,cv2.Rodrigues(R)[0],t,self.intr.matrix,self.intr.distortion)[0].reshape(-1,2)
            self.pairs.append((project(self.ra,self.ta),corner_variants(project(self.rb,self.tb))[k%4]))

    def test_recovers_each_camera_relative_order_despite_per_capture_detection_flips(self):
        for order in ('identity','r180','flip_rows','flip_cols'):
            bad = reorder_pose(self.rb,self.tb,order)
            chosen, metrics = select_order(self.pairs,(self.ra,self.ta),bad,self.intr,self.intr)
            self.assertEqual(chosen,order)
            self.assertLess(metrics['scores'][chosen]['median_epipolar_px'],1e-5)
            self.assertEqual(metrics['scores'][chosen]['min_positive_depth_fraction'],1.)
            self.assertTrue(metrics['leave_one_out_order_stable'])

    def test_common_world_change_preserves_relative_camera_order(self):
        # Changing the anchored world gauge must not introduce another fourfold enumeration.
        a=reorder_pose(self.ra,self.ta,'flip_cols')
        b=reorder_pose(self.rb,self.tb,'flip_cols')
        chosen,_=select_order(self.pairs,a,b,self.intr,self.intr)
        self.assertEqual(chosen,'identity')

    def test_insufficient_or_static_observations_fail_closed(self):
        for pairs in (self.pairs[:2],[self.pairs[0]]*6):
            with self.assertRaises(ValueError):
                select_order(pairs,(self.ra,self.ta),(self.rb,self.tb),self.intr,self.intr)

    def test_nonrigid_camera_model_cannot_be_patched_by_an_order(self):
        wrong_r=cv2.Rodrigues(np.array([.8,.5,.2]))[0]@self.rb
        with self.assertRaises(ValueError):
            select_order(self.pairs,(self.ra,self.ta),(wrong_r,self.tb),self.intr,self.intr)
