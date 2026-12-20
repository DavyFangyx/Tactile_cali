"""Mask ranking and provenance checks for automatic alignment defaults."""
import unittest
from unittest.mock import patch
import numpy as np

import Data_Process.vision.alignment_auto as auto
import Data_Process.vision.alignment_review as review
import Data_Process.pipeline.runner as runner
from Data_Process.tests.vision import test_alignment_dates as fixtures


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.mask=np.zeros((100,100),np.uint8); self.mask[10:90,40:60]=255
        self.xy=np.array([[50,15],[50,50],[50,85]],float)
        self.edges=[(0,1),(1,2)]

    def score(self,xy,depth=None):
        return auto.score_pose(xy,np.ones(3) if depth is None else depth,self.mask,(.4,.1,.6,.9),self.edges)['score']

    def test_inside_bones_outscore_shifted_and_out_of_frame(self):
        self.assertGreater(self.score(self.xy),self.score(self.xy+[20,0]))
        self.assertGreater(self.score(self.xy+[20,0]),self.score(self.xy+[200,0]))
        self.assertEqual(self.score(self.xy+[200,0]),0)

    def test_negative_depth_and_invalid_geometry_do_not_win(self):
        self.assertEqual(self.score(self.xy,[-1,1,1]),0)
        self.assertEqual(self.score(self.xy*np.nan),0)

    def test_camera_balance_and_tie_warnings(self):
        rows=[{'camera':cam,'sample_index':i,'score':.9 if cam==1 else .1}
              for cam in range(1,5) for i in range(20 if cam==1 else 2)]
        result=auto.rank_candidates({'a':rows,'b':rows})
        self.assertAlmostEqual(result['score'],.3)
        self.assertIn('small_candidate_margin',result['warnings'])
        self.assertIn('weak_absolute_overlap',result['warnings'])


class AutoBindingTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.DateReviewTests(); self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.preview()
        self.root=self.fixture.root; self.evidence=self.fixture.evidence
        self.manifest=self.evidence/'REVIEW_MANIFEST.json'
        self.choice='20260808=fresh_camera_current_current_t0p4,20260810=fresh_camera_current_body0_r180_t0p4'
        self.payload={'schema':auto.SCHEMA,'status':'AUTO_SELECTED','choice':self.choice,
                      'review_manifest':str(self.manifest),'review_sha256':review.file_sha256(self.manifest),
                      'assets':{str(self.manifest):review.file_sha256(self.manifest)},'dates':{d:{'candidate':v} for d,v in (x.split('=') for x in self.choice.split(','))}}
        review.write_new(self.evidence/'AUTO_SELECTION.json',self.payload)
        self.sources=patch.object(review,'resolve_session_source',side_effect=lambda root,session:
                                 next(s for s in self.fixture.sources if s.session_id==session))
        self.sources.start(); self.addCleanup(self.sources.stop)

    def test_missing_choice_uses_automatic_default_and_records_provenance(self):
        run=self.root/'3_Result/processed/run'
        args=runner.build_parser().parse_args(['S14051+S14052+S12052','alignment',
             '--run-dir',str(run),'--alignment-review',str(self.evidence)])
        runner.validate_args(args)
        runner.configure_alignment(args,self.root,run,self.fixture.sources)
        selected=review.load_selection(self.root,run,required=True)
        self.assertEqual(selected['choice'],self.choice)
        self.assertIn('automatic default',selected['confirmation'])
        self.assertTrue(selected['automatic_selection_assets'])
        path=self.evidence/'AUTO_SELECTION.json'
        path.write_text(path.read_text()+' ')
        with self.assertRaises(ValueError): review.load_selection(self.root,run,required=True)

    def test_explicit_override_ignores_automatic_default_but_cannot_rebind_existing_run(self):
        explicit='20260808=fresh_camera_current_body0_r180_t0p4,20260810=fresh_camera_current_current_t0p4'
        run=self.root/'3_Result/processed/run'
        selected=review.bind_selection(self.root,run,self.evidence,explicit,[s.session_id for s in self.fixture.sources])
        self.assertEqual(selected['choice'],explicit)
        self.assertNotIn('automatic_selection_assets',selected)
        with self.assertRaisesRegex(ValueError,'another alignment'):
            review.bind_selection(self.root,run,self.evidence,None,[s.session_id for s in self.fixture.sources])

    def test_no_auto_report_requires_explicit_choice(self):
        (self.evidence/'AUTO_SELECTION.json').unlink()
        with self.assertRaises(FileNotFoundError): auto.default_choice(self.root,self.evidence)


if __name__=='__main__': unittest.main()
