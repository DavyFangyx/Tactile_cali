"""Date grouping, staged review, and same-day parameter sharing contracts."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import Data_Process.vision.alignment_review as review
from Data_Process.vision.alignment_dates import candidate_for_choice, group_sources, public_plan
import Data_Process.pipeline.runner as runner
from Data_Process.common.sources import SessionSource
from Data_Process.tests.vision.test_calibration import payload as calibration_payload


class DateReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root/'3_Result/processed/review'
        self.evidence = self.out.with_name(self.out.name + '_evidence')
        self.parameters = self.root/'3_Result/processed/fitted/world'
        self.sources = []
        for session, group, date in [('S14051','S14','20260810'),('S14052','S14','20260810'),('S12052','S12','20260808')]:
            paths = [self.root/f'{session}{suffix}' for suffix in ('.csv','.bvh','.trc')]
            for p in paths:
                p.write_text(session)
            self.sources.append(SessionSource(session,group,date,paths[0],self.root/session,'0',paths[1],paths[2]))
        for date in ('20260808','20260810'):
            value = calibration_payload();value['date'] = date
            review.write_new(self.parameters/date/f'{date}.json',value)

    def args(self, step):
        return ['S14051+S14052+S12052','--project-root',str(self.root),'--review-dir',str(self.out),'--step',step]

    def fake_overlay(self, argv, kind):
        session = argv[0]
        directory = Path(argv[argv.index('--run-dir')+1])/'mocap_camera_alignment'/session/f'from_{kind}'
        directory.mkdir(parents=True)
        video = directory/'dynamic/video.mp4';video.parent.mkdir()
        writer = cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),10,(16,16))
        self.assertTrue(writer.isOpened())
        writer.write(np.zeros((16,16,3),np.uint8));writer.release()
        static = directory/'static/frame.png';static.parent.mkdir()
        self.assertTrue(cv2.imwrite(str(static),np.zeros((16,16,3),np.uint8)))
        source = next(s for s in self.sources if s.session_id == session)
        self.assertIn('--media-only',argv)
        return [{'session':session,'date':source.date,'static_output':str(static),
                 'dynamic_output':str(video),'frame_pairs':[(1,1.,.1)]}]

    def preview(self, options=None):
        with patch.object(review,'resolve_target_sources',return_value=self.sources), \
                patch('Data_Process.vision.mocap_camera_alignment.cli.main',side_effect=lambda argv:self.fake_overlay(argv,'bvh')) as bvh, \
                patch('Data_Process.vision.mocap_camera_alignment.marker_cli.main',side_effect=lambda argv:self.fake_overlay(argv,'marker')) as marker, \
                patch('Data_Process.vision.calibration.raw_review.build_raw_profiles') as fit:
            review.main(self.args('preview')+['--calibration-candidate',f'fresh={self.parameters}',
                '--frame-count','1'] + (options if options is not None else ['--directions','current','body0_r180']))
        fit.assert_not_called()
        return bvh,marker

    def test_group_by_capture_date_not_session_or_group(self):
        groups=group_sources(self.sources)
        self.assertEqual(list(groups),['20260808','20260810'])
        self.assertEqual(public_plan(groups)['20260810']['sessions'],['S14051','S14052'])
        self.assertEqual(groups['20260810']['representative'],'S14051')
        changed=group_sources(self.sources,['20260810=S14052'])
        self.assertEqual(changed['20260810']['representative'],'S14052')
        with self.assertRaisesRegex(ValueError,'not a target session'):
            group_sources(self.sources,['20260810=S12052'])

    def test_fit_only_calls_unique_dates_and_does_not_preview(self):
        with patch.object(review,'resolve_target_sources',return_value=self.sources), \
                patch('Data_Process.vision.calibration.raw_review.build_raw_profiles',return_value={'fresh':self.parameters}) as fit, \
                patch.object(review,'render_date_candidates') as render:
            review.main(self.args('fit'))
        self.assertEqual(fit.call_args.args[2],['20260808','20260810'])
        fit.assert_called_once();render.assert_not_called()
        self.assertEqual(review.read(self.out/'DATE_PLAN.json')['status'],'AWAITING_FIT_REVIEW')
        self.assertFalse((self.out/'REVIEW_MANIFEST.json').exists())

    def test_preview_once_per_date_and_different_date_choices_share_same_day_parameters(self):
        bvh,marker=self.preview()
        self.assertEqual(bvh.call_count,4)  # two dates x two hypotheses, NOT three sessions x two
        marker.assert_not_called()
        self.assertEqual({c.args[0][0] for c in bvh.call_args_list},{'S12052','S14051'})
        parent=review.read(self.evidence/'REVIEW_MANIFEST.json')
        self.assertEqual(set(parent['date_reviews']),{'20260808','20260810'})
        child=review.read(self.evidence/'20260810/REVIEW_MANIFEST.json')
        self.assertEqual(child['sessions'],['S14051','S14052'])
        self.assertEqual(child['preview_sessions'],['S14051'])
        choice='20260808=fresh_camera_current_current_t0p4,20260810=fresh_camera_current_body0_r180_t0p4'
        selected=candidate_for_choice(parent,choice)
        self.assertEqual(set(selected['calibration_paths']),{'20260808','20260810'})
        run=self.root/'3_Result/processed/run'
        with patch.object(review,'resolve_session_source',side_effect=lambda root,session:next(s for s in self.sources if s.session_id==session)):
            result=review.bind_selection(self.root,run,self.evidence,choice,[s.session_id for s in self.sources])
            self.assertEqual(len(result['calibration_hashes']),2)
            self.assertEqual(len(result['sources']),3)
            self.assertEqual(len(list((run/'alignment_calibration').glob('*/*.json'))),2)
            args=runner.build_parser().parse_args(['S14051+S14052+S12052','alignment'])
            runner.configure_alignment(args,self.root,run,self.sources)
            self.assertEqual(args.mocap_time_shift,.4)
            self.assertEqual(review.load_selection(self.root,run,required=True),result)
        first=review.read(run/'alignment_calibration/20260808/20260808.json')
        second=review.read(run/'alignment_calibration/20260810/20260810.json')
        self.assertNotEqual(first['mocap_raw_to_checkerboard_world'],second['mocap_raw_to_checkerboard_world'])

    def test_multi_date_choice_must_cover_each_date_once(self):
        self.preview();parent=review.read(self.evidence/'REVIEW_MANIFEST.json')
        for choice in ('fresh_camera_current_current_t0p4','20260808=fresh_camera_current_current_t0p4',
                       '20260808=x,20260808=y','20260808=x,20260810=y,20260811=z'):
            with self.subTest(choice=choice),self.assertRaises(ValueError):
                candidate_for_choice(parent,choice)
        child=review.read(self.evidence/'20260810/REVIEW_MANIFEST.json')
        child['sources'][0]['date']='20260808'
        path=self.evidence/'20260810/REVIEW_MANIFEST.json'
        path.write_text(__import__('json').dumps(child))
        parent['date_reviews']['20260810']['sha256']=review.file_sha256(path)
        with self.assertRaisesRegex(ValueError,'Wrong date'):
            candidate_for_choice(parent,'20260808=fresh_camera_current_current_t0p4,20260810=fresh_camera_current_current_t0p4')

    def test_preview_never_silently_fits_missing_parameters(self):
        with patch.object(review,'resolve_target_sources',return_value=self.sources), \
                patch('Data_Process.vision.calibration.raw_review.build_raw_profiles') as fit, self.assertRaisesRegex(ValueError,'no implicit fitting'):
            review.main(self.args('preview'))
        fit.assert_not_called()

    def test_default_four_candidates_write_only_two_bvh_media_each(self):
        bvh,marker=self.preview([])
        self.assertEqual(bvh.call_count,8)  # two dates x four Body_0 directions
        marker.assert_not_called()
        media=list(p for p in self.out.rglob('*') if p.is_file())
        self.assertEqual(len(media),16)
        self.assertEqual({p.suffix for p in media},{'.png','.mp4'})
        for date in ('20260808','20260810'):
            day=review.read(self.evidence/date/'REVIEW_MANIFEST.json')
            self.assertEqual(len(day['candidates']),4)
            for candidate in day['candidates'].values():
                preview=candidate['previews'][0]
                self.assertIn(str(Path(preview['static_output'])),candidate['assets'])
                self.assertIn(str(Path(preview['dynamic_output'])),candidate['assets'])
                self.assertEqual(len(candidate['videos']),1)
            # The unchanged baseline reuses raw-fit JSON; only three transformed files.
            self.assertEqual(len(list((self.evidence/date/'parameters').rglob('*.json'))),3)

    def test_time_candidates_share_one_spatial_parameter_file(self):
        self.preview(['--directions','current','body0_r180','--time-shifts','.4','.5'])
        day=review.read(self.evidence/'20260810/REVIEW_MANIFEST.json')
        self.assertEqual(len(day['candidates']),4)
        roots={c['calibration_root'] for c in day['candidates'].values() if c['direction']=='body0_r180'}
        self.assertEqual(len(roots),1)
        self.assertEqual(len(list((self.evidence/'20260810/parameters').rglob('*.json'))),1)

    def test_static_media_tamper_prevents_binding(self):
        self.preview()
        child=review.read(self.evidence/'20260810/REVIEW_MANIFEST.json')
        candidate=child['candidates']['fresh_camera_current_current_t0p4']
        Path(candidate['previews'][0]['static_output']).write_bytes(b'changed')
        choice='20260808=fresh_camera_current_current_t0p4,20260810=fresh_camera_current_current_t0p4'
        with patch.object(review,'resolve_session_source',side_effect=lambda root,session:next(s for s in self.sources if s.session_id==session)):
            with self.assertRaisesRegex(ValueError,'evidence changed'):
                review.bind_selection(self.root,self.root/'3_Result/processed/run',self.evidence,choice,[s.session_id for s in self.sources])

    def test_alignment_stage_never_calls_mask_or_repair(self):
        args=runner.build_parser().parse_args(['S14051','alignment','--mocap-time-shift','.4'])
        with patch.object(runner,'bvh_main') as bvh,patch.object(runner,'marker_main') as marker, \
                patch.object(runner,'human_main') as human,patch.object(runner,'removal_main') as removal:
            runner.invoke_stage('alignment','S14051',self.root,self.out,args)
        bvh.assert_called_once();marker.assert_called_once();human.assert_not_called();removal.assert_not_called()
        self.assertEqual(bvh.call_args.args[0][1],'validation')

    def test_old_raw_fit_without_multiview_verification_is_rejected_before_render(self):
        review.write_new(self.parameters.parent/'RAW_FIT_MANIFEST.json',
                         {'status':'COMPLETE_REQUIRES_HUMAN_REVIEW','inputs':[]})
        with patch.object(review,'resolve_target_sources',return_value=self.sources), \
                patch.object(review,'render_date_candidates') as render, \
                self.assertRaisesRegex(ValueError,'lacks independent multi-view'):
            review.main(self.args('preview')+['--calibration-candidate',f'fresh={self.parameters}'])
        render.assert_not_called()
        self.assertFalse(self.out.exists())
