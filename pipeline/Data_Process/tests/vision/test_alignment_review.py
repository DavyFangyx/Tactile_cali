"""Review selection must bind the actual preview inputs before GPU stages."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import Data_Process.vision.alignment_review as review
import Data_Process.pipeline.runner as runner
from Data_Process.common.sources import resolve_session_source
from Data_Process.vision.mocap_camera_alignment.spatial_transform import flipped180_marker_world_points
from Data_Process.tests.vision import test_publish_dataset as publisher_tests


class AlignmentReviewTests(unittest.TestCase):
    def setUp(self):
        self.fixture = publisher_tests.PublishDatasetTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root = self.fixture.root
        self.source = resolve_session_source(self.root, 'S13051')
        self.out = self.root/'3_Result/processed/review'
        cal = self.out/'accepted_current_t0/calibration/20260810/20260810.json'
        review.write_new(cal, self.fixture.parameters)
        # Test artifact stands in for already decoded preview media; real decoding is separately tested.
        video = self.out/'preview.mp4'
        video.write_bytes(b'unit fixture preview evidence')
        self.proof = self.out/'REVIEW_MANIFEST.json'
        review.write_new(self.proof, {'schema': review.SCHEMA, 'status': 'AWAITING_HUMAN_SELECTION',
            'sessions': ['S13051'], 'sources': [review.source_proof(self.source)],
            'candidates': {'accepted_current_t0': {'status': 'COMPLETE', 'calibration_root': str(cal.parents[1]),
                'mocap_time_shift': 0., 'assets': {str(p): review.file_sha256(p) for p in (cal,video)},
                'original_calibrations': {str(self.fixture.parameter_path): review.file_sha256(self.fixture.parameter_path)}}}})
        self.run = self.root/'3_Result/processed/new_run'

    def bind(self):
        return review.bind_selection(self.root,self.run,self.out,'accepted_current_t0',['S13051'])

    def test_select_cli_saves_parameters_without_rendering(self):
        with patch.object(review, 'prepare') as render:
            selected = review.main(['S13051', '--step', 'select', '--project-root', str(self.root),
                                    '--review-dir', str(self.out), '--run-dir', str(self.run),
                                    '--alignment-choice', 'accepted_current_t0'])
        render.assert_not_called()
        self.assertEqual(selected, review.load_selection(self.root, self.run, ['S13051'], required=True))
        self.assertTrue((self.run/'alignment_calibration/20260810/20260810.json').is_file())

    def test_prepare_cli_chains_fresh_fit_into_preview(self):
        out = self.root/'3_Result/processed/combined'
        with patch.object(review, 'prepare') as prepare:
            review.main(['S13051', '--step', 'prepare', '--project-root', str(self.root),
                         '--review-dir', str(out), '--frame-count', '24', '--stride', '4'])
        fit, preview = [call.args[0] for call in prepare.call_args_list]
        self.assertEqual((fit.step, preview.step), ('fit', 'preview'))
        self.assertEqual(fit.review_dir, str(out.with_name('combined_fit')))
        self.assertEqual(preview.calibration_candidate, [f'fresh={fit.review_dir}/fitting/world'])
        self.assertEqual((preview.frame_count, preview.stride), (24, 4))
        self.assertEqual(preview.camera_directions, ['current'])
        self.assertEqual(len(preview.directions), 4)

    def test_prepare_auto_selection_runs_only_after_successful_previews(self):
        out = self.root/'3_Result/processed/combined'
        argv = ['S13051', '--step', 'prepare', '--project-root', str(self.root),
                '--review-dir', str(out), '--auto-select', '--gpu-ids', '3']
        with patch.object(review, 'prepare', side_effect=[None, out]) as prepare, \
                patch('Data_Process.vision.alignment_auto.infer_selection') as infer:
            review.main(argv)
            self.assertEqual(prepare.call_count, 2)
            infer.assert_called_once_with(self.root, out.with_name('combined_evidence'),
                gpu_ids='3', sample_count=8, model_dir=None, checkpoint=None)
        with patch.object(review, 'prepare', side_effect=[None, ValueError('preview failed')]), \
                patch('Data_Process.vision.alignment_auto.infer_selection') as infer:
            with self.assertRaisesRegex(ValueError, 'preview failed'):
                review.main(argv)
            infer.assert_not_called()

    def test_prepare_does_not_preview_failed_fit_or_overwrite_evidence(self):
        out = self.root/'3_Result/processed/combined'
        argv = ['S13051', '--step', 'prepare', '--project-root', str(self.root), '--review-dir', str(out)]
        with patch.object(review, 'prepare', side_effect=ValueError('bad geometry')) as prepare:
            with self.assertRaisesRegex(ValueError, 'bad geometry'):
                review.main(argv)
            self.assertEqual(prepare.call_count, 1)
        out.with_name('combined_evidence').mkdir()
        with patch.object(review, 'prepare') as prepare:
            with self.assertRaises(FileExistsError):
                review.main(argv)
            prepare.assert_not_called()

    def test_planar_symmetries_are_proper_and_preserve_marker_grid(self):
        points = flipped180_marker_world_points()
        identity = dict(self.fixture.parameters)
        identity['mocap_raw_to_checkerboard_world'] = dict(identity['mocap_raw_to_checkerboard_world'],t=[0,0,0])
        for name in review.DIRECTIONS:
            value = review.direction_payload(identity,name)['mocap_raw_to_checkerboard_world']
            r,t = np.array(value['R']),np.array(value['t'])
            self.assertAlmostEqual(np.linalg.det(r),1)
            projected = points@r.T+t
            self.assertEqual({tuple(x) for x in projected},{tuple(x) for x in points})
        self.assertEqual(review.direction_payload(identity,'current'),identity)

    def test_camera_corner_hypothesis_is_proper_and_maps_board_grid(self):
        from Data_Process.vision.mocap_camera_alignment.calibration import checkerboard_object_points
        points = checkerboard_object_points().astype(float)
        base = self.fixture.parameters
        original = base['cameras']['cam1']
        original_points = points @ np.asarray(original['R']).T + original['t']
        for order in ('current', 'r180', 'flip_rows', 'flip_cols'):
            value = review.camera_direction_payload(base, order)['cameras']['cam1']
            r,t = np.asarray(value['R']), np.asarray(value['t'])
            self.assertAlmostEqual(np.linalg.det(r), 1)
            transformed = points @ r.T + t
            self.assertEqual({tuple(x) for x in transformed}, {tuple(x) for x in original_points})

    def test_per_camera_composition_preserves_selected_common_bridge(self):
        from types import SimpleNamespace
        manifest = review.read(self.proof)
        base = manifest['candidates']['accepted_current_t0']
        other_root = self.out/'camera_r180/calibration'
        changed = review.camera_direction_payload(self.fixture.parameters,'r180')
        changed_path = other_root/'20260810/20260810.json'
        review.write_new(changed_path,changed)
        manifest['candidates']['other'] = dict(base, calibration_root=str(other_root),
            assets={str(changed_path):review.file_sha256(changed_path)})
        self.proof.write_text(json.dumps(manifest))
        args=SimpleNamespace(compose_review=str(self.out),time_shifts=None,
            camera_choices=['cam1=accepted_current_t0','cam2=accepted_current_t0','cam3=other','cam4=accepted_current_t0'])
        profile=review.compose_profiles(self.root,self.root/'3_Result/processed/composed',
                                       ['20260810'],[self.source],args)['composed']
        result=review.read(profile/'20260810/20260810.json')
        self.assertEqual(result['cameras']['cam3'],changed['cameras']['cam3'])
        self.assertEqual(result['cameras']['cam1'],self.fixture.parameters['cameras']['cam1'])
        self.assertEqual(result['mocap_raw_to_checkerboard_world'],self.fixture.parameters['mocap_raw_to_checkerboard_world'])
        self.assertEqual(args.time_shifts,[0.])
        self.assertEqual(args.directions,['current'])
        altered=review.direction_payload(changed,'body0_r180')
        changed_path.write_text(json.dumps(altered))
        manifest['candidates']['other']['assets'][str(changed_path)] = review.file_sha256(changed_path)
        self.proof.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'common Body_0'):
            review.compose_profiles(self.root,self.root/'3_Result/processed/bad_compose',
                                    ['20260810'],[self.source],args)

    def test_unselected_all_stops_before_model_or_manifest(self):
        for stage in ('all','bvh','markers','masks','removal','validate'):
            with self.subTest(stage=stage), patch.object(runner,'preflight_sources', return_value=([self.source], {})), patch.object(runner,'invoke_stage') as invoke, self.assertRaisesRegex(ValueError,'Alignment review required'):
                runner.main(['S13051',stage,'--project-root',str(self.root),'--run-dir',str(self.run)])
            invoke.assert_not_called()
            self.assertFalse((self.run/'RUN_MANIFEST.json').exists())

    def test_selection_copies_exact_parameters_and_resolves_time(self):
        chosen=self.bind()
        self.assertEqual(review.read(Path(chosen['calibration_root'])/'20260810/20260810.json'),self.fixture.parameters)
        args=runner.build_parser().parse_args(['S13051','all','--project-root',str(self.root),'--run-dir',str(self.run)])
        runner.configure_alignment(args,self.root,self.run,[self.source])
        self.assertEqual(args.mocap_time_shift,0)
        self.assertEqual(args.calibration_root,chosen['calibration_root'])
        self.assertEqual(self.bind()['review_sha256'],chosen['review_sha256'])

    def test_conflicting_shift_rejected_before_binding(self):
        args=runner.build_parser().parse_args(['S13051','all','--alignment-review',str(self.out),
             '--alignment-choice','accepted_current_t0','--mocap-time-shift','0.4'])
        with self.assertRaisesRegex(ValueError,'conflicts'):
            runner.configure_alignment(args,self.root,self.run,[self.source])
        self.assertFalse(self.run.exists())

    def test_existing_outputs_cannot_be_relabelled_as_reviewed(self):
        self.run.mkdir();(self.run/'RUN_MANIFEST.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'existing outputs'): self.bind()

    def test_unknown_or_unreviewed_session_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unknown'):
            review.bind_selection(self.root,self.run,self.out,'wrong',['S13051'])
        with self.assertRaisesRegex(ValueError,'absent'):
            review.bind_selection(self.root,self.run,self.out,'accepted_current_t0',['S14051'])

    def test_source_change_rejected(self):
        self.bind();self.source.align_path.write_text('changed')
        with self.assertRaisesRegex(ValueError,'source changed'):
            review.load_selection(self.root,self.run,required=True)

    def test_preview_change_rejected(self):
        self.bind();(self.out/'preview.mp4').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'evidence changed'):
            review.load_selection(self.root,self.run,required=True)

    def test_parameter_change_rejected(self):
        chosen=self.bind();(Path(chosen['calibration_root'])/'20260810/20260810.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'evidence changed'):
            review.load_selection(self.root,self.run,required=True)

    def test_selection_shift_tamper_rejected(self):
        chosen=self.bind();chosen['mocap_time_shift']=.17
        (self.run/'alignment_selection.json').write_text(json.dumps(chosen))
        with self.assertRaisesRegex(ValueError,'differs'):
            review.load_selection(self.root,self.run,required=True)

    def test_incomplete_review_rejected(self):
        d=review.read(self.proof);d['status']='PREPARING';self.proof.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError,'not complete'): self.bind()

    def test_empty_or_invalid_video_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unreadable'):
            review.decode_video(self.out/'preview.mp4')
