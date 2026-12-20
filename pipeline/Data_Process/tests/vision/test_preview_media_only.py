"""BVH preview writes only media; frame evidence is returned to the review owner."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from Data_Process.vision.mocap_camera_alignment import cli
from Data_Process.vision.mocap_camera_alignment.sync import SyncMarks
from Data_Process.tests.vision.test_bvh_motion import native_bvh
from Data_Process.tests.vision.test_calibration import payload as calibration_payload


class MediaOnlyPreviewTests(unittest.TestCase):
    def test_actual_renderers_write_exactly_static_image_and_dynamic_video(self):
        # Exercise the complete CLI with real BVH reconstruction, camera projection,
        # RGB lookup and OpenCV writers; neither renderer nor its debug writer is mocked.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            date,session='20260810','S9991'
            recording=root/f'1_Data/{date}/S99/rec{date}_120000_fixture_S999_1'
            for camera in range(1,5):
                images=recording/str(camera)
                images.mkdir(parents=True)
                for timestamp in ('120000.000','120000.010'):
                    self.assertTrue(cv2.imwrite(str(images/f'{timestamp}.jpg'),
                        np.full((120,160,3),70,np.uint8)))
            bvh=root/f'1_Data/{date}/mocap_ori_bvh/{session}/{session}_Skeleton0.bvh'
            bvh.parent.mkdir(parents=True)
            bvh.write_text(native_bvh())
            trc=root/f'1_Data/{date}/mocap_ori_trc/{session}.trc'
            trc.parent.mkdir(parents=True)
            trc.write_text('source inventory only; BVH previews do not parse session TRC')
            sync=root/f'AlignReviews_csv/{session}.csv'
            sync.parent.mkdir(parents=True)
            with sync.open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=['标记','视觉帧','视觉时间(s)','动捕帧','偏移量(s)','cam1_路径'])
                writer.writeheader()
                for tag,frame,time in (('start',1,0.),('end',2,.01)):
                    writer.writerow({'标记':tag,'视觉帧':frame,'视觉时间(s)':time,
                        '动捕帧':frame-1,'偏移量(s)':0,'cam1_路径':str(recording/'1')})
            parameters=calibration_payload()
            parameters.update(date=date,image_size_px=[160,120])
            for camera in parameters['cameras'].values():
                camera.update(K=[[120,0,80],[0,120,60],[0,0,1]],D=[0]*5,
                    R=np.eye(3).tolist(),t=[0,0,100])
            parameters['mocap_raw_to_checkerboard_world'].update(R=np.eye(3).tolist(),t=[0,0,0])
            calibration=root/f'3_Result/processed/fitted/{date}/{date}.json'
            calibration.parent.mkdir(parents=True)
            calibration.write_text(json.dumps(parameters))
            run=root/'3_Result/processed/media'
            result=cli.main([session,'validation','--project-root',str(root),'--run-dir',str(run),
                '--calibration-json',str(calibration),'--media-only','--frame-count','2',
                '--mocap-time-shift','0'])
            self.assertEqual(len(result),1)
            static,video=Path(result[0]['static_output']),Path(result[0]['dynamic_output'])
            self.assertEqual({p for p in run.rglob('*') if p.is_file()},{static,video})
            self.assertEqual(static.parent.name,'static')
            self.assertEqual(video.parent.name,'dynamic')
            self.assertEqual(static.parent.parent.name,'from_bvh')
            image=cv2.imread(str(static))
            self.assertIsNotNone(image)
            self.assertEqual(image.shape,(960,1280,3))
            # Red projected joints demonstrate that the PNG contains rendered BVH,
            # rather than only background RGB or camera header text.
            self.assertGreater(np.count_nonzero((image[:,:,2]>180)&
                (image[:,:,1]<100)&(image[:,:,0]<100)),0)
            capture=cv2.VideoCapture(str(video))
            decoded=0
            try:
                while True:
                    ok,frame=capture.read()
                    if not ok:
                        break
                    self.assertEqual(frame.shape,image.shape)
                    decoded+=1
            finally:
                capture.release()
            self.assertEqual(decoded,2)
            self.assertEqual(len(result[0]['frame_pairs']),decoded)

    def test_media_only_returns_frame_evidence_without_auxiliary_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sync = SyncMarks('S9991','20260810',.2,10,14,1.,1.4,0,0)
            source = SimpleNamespace(session_id='S9991',skeleton_id='0')
            args = argparse.Namespace(run_dir=root,visual_frame=10,frame_count=2,
                stride=1,fps=10,mocap_time_shift=.4,media_only=True)
            static = root/'static/frame.png'
            video = root/'dynamic/video.mp4'
            with patch.object(cli,'load_session_context',return_value=(sync,SimpleNamespace(frame_time=.01),root)), \
                    patch.object(cli,'save_spatial_calibration') as calibration, \
                    patch.object(cli,'_write_manifest') as manifest, \
                    patch.object(cli,'write_training_data') as training, \
                    patch.object(cli,'render_static_frame',return_value=static) as render_static, \
                    patch.object(cli,'render_dynamic_video',return_value=video) as render_dynamic:
                result = cli.run_validation(root,args,source,'20260810',None,SimpleNamespace(cameras={}))
            calibration.assert_not_called();manifest.assert_not_called();training.assert_not_called()
            self.assertEqual(render_static.call_args.kwargs,{'write_debug':False})
            self.assertEqual(result['static_output'],str(static))
            self.assertEqual(result['dynamic_output'],str(video))
            self.assertEqual(len(result['frame_pairs']),2)
            self.assertEqual(result['frame_pairs'],render_dynamic.call_args.args[6])
            self.assertAlmostEqual(result['frame_pairs'][0][1],120.)
            self.assertEqual(list(root.iterdir()),[])

    def test_media_only_rejects_non_preview_purposes_before_source_or_output(self):
        for purpose in ('train-data','diagnostics','camera-diagnostics'):
            with self.subTest(purpose=purpose), patch.object(cli,'resolve_target_sources') as sources, \
                    patch.object(cli,'resolve_run_dir') as output, \
                    self.assertRaisesRegex(ValueError,'only valid for validation'):
                cli.main(['S9991',purpose,'--run-dir','unused','--media-only'])
            sources.assert_not_called();output.assert_not_called()

    def test_cli_returns_preview_evidence_to_caller(self):
        source = SimpleNamespace(session_id='S9991',date='20260810')
        evidence = {'session':'S9991','date':'20260810','frame_pairs':[(1,1.,0.)]}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(cli,'resolve_target_sources',return_value=[source]), \
                    patch.object(cli,'load_selection',return_value=None), \
                    patch.object(cli,'load_fixed_spatial_transform'), \
                    patch.object(cli,'load_fixed_alignment_cameras'), \
                    patch.object(cli,'run_validation',return_value=evidence) as render:
                result=cli.main(['S9991','validation','--project-root',directory,
                    '--run-dir','3_Result/processed/preview','--media-only'])
            self.assertEqual(result,[evidence])
            self.assertTrue(render.call_args.args[1].media_only)
