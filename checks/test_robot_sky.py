"""Independent synthetic camera rig for the public scan adapter contract."""
import socket
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from activeppi.files import load, save
from activeppi.lighting.robot_sky import IncompleteHemisphere, survey
from activeppi.paths import DEFAULT_WORKCELL


class TestCameraRig:
    """Yaw/pitch camera on a vertical slide, with an occluded lower parking position."""
    name = 'synthetic-three-axis'
    camera = 'inspection_rgb'
    K = np.array([[44,0,49],[0,47,36],[0,0,1.]])
    roi = (4,4,94,68)
    center_bounds = ((.1,-.2,.2),(.1,-.2,.6))
    origin_tolerance_m = .002

    def capture(self,run,batch,commands):
        for key,cmd in commands.items():
            f = run/'observations'/key
            f.mkdir(parents=True)
            yaw,pitch = np.radians([cmd['azimuth'],cmd['elevation']])
            enc = np.array([yaw,pitch,cmd['center_base_m'][2]])
            h = np.array([np.cos(enc[0]),np.sin(enc[0]),0])
            right = np.array([np.sin(enc[0]),-np.cos(enc[0]),0])
            forward = np.cos(enc[1])*h+[0,0,np.sin(enc[1])]
            T = np.eye(4)
            T[:3,:3] = np.column_stack([right,np.cross(forward,right),forward])
            T[:3,3] = [.1,-.2,enc[2]]
            y,x = np.indices((73,99))
            rays = np.stack([x,y,np.ones_like(x)],axis=-1)@np.linalg.inv(self.K).T@T[:3,:3].T
            rays /= np.linalg.norm(rays,axis=-1,keepdims=True)
            rgb = np.uint8(115+25*rays)
            Image.fromarray(rgb).save(f/(self.camera+'.png'))
            save(f/'sensors.json',dict(encoders=enc.tolist(),base_from_camera={self.camera:T.tolist()}))

    def occlusion(self,folder,sensors,transform):
        mask = np.zeros((73,99),np.uint8)
        if sensors['encoders'][2] < .45:
            # Views below the horizon blocked at the first scan height.
            if sensors['encoders'][1] < .4:
                mask[:] = 255
        return mask


class RobotSkyChecks(unittest.TestCase):
    def test_full_sphere_recovers_from_blind_center_without_network(self):
        with TemporaryDirectory() as temp, patch('activeppi.lighting.hemisphere_map.WIDTH',128), patch('activeppi.lighting.hemisphere_map.HEIGHT',32), \
             patch.object(socket.socket,'connect',side_effect=AssertionError('unexpected network')), \
             patch('subprocess.Popen',side_effect=AssertionError('unexpected external process')):
            run = Path(temp)
            rig = TestCameraRig()
            result = survey(run,rig,full=True)
            self.assertEqual(result['center_index'],1)
            self.assertGreater(result['attempts'][0]['missing_grid_cells'],0)
            self.assertEqual(result['angular']['solid_angle_fraction'],1)
            self.assertTrue(result['angular']['nadir_observed'])
            self.assertTrue(result['angular']['zenith_observed'])
            self.assertTrue(all(k.startswith('r1-') for k in result['views']))
            self.assertTrue(np.asarray(Image.open(run/'wrist-survey/environment-mask.png')).all())
            raw = np.asarray(Image.open(run/'wrist-survey/full-sphere.png'))
            self.assertGreater(raw[0,:,2].mean()-float(raw[-1,:,2].mean()),40)
            with patch.object(rig,'capture',side_effect=AssertionError('unexpected new exposure')):
                self.assertEqual(survey(run,rig,full=True),result)

    def test_unreachable_and_wrong_origin_do_not_complete(self):
        with TemporaryDirectory() as temp, patch('activeppi.lighting.hemisphere_map.WIDTH',64), patch('activeppi.lighting.hemisphere_map.HEIGHT',16):
            run = Path(temp)
            rig = TestCameraRig()
            rig.center_bounds = ((.1,-.2,.2),(.1,-.2,.2))
            def reject(run,batch,commands):
                first,*rest = commands
                rig.__class__.capture(rig,run,batch,{first:commands[first]})
                f=run/'observations'/first/'sensors.json'
                reading=load(f)
                reading['base_from_camera'][rig.camera][2][3]+=.2
                save(f,reading)
                for key in rest:
                    f=run/'observations'/key
                    f.mkdir(parents=True)
                    save(f/'motion-error.json','unreachable')
            rig.capture = reject
            with self.assertRaises(IncompleteHemisphere):
                survey(run,rig)
            data = load(run/'wrist-survey/survey.json')
            self.assertFalse(data['angular']['complete'])
            self.assertTrue(data['motion_failures'])
            self.assertTrue(data['angular']['rejected_origins'])
            self.assertEqual(data['views'],{})
            self.assertFalse(np.asarray(Image.open(run/'wrist-survey/environment-mask.png')).any())

    def test_ur5e_scan_pass_uses_one_render_session(self):
        from activeppi.robot.ur5e_sky_adapter import KitchenUR5e

        adapter = KitchenUR5e.__new__(KitchenUR5e)
        commands = {f'view-{i}': {'type': 'look', 'azimuth': i} for i in range(12)}
        run = Path('/unused')
        with patch('activeppi.robot.ur5e_sky_adapter.invoke_renderer') as render:
            adapter.capture(run,'pass',commands)

        render.assert_called_once()
        output, folder, views = render.call_args.args
        self.assertEqual((output, folder), (run, run/'wrist-survey/pass'))
        self.assertEqual(list(views), list(commands))
        self.assertTrue(all(view['from_current'] for view in views.values()))
        self.assertTrue(all('from_current' not in command for command in commands.values()))

    def test_source_review_reads_the_adapter_camera_channel(self):
        from activeppi.lighting.wrist_light_survey import identify_sources

        with TemporaryDirectory() as temp:
            run = Path(temp)
            view = run / 'observations' / 'view-1'
            view.mkdir(parents=True)
            Image.new('RGB', (99, 73), 'white').save(view / 'inspection_rgb.png')
            source = {'id': 'source-01', 'evidence': [{'view': 'view-1', 'patch_uv': [40, 30]}]}
            model = Mock()
            verdict = {'kind': 'lamp', 'evidence': 'test fixture'}
            model.structured_vision.return_value = (verdict, {}, 0.)

            tags = identify_sources(run, [source], model, camera='inspection_rgb')

            self.assertEqual(tags, {'source-01': verdict})
            model.structured_vision.assert_called_once()
            detail = run / 'wrist-survey' / 'identifications' / 'source-01' / 'view-1-crop.png'
            with Image.open(detail) as image:
                self.assertEqual(image.size, (99, 73))

    @unittest.skipUnless(DEFAULT_WORKCELL.is_dir(), 'requires the sibling sim_check workcell')
    def test_scan_goes_via_home_only_when_direct_planning_fails(self):
        with patch.object(sys, 'path', [str(DEFAULT_WORKCELL), *sys.path]):
            from activeppi.robot.surface_motion import SurfaceBench

        q = np.zeros(6)
        for goals, clear_return, expected_route, expected_resets in [
                ([q], True, 'direct', 0),
                ([None, q], True, 'via_home', 1),
                ([None], False, None, 0)]:
            with self.subTest(route=expected_route, clear_return=clear_return):
                bench = SurfaceBench.__new__(SurfaceBench)
                bench._view_goal = Mock(side_effect=goals)
                bench._encoders = Mock(return_value=q + 1)
                bench.home = q
                bench.scan_self_mask = Mock()
                bench.scan_self_mask.elevated_path.return_value = clear_return
                bench.reset_view = Mock()
                bench.travel = Mock()
                if expected_route is None:
                    with self.assertRaisesRegex(ValueError, 'No clear direct path'):
                        bench.panorama(0, 30, from_current=True, avoid_self=True)
                    bench.travel.assert_not_called()
                else:
                    route = bench.panorama(0, 30, from_current=True, avoid_self=True)
                    self.assertEqual(route, expected_route)
                    bench.travel.assert_called_once_with(q)
                self.assertEqual(bench.reset_view.call_count, expected_resets)

    @unittest.skipUnless(DEFAULT_WORKCELL.is_dir(), 'requires the sibling sim_check robot assets')
    def test_scan_guard_rejects_self_collision_between_clear_poses_and_joint_limit(self):
        import pinocchio as pin
        from activeppi.robot.scan_motion_guard import ScanMotionGuard
        from activeppi.robot.wrist_self_mask import ARM_JOINTS

        assets = DEFAULT_WORKCELL/'data_generation/assets/planning'
        model = pin.buildModelFromUrdf(str(assets/'robot.urdf'))
        arm = [model.joints[model.getJointId(name)].idx_q for name in ARM_JOINTS]
        guard = ScanMotionGuard(model, arm, assets/'geometry.json')
        state = pin.neutral(model)
        fingers = {'finger_joint': 1, 'left_inner_knuckle_joint': -1, 'left_inner_finger_joint': 1,
                   'right_outer_knuckle_joint': -1, 'right_inner_knuckle_joint': -1,
                   'right_inner_finger_joint': 1}
        for name, sign in fingers.items():
            state[model.joints[model.getJointId(name)].idx_q] = sign*.549
        first = [1.49739, -2.00410, -1.82023, .62671, 2.93254, .14578]
        last = [-1.55998, -1.18725, 1.85115, 1.83997, 4.11389, 2.28149]
        for pose in (first, last):
            state[arm] = pose
            guard.check(state, planning=True)
        state[arm] = first
        with self.assertRaisesRegex(ValueError, 'self-clearance wrist_3_link / forearm_link'):
            guard.check_segment(state, last)
        state[arm[2]] = model.upperPositionLimit[arm[2]] - .005
        with self.assertRaisesRegex(ValueError, 'joint position limit: elbow_joint'):
            guard.check(state, planning=True)
        state[arm[2]] = model.upperPositionLimit[arm[2]] + .001
        with self.assertRaisesRegex(ValueError, 'joint position limit: elbow_joint'):
            guard.check(state)
