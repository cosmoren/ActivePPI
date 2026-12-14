"""Render an isolated project lighting candidate or collect RGB from an untouched sensor workcell."""
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np
from PIL import Image

from activeppi.files import load, save
from activeppi.paths import ROOT, DEFAULT_WORKCELL


def invoke_renderer(run, folder, views, versions=None, *, allow_unreachable=False, sensor_root=None,
                    sensor_fixture=None, timeout_s=600):
    folder.mkdir(parents=True,exist_ok=True)
    job = {'out':str(run),'views':views,'mode':'sensor' if versions is None else 'project'}
    if sensor_fixture is not None:
        if versions is not None:
            raise ValueError('A sensor fixture can only be attached to the observation renderer')
        job['sensor_fixture'] = sensor_fixture
    if allow_unreachable:
        job['allow_unreachable'] = True
    if versions is not None:
        job['versions'] = versions
        source = sensor_root if sensor_root is not None else run
        if (source/'project-prior.json').is_file():
            job['table_transform'] = load(source/'project-prior.json')['table_transform']
        if (source/'wrist-survey').is_dir():
            poses = {}
            for view,cmd in views.items():
                if cmd['type'] in ('look','table'):
                    s = load(source/'observations'/view/'sensors.json')
                    poses[view] = {'arm_q_rad':s['arm_q_rad'],'finger_q_rad':s['finger_q_rad'],
                                   'wrist_pose':s['base_from_camera']['camera2']}
            job['project_encoder_views'] = poses
    save(folder/'job.json',job)
    with (folder/'render.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-m','activeppi.lighting.lighting_render',str(folder/'job.json')],
                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=timeout_s)


def overview_pose():
    eye = np.array([.32, .95, 1.88])
    front = np.array([0, .65, -.115]) - eye
    front /= np.linalg.norm(front)
    right = np.cross(front, [0, 1, 0])
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack([right, np.cross(front, right), front])
    transform[:3, 3] = eye
    return transform.tolist()


def render(bench, job):
    fixed_pose = bench.camera_config['camera3']['matrix']
    if job['mode'] == 'sensor':
        if job.get('versions'):
            raise ValueError('Sensor instance accepts observations only')
        candidates = {'observations': None}
    elif job['mode'] == 'project':
        from pxr import Gf
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        if 'table_transform' in job:
            from activeppi.table.table_geometry import apply_table_matrix
            apply_table_matrix(stage, job['table_transform'])
        candidates = job['versions']
    else:
        raise ValueError('Unknown capture mode')
    for view, command in job['views'].items():
        bench.camera_config['camera3']['matrix'] = fixed_pose
        motion_route = None
        replay = job.get('project_encoder_views', {}).get(view)
        if replay is not None:
            if job['mode'] != 'project' or command['type'] not in ('look','table'):
                raise ValueError('Encoder replay is only for matching a project wrist camera')
            q = np.asarray(replay['arm_q_rad'])
            robot = bench._env.robot
            robot.set_joint_positions(q, joint_indices=bench._env.indices)
            robot.set_joint_positions(np.array([replay['finger_q_rad']]), joint_indices=np.array([bench._env.finger]))
            bench._advance(q, 8)
            robot.set_joint_positions(q, joint_indices=bench._env.indices)
        elif command['type'] == 'overview':
            bench.reset_view()
            bench.camera_config['camera3']['matrix'] = overview_pose()
        elif command['type'] == 'look':
            try:
                from_current = command.get('from_current',False)
                route = bench.panorama(
                    command['azimuth'], command['elevation'], camera_ray=command.get('aim_ray'),
                    avoid_self=command.get('avoid_self','aim_ray' in command),
                    center=command.get('center_base_m',(0,.44,.34)), from_current=from_current)
                if from_current:
                    motion_route = route
            except ValueError as error:
                if job['mode'] != 'sensor' or not job.get('allow_unreachable'):
                    raise
                folder = Path(job['out']) / 'observations' / view
                folder.mkdir(parents=True, exist_ok=True)
                (folder/'motion-error.json').write_text(json.dumps(str(error)))
                continue
        elif command['type'] == 'table':
            bench.surface_view(command['x_cm']/100, command['y_cm']/100, command['tilt'])
        elif command['type'] == 'home':
            if len(job['views']) > 1:
                bench.reset_view()
        else:
            raise ValueError('Unknown viewpoint')
        for name, lights in candidates.items():
            if lights is not None:
                for lamp, v in lights.items():
                    prim = stage.GetPrimAtPath('/World/Workcell/Lighting/' + lamp)
                    assert prim
                    assert prim.GetAttribute('inputs:intensity').Set(v['intensity'])
                    assert prim.GetAttribute('inputs:color').Set(Gf.Vec3f(*v['color']))
            folder = Path(job['out'])/name/view
            folder.mkdir(parents=True, exist_ok=True)
            frames, poses, sensors = bench.sample(samples=32)
            if motion_route is not None:
                sensors['motion_route'] = motion_route
            if replay is not None and not np.allclose(poses['camera2'],replay['wrist_pose'],atol=1e-5):
                raise RuntimeError('Project wrist pose disagrees with recorded sensor calibration')
            for camera, rgb in frames.items():
                Image.fromarray(rgb).save(folder/(camera+'.png'))
            (folder/'sensors.json').write_text(json.dumps({**sensors, 'base_from_camera':{k:v.tolist() for k,v in poses.items()}}))
    bench.camera_config['camera3']['matrix'] = fixed_pose


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0, str(DEFAULT_WORKCELL))
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True, 'active_gpu':1, 'physics_gpu':1, 'multi_gpu':False})
    code = 1
    try:
        from activeppi.robot.surface_motion import SurfaceBench

        class ScanTraceBench(SurfaceBench):
            def __init__(self, *, setup):
                self.motion_time_s = []
                self.motion_arm_q_rad = []
                self.motion_joint_q_rad = []
                super().__init__(setup=setup, guard_scan=True)

            def _record_encoders(self):
                q = self._full_encoders()
                self.motion_time_s.append(self.elapsed_steps * self._env.dt)
                self.motion_arm_q_rad.append(q[self.arm])
                self.motion_joint_q_rad.append(q)

            def _check_measured_state(self):
                try:
                    self.scan_guard.check(self.motion_joint_q_rad[-1])
                except ValueError as error:
                    # This is an execution failure. Let it terminate the session
                    # instead of continuing with the next view from a bad state.
                    raise RuntimeError(f'Scan stopped at {self.motion_time_s[-1]:.3f} s: {error}') from error

            def _advance(self, target, count, gripper=None):
                if not self.motion_time_s:
                    self._record_encoders()
                if self.scan_guard is None:
                    super()._advance(target, count, gripper)
                    self._record_encoders()
                    return
                self._check_measured_state()
                for _ in range(count):
                    super()._advance(target, 1, gripper)
                    self._record_encoders()
                    self._check_measured_state()

        setup = None
        if 'sensor_fixture' in job:
            if job['mode'] != 'sensor' or job['sensor_fixture'] != 'mobile-aloha':
                raise ValueError('Unknown sensor fixture')
            from activeppi.robot.kitchen_fixture import setup_kitchen
            setup = setup_kitchen
        trace_scan = any(command.get('from_current') for command in job['views'].values())
        bench = ScanTraceBench(setup=setup) if trace_scan else SurfaceBench(setup=setup)
        try:
            render(bench, job)
        finally:
            if trace_scan:
                np.savez_compressed(Path(sys.argv[1]).parent/'scan-motion.npz',
                                    time_s=bench.motion_time_s, arm_q_rad=bench.motion_arm_q_rad,
                                    joint_q_rad=bench.motion_joint_q_rad)
        bench.close()
        code = 0
    except Exception:
        traceback.print_exc()
    finally:
        app.close(exit_code=code)


if __name__ == '__main__':
    main()
