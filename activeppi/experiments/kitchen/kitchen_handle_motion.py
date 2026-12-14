"""Guard motions using the shared initial project geometry and encoder feedback."""
import numpy as np
import pinocchio as pin

from activeppi.files import save
from activeppi.robot.surface_motion import SurfaceBench


class HandleBench(SurfaceBench):
    def __init__(self, setup, obstacles):
        self.obstacle_names = [box['name'] for box in obstacles]
        self.low = np.array([box['low'] for box in obstacles])
        self.high = np.array([box['high'] for box in obstacles])
        self.allowed_probe = None
        super().__init__(setup=setup, guard_scan=True)

    def check_path(self, path):
        guard = self.scan_guard
        state = self._full_encoders()
        for arm in path:
            state[self.arm] = arm
            pin.framesForwardKinematics(guard.model, guard.data, state)
            for j,name in enumerate(guard.names):
                if name == 'world':
                    continue
                pose = guard.data.oMf[guard.frames[j]]
                mid = pose.rotation @ guard.centers[j] + pose.translation
                extent = np.abs(pose.rotation) @ guard.half_sizes[j]
                overlaps = np.all(mid-extent-.004 < self.high,axis=1) & np.all(mid+extent+.004 > self.low,axis=1)
                for obstacle in np.flatnonzero(overlaps):
                    label = self.obstacle_names[obstacle]
                    if label==self.allowed_probe and name in ('left_inner_finger','right_inner_finger'):
                        continue
                    raise ValueError(f'Initial-scene clearance: {name} / {label}')

    def forward_tip(self):
        cloud = np.vstack(self._finger_clouds())
        face = cloud[cloud[:,1] >= cloud[:,1].max()-.003]
        return np.median(face,axis=0)


def probe_target(bench, run, fit, target):
    if 'bounds_base_m' not in fit or fit.get('visual_baseline_m',0) < .085:
        return {'status':'rejected','reason':'visual observations do not constrain a safe probe approach'}
    low, high = np.asarray(fit['bounds_base_m'])
    midpoint = (low + high)/2
    if np.linalg.norm(midpoint-target)>.075 or high[1]-low[1]>.065:
        return {'status':'rejected','reason':'surface estimate too broad for short horizontal approach'}
    # Tool +Z toward the door; tool +X stays horizontal.
    rotation = np.array([[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]])
    station = np.array([midpoint[0],low[1]-.27,midpoint[2]])
    route = []
    trace = []
    baseline = None
    bench.allowed_probe = fit.get('prior_prim')
    try:
        q = bench.solve(station,rotation,bench._encoders())
        bench.travel(q)
        route.append(q)
        offset = bench.forward_tip() - bench._wrist_pose(bench._encoders())[:3,3]
        start = np.array([midpoint[0],low[1]-.025,midpoint[2]]) - offset
        q = bench.solve(start,rotation,q)
        bench.travel(q)
        route.append(q)
        raw = []
        for _ in range(5):
            bench._advance(q,16)
            raw.append(bench.wrench())
        baseline = np.median(raw,axis=0)
        for distance in np.arange(.002,min(float(high[1]-low[1])+.031,.064),.002):
            next_q = bench.solve(start+[0.,distance,0.],rotation,q)
            bench.scan_guard.check_segment(bench._full_encoders(),next_q)
            bench.check_path(np.linspace(q,next_q,6))
            bench._advance(next_q,35)
            q = next_q
            route.append(q)
            reading = bench.wrench()
            current = bench._encoders()
            delta = bench._wrist_pose(current)[:3,:3] @ (reading-baseline)[:3]
            tip = bench.forward_tip()
            trace.append({'arm_q_rad':current.tolist(),'estimated_forward_fingertip_m':tip.tolist(),
                          'wrist_wrench_local_N_Nm':reading.tolist(),
                          'baseline_subtracted_force_base_N':delta.tolist()})
            if abs(delta[1])>=1.5 or np.linalg.norm(delta)>=3:
                result = {'status':'detected_force_change','estimated_fingertip_m':tip.tolist(),
                          'force_base_N':delta.tolist(),
                          'qualification':'possible first contact; fingertip envelope, not a unique surface point'}
                break
        else:
            result = {'status':'no_threshold_crossing'}
    except ValueError as exc:
        result = {'status':'rejected','reason':str(exc)}
    finally:
        for waypoint in reversed(route):
            bench._advance(waypoint,40)
        bench.allowed_probe = None
    save(run/'probe-trace.json', {'baseline_wrench': None if baseline is None else baseline.tolist(),
                                  'trace':trace, 'result':result})
    return result
