"""Sensor-only motion primitives for an empty simulated UR5e workcell."""
import json
import math
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from activeppi.robot.local_workcell import CupBench
from ur5e_workcell.specs import PACKAGE_ROOT


class SurfaceBench(CupBench):
    scan_guard = None

    def __init__(self, objects=(), *, setup=None, guard_scan=False):
        super().__init__(objects,setup=setup,load_table_prior=False)
        self.home=self._encoders()
        self.camera_mount=self.mount @ np.array(self.camera_config['camera2']['matrix'])
        asset=PACKAGE_ROOT.parent/'data_generation/assets/planning/geometry.json'
        if guard_scan:
            from activeppi.robot.scan_motion_guard import ScanMotionGuard
            self.scan_guard = ScanMotionGuard(self.model, self.arm, asset)
        self._advance(self.home,180,gripper=200)
        # Only the robot's finger calibration is used to map encoder angles to the lowest tip.
        vertices=json.loads(asset.read_text())['robot_vertices']
        self.tip_geometry={name:np.array(vertices[name]) for name in ('left_inner_finger','right_inner_finger')}
        self._full_encoders()
        self.bounds=(self.model.lowerPositionLimit[self.arm]+.001,self.model.upperPositionLimit[self.arm]-.001)
        if self.scan_guard is not None:
            self.bounds = (self.scan_guard.lower[self.arm] + self.scan_guard.joint_margin_rad,
                           self.scan_guard.upper[self.arm] - self.scan_guard.joint_margin_rad)

    def _full_encoders(self):
        if not hasattr(self, 'joint_ids'):
            self.joint_ids = np.array([self._env.robot.get_dof_index(name) for name in self.model.names[1:]])
            self.q_ids = np.array([self.model.joints[i].idx_q for i in range(1,self.model.njoints)])
        q=pin.neutral(self.model)
        q[self.q_ids]=self._env.robot.get_joint_positions(joint_indices=self.joint_ids)
        return q

    def _finger_clouds(self):
        q = self._full_encoders()
        pin.framesForwardKinematics(self.model,self.data,q)
        cloud=[]
        for name,v in self.tip_geometry.items():
            pose=self.data.oMf[self.model.getFrameId(name)]
            cloud.append(v@pose.rotation.T+pose.translation)
        return cloud

    def tip(self):
        xyz=np.vstack(self._finger_clouds())
        return xyz[xyz[:,2].argmin()].copy()

    def wrench(self):
        return self._env.robot.get_measured_joint_forces(np.array([self.wrench_row]))[0].copy()

    def solve(self,xyz,rot,start):
        def residual(q):
            m=self._wrist_pose(q)
            return np.r_[5*(m[:3,3]-xyz),Rotation.from_matrix(rot.T@m[:3,:3]).as_rotvec()]
        fit=least_squares(residual,np.clip(start,*self.bounds),bounds=self.bounds,max_nfev=65)
        if np.linalg.norm(fit.fun)>.004:
            raise ValueError('Requested Cartesian pose is outside the reachable IK branch')
        return fit.x

    def travel(self,q):
        state = self._full_encoders() if self.scan_guard is not None else None
        start = state[self.arm] if state is not None else self._encoders()
        delta=q-start
        n=max(4,int(np.ceil(max(abs(delta))/.008)))
        if self.scan_guard is not None:
            self.scan_guard.check_segment(state, q)
            # The cubic interpolation peaks at 1.5 times its average speed.
            velocity = .8 * self.scan_guard.velocity
            n = max(n, 1 + int(np.ceil(np.max(1.5*np.abs(delta)/velocity)/(6*self._env.dt))))
        path=start+((u:=np.linspace(0,1,n))**2*(3-2*u))[:,None]*delta
        if any(self._wrist_pose(s)[2,3]<.085 for s in path):
            raise ValueError('Free-space wrist path below approach clearance')
        self.check_path(path)
        for v in path:self._advance(v,6)
        for _ in range(8):
            self._advance(q,65)
            if max(abs(self._encoders()-q))<=.025:return
        raise ValueError(f'Arm tracking error rad {np.round(self._encoders()-q,3)}')

    def check_path(self,path):
        """Optional workspace clearance check before committing any motion."""

    def check_load(self,delta):
        """Optional off-axis load check during guarded descent."""

    def reset_view(self):
        self.travel(self.home)

    def view(self,x,y,z,direction,*,camera_ray=None,avoid_self=False,from_current=False):
        if not from_current:
            self.reset_view()
        goal = self._view_goal(x,y,z,direction,camera_ray,avoid_self,from_current)
        route = 'direct' if from_current else 'via_home'
        if goal is None and from_current:
            # Retry from home only when planning could not find a direct path.
            if avoid_self and not self.scan_self_mask.elevated_path(self._encoders(),self.home):
                raise ValueError('No clear direct path or return path to the scan home pose')
            self.reset_view()
            goal = self._view_goal(x,y,z,direction,camera_ray,avoid_self,from_current)
            route = 'via_home'
        if goal is None:
            raise ValueError('Camera direction unreachable; try a different azimuth or elevation')
        self.travel(goal)
        return route

    def _view_goal(self,x,y,z,direction,camera_ray,avoid_self,from_current):
        f=np.array(direction,dtype=float);f/=np.linalg.norm(f)
        ref=np.array([1.,0,0]) if abs(f[0])<.90 else np.array([0.,1,0])
        right=ref-f*(ref@f);right/=np.linalg.norm(right)
        down=np.cross(f,right)
        start=self._encoders()
        scan_state = self._full_encoders() if self.scan_guard is not None else None
        # For a scan aim the center of the unobstructed image region, including
        # when IK requires rotating the wrist around the requested direction.
        correction=np.eye(3)
        if camera_ray is not None:
            ray=np.array(camera_ray,dtype=float)
            ray/=np.linalg.norm(ray)
            axis=np.cross(ray,[0.,0.,1.])
            length=np.linalg.norm(axis)
            if length>1e-10:
                correction=Rotation.from_rotvec(axis/length*np.arctan2(length,ray[2])).as_matrix()
        twists=[0,90,-90,180]
        seeds=[start]
        if avoid_self:
            from activeppi.robot.wrist_self_mask import WristSelfMask
            if not hasattr(self,'scan_self_mask'):
                self.scan_self_mask=WristSelfMask(self.camera_config['camera2']['intrinsics_K'])
            twists.extend([45,-45,135,-135])
            # A different elbow solution can clear the same line of sight while
            # keeping the optical center fixed. Only try it when needed.
            alternate=start.copy()
            alternate[1]+=start[2]
            alternate[2]=-start[2]
            alternate[3]+=start[2]
            seeds.append(alternate)
            other=start.copy()
            other[0]-=np.pi
            other[1]=-np.pi-start[1]
            other[2]=-start[2]
            seeds.append(other)
        best=None
        for seed in seeds:
            for twist in twists:
                a=np.deg2rad(twist)
                r=right*np.cos(a)+down*np.sin(a)
                R=np.column_stack([r,np.cross(f,r),f]) @ correction @ self.camera_mount[:3,:3].T
                wrist=np.array([x,y,z])-R@self.camera_mount[:3,3]
                try:q=self.solve(wrist,R,seed)
                except ValueError:continue
                score=np.linalg.norm(q-start)
                if avoid_self:
                    if (from_current or seed is not start) and not self.scan_self_mask.elevated_path(start,q):
                        continue
                    T=self._wrist_pose(q)@self.camera_mount
                    mask=self.scan_self_mask.mask(q,T)
                    score+=40*np.mean(mask[12:285,12:628]>0)+100*float(mask[148,320]>0)
                if (avoid_self or from_current) and any(
                        self._wrist_pose(v)[2,3]<.085 for v in np.linspace(start,q,32)):
                    continue
                if best is not None and score >= best[0]:
                    continue
                if scan_state is not None:
                    try:
                        self.scan_guard.check_segment(scan_state, q)
                    except ValueError:
                        continue
                best=score,q
            if best is not None and best[0]<100:
                break
        return best[1] if best is not None else None

    def panorama(self,az,el,*,camera_ray=None,avoid_self=False,center=(0,.44,.34),from_current=False):
        a,e=np.deg2rad([az,el])
        return self.view(*center,[np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],
                         camera_ray=camera_ray,avoid_self=avoid_self,from_current=from_current)

    def surface_view(self,x,y,tilt):
        a=np.deg2rad(tilt)
        # Keep the selected target near frame centre for a nominal work envelope.
        self.view(x-.36*np.sin(a),y,.245,[np.sin(a),0,-np.cos(a)])

    def press(self,x,y,*,stop_z=-.237,record_footprint=False):
        self.reset_view()
        R=np.diag([1.,-1.,-1.])
        q=self.solve(np.array([x,y,.24]),R,self._encoders())
        self.travel(q)
        shift=self.tip()-self._wrist_pose(self._encoders())[:3,3]
        origin=np.array([x,y,.045])-shift
        q=self.solve(origin,R,self._encoders())
        self.travel(q)
        free=[]
        for _ in range(6):
            self._advance(q,25)
            free.append(self.wrench())
        baseline=np.median(free,axis=0)
        trace=[]; route=[q]; contact=None
        try:
            for distance in np.arange(.003,.282,.003):
                q=self.solve(origin-[0,0,distance],R,q)
                self.check_path([q])
                self._advance(q,42)
                route.append(q)
                clouds=self._finger_clouds()
                xyz=np.vstack(clouds);tip=xyz[xyz[:,2].argmin()].copy()
                raw=self.wrench()
                self.check_load(raw-baseline)
                normal=float(abs((raw-baseline)[2]))
                trace.append({'tip_xyz':tip.tolist(),'q':self._encoders().tolist(),'wrench':raw.tolist(),'delta_axial_N':normal})
                if record_footprint:
                    # Calibrated low points of BOTH fingers. The lowest finger may hang outside an edge.
                    import cv2
                    near=np.vstack([v[v[:,2]<=v[:,2].min()+.0015,:2] for v in clouds])
                    trace[-1]['footprint_xy']=cv2.convexHull(near.astype('float32')).reshape(-1,2).tolist()
                if normal>=2.2:
                    self._advance(q,24)
                    confirm=float(abs((self.wrench()-baseline)[2]))
                    if confirm>=2.2:
                        contact={'xyz':tip.tolist(),'delta_axial_N':normal,'confirm_N':confirm,
                                 'previous_tip_z':trace[-2]['tip_xyz'][2] if len(trace)>1 else None}
                        break
                if tip[2]<=stop_z:break
        finally:
            for v in route[::-1]:self._advance(v,12)
            self._advance(route[0],50)
            self.reset_view()
        return {'requested_xy_m':[x,y],'free_wrench':baseline.tolist(),'contact':contact,'trace':trace}
