"""Sensor and motion adapter for the local, isolated UR5e cup fixture."""
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ur5e_workcell.camera_response import camera_rgb
from ur5e_workcell.loader import WorkcellEnvironment
from ur5e_workcell.specs import PACKAGE_ROOT, read_config


class SensorWorkcell(WorkcellEnvironment):
    def observe(self):
        # SDK reset calls observe even when its return value is discarded.
        # Suppress the SDK's object-pose observation at the source.
        return None


class CupBench:
    def __init__(self, objects, *, setup=None, load_table_prior=True):
        self._env = SensorWorkcell(objects=objects, enable_calibrated_control=True)
        env = self._env
        # Camera initialization follows the SDK's first reset. Initialize the
        # arm controller for this episode after all three cameras are attached.
        if setup is None:
            env.reset()
        else:
            setup(env)
        self.model = pin.buildModelFromUrdf(str(PACKAGE_ROOT.parent / "data_generation/assets/planning/robot.urdf"))
        self.data = self.model.createData()
        self.arm = np.array([self.model.joints[self.model.getJointId(n)].idx_q for n in env.joint_names])
        self.wrist = self.model.getFrameId("wrist_3_link")
        self.mount = np.array(read_config("tool_frame.json")["T_wrist3_tool0"])
        self.table_z = read_config("table_placement_v1.json")["table"]["top_z_m"] if load_table_prior else None
        self.camera_config = read_config("cameras.json")
        self.wrench_row = env.robot._articulation_view.body_names.index("wrist_3_link")
        self.elapsed_steps = 0
        self._advance(None, 100)

    def close(self):
        self._env.close()

    def _advance(self, target, count, gripper=None):
        self._env.step(q_target_rad=target, gripper_command=gripper, physics_steps=count, return_observation=False)
        self.elapsed_steps += count

    def _encoders(self):
        env = self._env
        return env.robot.get_joint_positions(joint_indices=env.indices).copy()

    def _wrist_pose(self, q):
        full = pin.neutral(self.model)
        full[self.arm] = q
        pin.framesForwardKinematics(self.model, self.data, full)
        return self.data.oMf[self.wrist].homogeneous.copy()

    def sample(self, samples=12):
        env = self._env
        q = self._encoders()
        tool = self._wrist_pose(q) @ self.mount
        poses = {}
        for name, cam in env.cameras.items():
            cfg = self.camera_config[name]
            pose = np.array(cfg["matrix"])
            if cfg["reference_frame"] == "tool0":
                pose = tool @ pose
            poses[name] = pose
            cam.set_world_pose(pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True),
                               camera_axes="ros")
        for _ in range(samples):
            env.world.render()
        images = {}
        for name, cam in env.cameras.items():
            rgba = cam.get_rgba()
            if rgba.shape != (480, 640, 4):
                raise RuntimeError(f"No complete RGB frame for {name}")
            images[name] = camera_rgb(rgba[:, :, :3].astype(np.uint8), env._rgb_tables[name])
        wrench = env.robot.get_measured_joint_forces(np.array([self.wrench_row]))[0]
        finger = env.robot.get_joint_positions(joint_indices=np.array([env.finger]))[0]
        if not np.isfinite(np.r_[q, wrench, finger]).all():
            raise RuntimeError("Invalid encoder or wrist sensor reading")
        sensors = {"time_s": self.elapsed_steps * env.dt, "arm_q_rad": q.tolist(),
                   "finger_q_rad": float(finger), "wrist_wrench_local_N_Nm": wrench.tolist()}
        return images, poses, sensors

    def move_camera(self, aim, lateral_m, *, fore_aft_m=-.055, height_m=.42):
        """Point the wrist camera at a visually located target in the single-cup fixture."""
        if not (-.30 <= aim[0] <= .30 and .40 <= aim[1] <= .76):
            raise ValueError("Visual target outside the scan workspace")
        if not (-.14 <= lateral_m <= .14 and -.12 <= fore_aft_m <= .12 and .37 <= height_m <= .48):
            raise ValueError("Requested camera position outside the overhead scan envelope")
        origin = np.array([aim[0] + lateral_m, aim[1] + fore_aft_m, self.table_z + height_m])
        forward = aim - origin
        forward /= np.linalg.norm(forward)
        right = np.array([1., 0., 0.]) - forward * forward[0]
        right /= np.linalg.norm(right)
        camera_goal = np.eye(4)
        camera_goal[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
        camera_goal[:3, 3] = origin
        goal = camera_goal @ np.linalg.inv(self.mount @ np.array(self.camera_config["camera2"]["matrix"]))
        start = self._encoders()
        def residual(q):
            pose = self._wrist_pose(q)
            rotation = Rotation.from_matrix(goal[:3, :3].T @ pose[:3, :3])
            return np.r_[4 * (pose[:3, 3] - goal[:3, 3]), rotation.as_rotvec()]
        bounds = (self.model.lowerPositionLimit[self.arm], self.model.upperPositionLimit[self.arm])
        fit = least_squares(residual, start, bounds=bounds, max_nfev=90)
        delta = fit.x - start
        if np.linalg.norm(fit.fun) > .003 or np.max(abs(delta)) > 1.3:
            raise ValueError("View unreachable within the scan motion limits")
        steps = max(20, int(np.ceil(1.5 * max(abs(delta)) / (.45 * 5 * self._env.dt))))
        u = np.linspace(0, 1, steps + 1)[1:]
        path = start + (u * u * (3 - 2 * u))[:, None] * delta
        # This bounded free-space path is only for an isolated tabletop cup.
        if any(self._wrist_pose(q)[2, 3] < self.table_z + .36 for q in path):
            raise ValueError("Scan would leave the overhead clearance envelope")
        for q in path:
            self._advance(q, 5)
        for _ in range(20):
            self._advance(fit.x, 50)
            error = self._encoders() - fit.x
            if np.max(abs(error)) <= .008:
                return {"joint_target_rad": fit.x.tolist(), "max_encoder_error_rad": float(max(abs(error)))}
        raise RuntimeError(f"Scan pose tracking error (rad): {error.round(4).tolist()}")
