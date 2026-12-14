"""UR5e scan self-collision checks from calibrated link geometry and encoders."""
from itertools import combinations
import json
from pathlib import Path

import coal
import numpy as np
import pinocchio as pin


ARM_LINKS = ('world', 'shoulder_link', 'upper_arm_link', 'forearm_link',
             'wrist_1_link', 'wrist_2_link', 'wrist_3_link')


class ScanMotionGuard:
    planning_clearance_m = .012
    execution_clearance_m = .004
    joint_margin_rad = .025
    path_step_rad = .008

    def __init__(self, model, arm, geometry_path):
        self.model = model
        self.data = model.createData()
        self.arm = np.asarray(arm)
        geometry = json.loads(Path(geometry_path).read_text())['robot_vertices']
        self.names = tuple(geometry)
        self.frames = [model.getFrameId(name) for name in self.names]
        self.shapes, centers, half_sizes = [], [], []
        for name in self.names:
            vertices = np.asarray(geometry[name])
            points = coal.StdVec_Vec3s()
            for vertex in vertices:
                points.append(vertex)
            self.shapes.append(coal.Convex.convexHull(points, True, 'Qt'))
            low, high = vertices.min(axis=0), vertices.max(axis=0)
            centers.append((low + high) / 2)
            half_sizes.append((high - low) / 2)
        self.centers = np.asarray(centers)
        self.half_sizes = np.asarray(half_sizes)
        stage = {name: i for i, name in enumerate(ARM_LINKS)}
        stages = [stage.get(name, len(ARM_LINKS)) for name in self.names]
        # Adjacent joint housings touch by design. The wrist flange and the
        # six gripper links form one assembled mechanism for this fixed grasp.
        pairs = [(i, j) for i, j in combinations(range(len(stages)), 2)
                 if abs(stages[i] - stages[j]) > 1]
        self.pair_i, self.pair_j = np.asarray(pairs).T
        self.request = coal.DistanceRequest()
        self.request.enable_signed_distance = True
        self.lower = model.lowerPositionLimit.copy()
        self.upper = model.upperPositionLimit.copy()
        self.velocity = model.velocityLimit[self.arm].copy()
        self.joint_names = [model.names[i] for i in range(1, model.njoints)]
        self.joint_indices = [model.joints[i].idx_q for i in range(1, model.njoints)]

    def near_pairs(self, q, clearance):
        pin.framesForwardKinematics(self.model, self.data, q)
        poses = [self.data.oMf[frame] for frame in self.frames]
        rotation = np.asarray([pose.rotation for pose in poses])
        translation = np.asarray([pose.translation for pose in poses])
        centers = (rotation @ self.centers[..., None]).squeeze(-1) + translation
        half_sizes = (np.abs(rotation) @ self.half_sizes[..., None]).squeeze(-1)
        i, j = self.pair_i, self.pair_j
        gap = np.maximum(0., np.abs(centers[i] - centers[j]) - half_sizes[i] - half_sizes[j])
        for k in np.flatnonzero(np.sum(gap**2, axis=1) < clearance**2):
            a, b = i[k], j[k]
            result = coal.DistanceResult()
            distance = coal.distance(
                self.shapes[a], coal.Transform3s(rotation[a], translation[a]),
                self.shapes[b], coal.Transform3s(rotation[b], translation[b]),
                self.request, result)
            if not np.isfinite(distance) or distance < clearance:
                yield self.names[a], self.names[b], distance

    def check(self, q, *, planning=False):
        if q.shape != self.lower.shape or not np.isfinite(q).all():
            raise ValueError('Invalid UR5e joint readings')
        margin = np.zeros_like(q)
        if planning:
            margin[self.arm] = self.joint_margin_rad
        invalid = (q < self.lower + margin) | (q > self.upper - margin)
        if invalid.any():
            joints = [name for name, index in zip(self.joint_names, self.joint_indices)
                      if invalid[index]]
            raise ValueError(f'UR5e joint position limit: {", ".join(joints)}')
        clearance = self.planning_clearance_m if planning else self.execution_clearance_m
        for a, b, distance in self.near_pairs(q, clearance):
            raise ValueError(f'UR5e self-clearance {a} / {b}: {distance * 1000:.1f} mm')

    def check_segment(self, state, goal):
        start = state[self.arm].copy()
        count = max(2, int(np.ceil(np.max(np.abs(goal - start)) / self.path_step_rad)) + 1)
        q = state.copy()
        for arm in np.linspace(start, goal, count):
            q[self.arm] = arm
            self.check(q, planning=True)
