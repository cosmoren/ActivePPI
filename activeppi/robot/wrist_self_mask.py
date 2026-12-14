"""Conservative wrist RGB self-occlusion mask from encoder FK and robot-only CAD."""
import json
from pathlib import Path

import cv2
import numpy as np
import pinocchio as pin
from scipy.spatial import ConvexHull

from activeppi.paths import DEFAULT_WORKCELL

ARM_JOINTS=('shoulder_pan_joint','shoulder_lift_joint','elbow_joint','wrist_1_joint','wrist_2_joint','wrist_3_joint')


class WristSelfMask:
    def __init__(self,K):
        root=DEFAULT_WORKCELL/'data_generation/assets/planning'
        self.model=pin.buildModelFromUrdf(str(root/'robot.urdf'))
        self.data=self.model.createData()
        self.arm=[self.model.joints[self.model.getJointId(k)].idx_q for k in ARM_JOINTS]
        self.K=np.array(K)
        vertices=json.loads((root/'geometry.json').read_text())['robot_vertices']
        # Wrist-3, camera mount and gripper are rigid/in the excluded image
        # region for this scan's fixed gripper setting. Proximal links can enter
        # from *any* side as the wrist rolls.
        self.parts=[]
        for name in ('world','shoulder_link','upper_arm_link','forearm_link','wrist_1_link','wrist_2_link'):
            verts=np.array(vertices[name])
            hull=ConvexHull(verts)
            tri=hull.simplices
            edges=np.unique(np.sort(np.vstack([tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]]),axis=1),axis=0)
            self.parts.append((self.model.getFrameId(name),verts,edges))

    def elevated_path(self,start,goal):
        """Screen alternate IK branches for links sweeping below the robot base."""
        samples=max(2,int(np.ceil(np.max(np.abs(goal-start))/.035))+1)
        q=pin.neutral(self.model)
        for arm in np.linspace(start,goal,samples):
            q[self.arm]=arm
            pin.framesForwardKinematics(self.model,self.data,q)
            for frame,verts,_ in self.parts[2:]:
                pose=self.data.oMf[frame]
                if np.min(verts@pose.rotation[2,:]+pose.translation[2])<.025:
                    return False
        return True

    def mask(self,arm_q,T):
        q=pin.neutral(self.model);q[self.arm]=arm_q
        pin.framesForwardKinematics(self.model,self.data,q)
        mask=np.zeros((480,640),np.uint8)
        near=.012
        for frame,verts,edges in self.parts:
            pose=self.data.oMf[frame]
            cam=(verts@pose.rotation.T+pose.translation-T[:3,3])@T[:3,:3]
            front=cam[:,2]>=near
            if not front.any():
                continue
            kept=cam[front]
            crossing=edges[front[edges[:,0]]!=front[edges[:,1]]]
            if len(crossing):
                a,b=cam[crossing[:,0]],cam[crossing[:,1]]
                keep=a+(b-a)*((near-a[:,2])/(b[:,2]-a[:,2]))[:,None]
                kept=np.vstack([kept,keep])
            p=kept@self.K.T
            uv=np.rint(p[:,:2]/p[:,2:]).astype('int32')
            cv2.fillConvexPoly(mask,cv2.convexHull(uv),255)
        return cv2.dilate(mask,np.ones((9,9),np.uint8))
