"""Multi-view RGB visual hull for movable tabletop clutter, checked against encoder FK.

Empty-workcell plates are actual sensor captures. They must share camera calibration
and lighting. Includes shadows and uncertain silhouettes conservatively. The guard
is designed for stationary clutter on the rigid work surface between probes.
"""
import json
import cv2
import numpy as np
import pinocchio as pin
from PIL import Image
from scipy.spatial import cKDTree, ConvexHull
from scipy.ndimage import label
from activeppi.table.clutter_cameras import FIXED, SOURCE
from ur5e_workcell.specs import PACKAGE_ROOT


def pixels(xyz, K, T):
    cam=(xyz-T[:3,3])@T[:3,:3];p=cam@K.T
    return np.rint(p[:,:2]/np.maximum(p[:,2:],.0001)).astype(np.int32),cam[:,2]>0


class ClutterGuard:
    spacing=.012
    margin=.023  # tracking allowance, voxel half diagonal and stepping margin
    def __init__(self, bench, plates):
        self.bench=bench
        cal=json.loads((plates/'sensors.json').read_text())
        self.views=tuple(k for k in FIXED if k in cal['base_from_camera'])
        if not {'camera1','camera3','left','right'}<=set(self.views):
            raise ValueError('Missing required RGB background views')
        self.K={k:np.array(bench.camera_config[SOURCE[k]]['intrinsics_K']) for k in self.views}
        self.T={k:np.asarray(cal['base_from_camera'][k]) for k in self.views}
        self.bg={k:np.asarray(Image.open(plates/(k+'.png')).convert('RGB')) for k in self.views}
        # Only robot-local calibrated geometry is used; no workcell object geometry.
        raw=json.loads((PACKAGE_ROOT.parent/'data_generation/assets/planning/geometry.json').read_text())['robot_vertices']
        self.links=[];self.hulls={}
        for name,v in raw.items():
            if name=='world':continue
            v=np.asarray(v);v=v[ConvexHull(v).vertices];lo=v.min(0);hi=v.max(0)
            self.hulls[name]=ConvexHull(v).equations
            self.links.append((name,bench.model.getFrameId(name),v,(lo+hi)/2,(hi-lo)/2))
        self.grid=np.stack(np.meshgrid(np.arange(-.95,.96,self.spacing),np.arange(.17,1.32,self.spacing),np.arange(-.26,.61,self.spacing),indexing='ij'),axis=-1).reshape(-1,3).astype('float32')
        self.shape=tuple(len(np.unique(self.grid[:,i])) for i in range(3))
        self.proj={k:pixels(self.grid,self.K[k],self.T[k]) for k in self.views}
        refq=self.full_q(cal['arm_q_rad']); self.ref_masks=self.masks(refq)
        self.tree=None;self.previous=None;self.reference_images=None;self.reference_masks=None

    def full_q(self,arm):
        b=self.bench;q=pin.neutral(b.model)
        q[b.q_ids]=b._env.robot.get_joint_positions(joint_indices=b.joint_ids)
        q[b.arm]=arm
        return q

    def poses(self,q):
        b=self.bench;pin.framesForwardKinematics(b.model,b.data,q)
        return b.data.oMf

    def masks(self,q):
        poses=self.poses(q);masks={k:np.zeros((480,640),np.uint8) for k in self.views}
        for _,fid,verts,_,_ in self.links:
            pose=poses[fid];xyz=verts@pose.rotation.T+pose.translation
            for k in self.views:
                uv,front=pixels(xyz,self.K[k],self.T[k]);uv=uv[front]
                if len(uv)>=3:cv2.fillConvexPoly(masks[k],cv2.convexHull(uv),255)
        return {k:cv2.dilate(m,np.ones((7,7),np.uint8)) for k,m in masks.items()}

    def refresh(self,images,poses,q,*,fresh=False):
        self.joint_seed=self.full_q(q)
        occluded=self.masks(self.joint_seed)
        for k in self.views:
            if not np.allclose(poses[k],self.T[k],atol=1e-7):raise RuntimeError('RGB plate calibration mismatch')
        # At the same parked pose a persistent multiview map stays valid while
        # registered RGB remains stable. Do not add single-ray silhouettes merely
        # because the arm now occludes a previously clear camera ray.
        smooth={k:cv2.GaussianBlur(images[k],(5,5),1) for k in self.views}
        if not fresh and self.reference_images is not None and np.max(np.abs(np.subtract(q,self.reference_arm)))<.025:
            changed=False
            for k in self.views:
                hidden=cv2.dilate(occluded[k]|self.reference_masks[k],np.ones((15,15),np.uint8))
                delta=cv2.absdiff(smooth[k],self.reference_images[k]).max(2)
                diff=np.uint8((delta>26)&(hidden==0));n,_,stats,_=cv2.connectedComponentsWithStats(diff)
                if n>1 and stats[1:,-1].max()>=45:
                    changed=True;break
            if not changed:return
        self.reference_images=smooth;self.reference_masks=occluded;self.reference_arm=np.copy(q)
        possible=np.ones(len(self.grid),bool);seen=np.zeros(len(self.grid),bool);votes=np.zeros(len(self.grid),np.uint8)
        debug={}
        for k in self.views:
            diff=cv2.absdiff(images[k],self.bg[k]).max(2)
            blind=occluded[k]|self.ref_masks[k]
            changed=np.uint8((diff>19)&(blind==0))*255
            changed=cv2.morphologyEx(changed,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
            # Fill contours to protect object interiors with background-like colors.
            contours,_=cv2.findContours(changed,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            changed[:]=0;cv2.drawContours(changed,[c for c in contours if cv2.contourArea(c)>=10],-1,255,-1)
            changed=cv2.dilate(changed,np.ones((5,5),np.uint8))
            uv,front=self.proj[k];x,y=uv.T
            valid=front&(x>=0)&(x<640)&(y>=0)&(y<480);ids=np.flatnonzero(valid)
            vis=blind[y[ids],x[ids]]==0;visible_ids=ids[vis];seen[visible_ids]=True
            positive=changed[y[visible_ids],x[visible_ids]]>0
            votes[visible_ids]+=positive
            possible[visible_ids]&=positive
            debug[k]=changed
        # Unknown space at work-surface height is occupied. Above the working band,
        # preserve previously seen obstacles through robot occlusion on later frames.
        lower=(self.grid[:,2]<.13)|(self.grid[:,1]>.335)
        occupied=possible & (seen|lower|(self.previous if self.previous is not None else False))
        # A one-view ray cut off by the robot can create a floating ghost near
        # the base. Keep all unknown working volume, multi-view foreground, and
        # anything connected to the broad possible tabletop support band.
        components,_=label(occupied.reshape(self.shape),np.ones((3,3,3),np.uint8));ids=components.ravel()
        evidence=occupied & ((self.grid[:,2]<=.025)|(votes>=2)|(~seen & lower))
        keep=np.unique(ids[evidence]);occupied &= np.isin(ids,keep)
        self.previous=occupied;self.tree=cKDTree(self.grid[occupied]);self.joint_seed=self.full_q(q)
        return debug

    def check(self,arm):
        if self.tree is None:raise ValueError('no current RGB obstacle observation')
        full=self.joint_seed.copy();full[self.bench.arm]=arm;poses=self.poses(full)
        for name,fid,_,center,half in self.links:
            pose=poses[fid];R=pose.rotation;c=R@center+pose.translation
            half=half+self.margin;indices=self.tree.query_ball_point(c,np.linalg.norm(half))
            if not indices:continue
            local=(self.tree.data[indices]-c)@R
            near=local[np.all(np.abs(local)<=half,axis=1)]+center
            hull=self.hulls[name]
            if len(near) and np.any(np.all(near@hull[:,:3].T+hull[:,3]<=self.margin,axis=1)):
                point=c+R@(near[np.argmin(np.linalg.norm(near-center,axis=1))]-center)
                raise ValueError(f'RGB obstacle or unobserved volume along {name} path around base xyz {np.round(point*100).astype(int).tolist()} cm; try another point or view')
