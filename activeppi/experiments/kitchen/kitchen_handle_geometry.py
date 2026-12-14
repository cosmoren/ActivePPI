"""Fit a sensor-evidence visual hull and export a compound USD collision candidate."""
from pathlib import Path

import cv2
import numpy as np

from activeppi.files import load, save

VOXEL_M = .003


def project(points, camera, intrinsic):
    xyz = (points-camera[:3,3]) @ camera[:3,:3]
    uvw = xyz @ intrinsic.T
    uv = np.rint(uvw[:,:2]/np.maximum(uvw[:,2:],1e-8)).astype(np.int32)
    valid = (xyz[:,2]>0) & (uv[:,0]>=0) & (uv[:,0]<640) & (uv[:,1]>=0) & (uv[:,1]<480)
    return uv,valid


def segment_metal(frame_path, camera, intrinsic, aim):
    """Extract the locally distinct, cool metal handle from the wrist RGB."""
    anchor, valid = project(aim[None,:], camera, np.asarray(intrinsic))
    if not valid[0]:
        return []
    x,y = anchor[0]
    frame = cv2.imread(str(frame_path))
    blue, green, red = frame.astype(np.int16).transpose(2,0,1)
    cool = (blue-red >= 2) & (green-red >= 1)
    clip = np.zeros(cool.shape,bool)
    clip[max(0,y-183):min(480,y+170),max(0,x-167):min(640,x+168)] = True
    mask = ((cool & clip)*255).astype(np.uint8)
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,3),np.uint8))
    parts, labels, info, centers = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for k in range(1,parts):
        x0,y0,width,height,area = info[k]
        if not (45<=max(width,height)<=340 and 240<=area<=13500):
            continue
        mid_x, mid_y = centers[k]
        if abs(mid_x-x)>48 or abs(mid_y-y)>65:
            continue
        yy,xx = np.where(labels[y0:y0+height,x0:x0+width]==k)
        rect = cv2.minAreaRect(np.column_stack((xx,yy)).astype(np.float32))[1]
        short,long = sorted(rect)
        if not (5<=short<=76 and 45<=long<=350 and long>=2*short):
            continue
        score = abs(mid_x-x)+.45*abs(mid_y-y)
        candidates.append((score,k))
    if not candidates:
        return []
    _,k = min(candidates)
    selected = ((labels==k)*255).astype(np.uint8)
    contours,_ = cv2.findContours(selected,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polygon = cv2.approxPolyDP(max(contours,key=cv2.contourArea),1.6,True)[:,0,:]
    return np.rint(polygon/[.639,.479]).astype(int).tolist()


def observation(entry, intrinsic, aim):
    folder = Path(entry['folder'])
    camera = np.array(load(folder/'sensors.json')['base_from_camera'])
    mask = np.zeros((480,640),np.uint8)
    polygon = np.rint(np.asarray(entry['polygon'])*[.639,.479]).astype(np.int32)
    cv2.fillPoly(mask,[polygon],255)
    x,y,w,h = cv2.boundingRect(polygon)
    anchor,visible = project(aim[None,:],camera,intrinsic)
    u,v = anchor[0]
    if not visible[0] or not (x-22<=u<=x+w+22 and y-34<=v<=y+h+34):
        return None
    if not (30 <= cv2.countNonZero(mask) <= 10000) or min(w,h)<2 or max(w,h)<12:
        return None
    expanded = cv2.dilate(mask,np.ones((5,5),np.uint8))
    rgb = cv2.imread(str(folder/'camera2.png'))
    cv2.polylines(rgb,[polygon],True,(50,240,255),2)
    cv2.imwrite(str(folder/'outline.png'),rgb)
    return camera,expanded


def fit_collision(run, intrinsic, entries, aim, probes, *, export):
    intrinsic = np.asarray(intrinsic)
    observations = [obs for entry in entries if (obs := observation(entry,intrinsic,aim))]
    # A fixed framing volume around the initial aim. It provides no occupied voxels.
    axes = [np.arange(-span,span+VOXEL_M/2,VOXEL_M) for span in (.12,.10,.15)]
    layout = np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)
    centers = layout.reshape(-1,3)+aim
    origins = [camera[:3,3] for camera,_ in observations]
    baseline = max((np.linalg.norm(a-b) for a in origins for b in origins),default=0.)
    result = {'accepted_rgb_outlines':len(observations),'visual_baseline_m':round(float(baseline),4),
              'voxel_size_m':VOXEL_M,'prior_prim':load(run/'initial-station.json')['target']['prior_prim']}
    if len(observations)<2 or baseline<.065:
        return {**result,'status':'insufficient_multiview_evidence'}

    supports = []
    for camera,mask in observations:
        uv,valid = project(centers,camera,intrinsic)
        agrees = np.zeros(len(centers),bool)
        agrees[valid] = mask[uv[valid,1],uv[valid,0]]>0
        supports.append(agrees)
    if len(supports)>=3:
        train_hull = np.logical_and.reduce(supports[:-1])
        result['last_view_support_fraction'] = round(
            float(supports[-1][train_hull].mean()),4) if train_hull.any() else None
    occupied = np.logical_and.reduce(supports)
    for probe in probes:
        if (probe['status']=='detected_force_change' and
            'estimated_fingertip_m' in probe):
            # A force event has ambiguous contact geometry; retain it for review
            # and do not turn the inferred tool envelope into a surface point.
            result['force_evidence_retained'] = True
    model = occupied.reshape(layout.shape[:-1])
    if occupied.sum()<12:
        return {**result,'status':'inconsistent_silhouettes'}
    boundary = any(np.take(model,[0,-1],axis=ax).any() for ax in range(3))
    cloud = centers[occupied]
    result['bounds_base_m'] = [(cloud.min(axis=0)-VOXEL_M/2).tolist(),
                               (cloud.max(axis=0)+VOXEL_M/2).tolist()]
    result['occupied_candidate_voxels'] = int(occupied.sum())
    result['reaches_framing_boundary'] = bool(boundary)
    result['unobserved_geometry'] = 'silhouette volume is an outer estimate; hidden concavities unresolved'
    if export:
        from trimesh.voxel.ops import multibox

        save(run/'geometry.json',result)
        np.savez_compressed(run/'visual-hull.npz',mask=model,origin_m=centers[0],voxel_m=VOXEL_M)
        mesh = multibox(cloud, pitch=VOXEL_M, remove_internal_faces=True)
        mesh.export(run/'handle-shape.obj')
        count = write_usd(run/'handle-collision.usda', model, centers[0])
        result.update({'shape_candidate':'handle-shape.obj',
                       'collision_candidate':'handle-collision.usda','collision_components':count})
    return {**result,'status':'provisional_visual_hull'}


def write_usd(path, mask, origin):
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1)
    root = UsdGeom.Xform.Define(stage,'/HandleReconstruction')
    stage.SetDefaultPrim(root.GetPrim())
    count=0
    for i,j in np.argwhere(mask.any(axis=2)):
        changes=np.flatnonzero(np.diff(np.r_[False,mask[i,j],False]))
        for start,end in changes.reshape(-1,2):
            center=origin+VOXEL_M*np.array([i,j,(start+end-1)/2])
            cube=UsdGeom.Cube.Define(stage,f'/HandleReconstruction/Part_{count:04}')
            cube.CreateSizeAttr(1.)
            cube.AddTranslateOp().Set(Gf.Vec3d(*center))
            cube.AddScaleOp().Set(Gf.Vec3f(VOXEL_M,VOXEL_M,VOXEL_M*(end-start)))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            count+=1
    stage.GetRootLayer().Save()
    return count
