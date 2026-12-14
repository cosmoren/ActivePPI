"""Fit one upright circular rim against calibrated RGB edges in both wrist views."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import differential_evolution
from scipy.ndimage import map_coordinates

def measure(capture, images, camera_config):
    read=lambda f:json.loads(f.read_text())
    base=np.array(read(capture/'request.json')['initial_request']['objects']['cup']['position'])
    theta=np.linspace(0,2*np.pi,192,endpoint=False)
    xy=np.stack((np.cos(theta),np.sin(theta)),axis=1)
    views=[]
    for p in read(capture/'photos.json'):
        if p['kind']!='wrist':continue
        rgb=cv2.imread(str(images/Path(p['path']).name))
        lab=cv2.cvtColor(cv2.GaussianBlur(rgb,(3,3),.8),cv2.COLOR_BGR2LAB)
        edges=np.maximum.reduce([cv2.Canny(c.copy(),12,35) for c in cv2.split(lab)])
        dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,5)
        cam=np.array(p['encoder_base_from_camera'])
        k=np.array(camera_config[p['camera']]['intrinsics_K'])
        views.append((dist,cam,k))
    def score(params,details=False):
        dx,dy,h,diam=params
        pts=np.zeros((len(xy),3));pts[:,:2]=xy*diam/2000;pts+=base+[dx/1000,dy/1000,h/1000]
        errors=[]
        for dist,cam,k in views:
            uvw=((pts-cam[:3,3])@cam[:3,:3])@k.T
            uv=(uvw[:,:2]/uvw[:,2:]).T
            errors.append(map_coordinates(dist,uv[::-1],order=1,mode='constant',cval=20))
        if details:return [round(float(np.median(e)),2) for e in errors]
        return np.mean(np.minimum(errors,12))
    res=differential_evolution(score,[(-8,8),(-8,8),(35,150),(35,145)],seed=584,popsize=12,maxiter=58,tol=.0005)
    return {'outer_rim_diameter_mm_approx':round(res.x[3],1),'rim_elevation_above_public_initial_base_mm_approx':round(res.x[2],1),
            'centre_delta_xy_mm':np.round(res.x[:2],1).tolist(),'median_edge_distance_each_view_px':score(res.x,True),
            'method':'Two calibrated wrist RGBs: project upright circles and minimize capped distance to RGB edges. Rim edges can alternate between inner and outer boundaries. Elevation uses initial placement plane; not a contact height measurement.'}
