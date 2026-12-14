"""Synchronous calibrated RGB views. The extra fixed views share a rendering backend.
Physics stays paused while the fixed guard views are exposed.
"""
import json
import numpy as np
from PIL import Image

POSES={'camera1':([.88,-.69,1.13],[0,.55,-.035]),'camera3':([-.16,.69,1.67],[0,.62,-.11]),
       'left':([-.74,.51,.83],[0,.39,.30]),'right':([.78,1.02,.71],[0,.46,.16]),
       'front_guard':([.43,-.62,.48],[0,.38,.17]),'high_guard':([-.55,.19,1.22],[0,.35,.15])}
FIXED=tuple(POSES)
SOURCE={'camera1':'camera1','camera3':'camera3','left':'camera1','right':'camera3','front_guard':'camera1','high_guard':'camera3'}

def pose(name):
    eye,aim=POSES[name];front=np.subtract(aim,eye);front/=np.linalg.norm(front)
    right=np.cross(front,[0,1,0] if name=='camera3' else [0,0,1]);right/=np.linalg.norm(right)
    T=np.eye(4);T[:3,3]=eye;T[:3,:3]=np.column_stack([right,np.cross(front,right),front]);return T

def configure(b):
    for k in ('camera1','camera3'):b.camera_config[k]['matrix']=pose(k).tolist()

def capture(b,samples):
    im,T,s=b.sample(samples)
    try:
        for pair in [('left','right'),('front_guard','high_guard')]:
            for k in pair:
                b.camera_config[SOURCE[k]]['matrix']=pose(k).tolist()
            extra,m,_=b.sample(max(8,samples))
            for k in pair:
                im[k]=extra[SOURCE[k]]
                T[k]=m[SOURCE[k]]
    finally:
        configure(b)
        b.sample(10)  # Flush side-view frames before returning to the recording streams.
    return im,T,s

def snapshot(bench,folder):
    folder.mkdir(parents=True,exist_ok=True);images,poses,sensors=capture(bench,24)
    for name,im in images.items():Image.fromarray(im).save(folder/(name+'.png'))
    (folder/'sensors.json').write_text(json.dumps(dict(**sensors,base_from_camera={k:v.tolist() for k,v in poses.items()})))
    return images,poses
