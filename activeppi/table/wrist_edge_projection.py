"""Reproject wrist line hypotheses into a context RGB, as a consistency check."""
import cv2
import numpy as np
from PIL import Image,ImageDraw
from activeppi.files import load
from activeppi.paths import DEFAULT_WORKCELL


def comparison(run,folder,fit,candidates,sides=('left','right','back')):
    im=np.asarray(Image.open(run/'initial/camera3.png'));T=np.array(load(run/'initial/sensors.json')['base_from_camera']['camera3'])
    K=np.asarray(load(DEFAULT_WORKCELL/'ur5e_workcell/configs/cameras.json')['camera3']['intrinsics_K']);basis=np.array(fit['basis']);bounds=fit['fit_bounds'];plane=np.array(fit['plane']);results={};pages=[]
    def uv(xy):
        xyz=np.c_[xy,np.c_[xy,np.ones(len(xy))]@plane];p=(xyz-T[:3,3])@T[:3,:3]@K.T;return p[:,:2]/p[:,2:]
    for side in sides:
        page=Image.fromarray(im.copy());d=ImageDraw.Draw(page);axis=int(side in ('front','back'));a,b=(('left','right') if axis else ('front','back'));along=np.linspace(bounds[a]+.02,bounds[b]-.02,110)
        for j,(key,r) in enumerate((k,v) for k,v in candidates.items() if v['side']==side):
            pos=np.full(len(along),r['coord']);xy=np.column_stack([along,pos] if axis else [pos,along])@basis.T
            center=uv(xy);ends=np.rint(center[[0,-1]]).astype(int);col=['#fc5e59','#e577ff','#54edcb','#ffc75f'][j%4];d.line([tuple(p) for p in ends],fill=col,width=1);offset=(j*.19+.12)%.90
            p=center[int(offset*(len(center)-1))];d.text((max(0,min(577,int(p[0]+1))),max(2,min(460,int(p[1])))),key,fill=col,stroke_width=1,stroke_fill='black')
            near=uv(xy+.012*basis[:,axis]);far=uv(xy-.012*basis[:,axis]);valid=np.all((np.minimum(near,far)>1)&(np.maximum(near,far)<[638,478]),axis=1)
            def sample(p):return cv2.remap(im,p[:,0].astype('float32'),p[:,1].astype('float32'),cv2.INTER_LINEAR).reshape(-1,3).astype(float)
            if valid.any():
                difference=np.linalg.norm(sample(near[valid])-sample(far[valid]),axis=1);results[key]=dict(median_rgb_step=round(float(np.median(difference)),1),fraction_step_over_15=round(float(np.mean(difference>15)),2))
        path=folder/(side+'-reproject.jpg');page.save(path);pages.append(path)
    return results,pages
