"""Score frozen edge coordinates against annotated held-out camera pixels."""
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from activeppi.files import load, save, sheet
from activeppi.table.surface_estimates import project_plane


def localize(im, anchors):
    a,b=np.array(anchors,dtype=float);vec=b-a;n=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
    seed=a+np.linspace(.04,.96,64)[:,None]*vec
    offsets=np.arange(-5,5.01,.2);uv=seed[:,None]+offsets[None,:,None]*n
    col=cv2.remap(im,uv[:,:,0].astype('float32'),uv[:,:,1].astype('float32'),cv2.INTER_LINEAR).astype(float)
    grad=np.linalg.norm(col[:,5:]-col[:,:-5],axis=2);indices=grad.argmax(1)
    good=(grad.max(1)>5)&(indices>0)&(indices<grad.shape[1]-1)
    if good.sum()<24:raise ValueError('Insufficient visible contrast in held-out edge segment')
    return seed[good]+(offsets[indices[good]]+.5)[:,None]*n,n


def review(run):
    fit=load(run/'frozen.json');anchors=load(run/'holdout-annotations.json');data=[];shown=[]
    for name,items in anchors.items():
        f=run/'holdout'/name;s=load(f/'sensors.json');raw=np.asarray(Image.open(f/'raw.png'));panel=Image.fromarray(raw);d=ImageDraw.Draw(panel)
        for side,line in items.items():
            uv,n=localize(raw,line);axis=int(side in ('front','back'))
            def coordinates(pixels):
                xyz=np.array([project_plane(p,np.array(s['K']),np.array(s['base_from_camera']),fit['plane']) for p in pixels]);return xyz[:,:2]@np.array(fit['basis'])[:,axis]
            measured=coordinates(uv);m=float(np.median(measured));step=float(np.median(abs(coordinates(uv+n)-measured)));d.line([tuple(p) for p in uv],fill='lime',width=3)
            data.append(dict(view=name,side=side,uv_seed=line,samples=len(uv),observed_m=m,before_signed_mm=1000*(fit['previous_bounds'][side]-m),after_signed_mm=1000*(fit['bounds'][side]-m),pixel_normal_mm=step*1000,median_abs_deviation_mm=float(np.median(abs(measured-m))*1000)))
        panel.save(f/'measured.png');shown.append((name+' · RGB 复验线段',f/'measured.png'))
    out={}
    for side in ('left','right','back','front'):
        rows=[r for r in data if r['side']==side]
        if not rows:raise ValueError(f'Missing held-out measurement for {side}')
        out[side]=dict(before=float(np.mean([abs(r['before_signed_mm']) for r in rows])),
                       after=float(np.mean([abs(r['after_signed_mm']) for r in rows])),
                       change_mm=1000*(fit['bounds'][side]-fit['previous_bounds'][side]),
                       independent_views=len(rows))
    save(run/'verification.json',dict(observations=data,mean_absolute_error_mm=out));sheet([shown[:3],shown[3:]+[('整桌参考',run/'initial/camera3.png')]],run/'verification.jpg',460)
    photos=sorted(run.glob('photo-*/raw.png'));items=[(p.parent.name.split('-',2)[-1]+' · 腕部 RGB',p) for p in photos]
    rows=[items[i:i+3] for i in range(0,len(items),3)];sheet(rows,run/'wrist-photos.jpg',400)

if __name__=='__main__':review(Path(sys.argv[1]))
