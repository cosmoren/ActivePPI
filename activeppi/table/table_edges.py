"""Extract planar boundary hypotheses from camera RGB and calibrated projection."""
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from activeppi.table.surface_estimates import project_plane


def axes(prior):
    c=np.array(prior)
    u=(c[1]-c[0])[:2];u/=np.linalg.norm(u)
    return np.column_stack([u,[-u[1],u[0]]])


SIDES=('left','right','front','back')
def bounds(corners,basis):
    q=np.array(corners)[:,:2]@basis
    return dict(zip(SIDES,[q[:,0].min(),q[:,0].max(),q[:,1].min(),q[:,1].max()]))


def lines(im, K, pose, plane, prior, prefix):
    basis=axes(prior);limits=bounds(prior,basis)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    raw=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    output={}
    for k,side in enumerate(SIDES):
        ax=k//2; along=1-ax;others=SIDES[2:4] if ax==0 else SIDES[:2]
        lo,hi=[limits[t] for t in others]
        possible=[]
        for segment in ([] if raw is None else raw[:,0]):
            a,b=segment.reshape(2,2)
            if np.linalg.norm(a-b)<27:continue
            xyz=[project_plane(q,K,pose,plane) for q in (a,b)]
            if any(p is None for p in xyz):continue
            coords=np.array(xyz)[:,:2]@basis
            delta=coords[1]-coords[0]
            if abs(delta[ax])>.075*abs(delta[along]):continue
            val=float(coords[:,ax].mean())
            if abs(val-limits[side])>.19:continue
            l,h=sorted(coords[:,along])
            overlap=max(0,min(hi,h)-max(lo,l))
            if overlap<.08:continue
            possible.append((overlap,val,np.rint([a,b]).astype(int).tolist()))
        picked=[]
        for strength,value,uv in sorted(possible,key=lambda v:-v[0]):
            if any(abs(value-i)<.008 for i in picked):continue
            index=len(picked)+1;picked.append(value)
            output[f'{prefix}-{side[0].upper()}{index}']={'side':side,'coord':value,'uv':uv,'span_m':round(strength,3),'stream':prefix}
            if index==4:break
    return output


def panel(image,candidates):
    page=Image.fromarray(image.copy());d=ImageDraw.Draw(page)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',13)
    colors={'left':'#ff8b75','right':'#76dcca','front':'#ffce58','back':'#bca3ff'}
    counts={}
    for key,r in candidates.items():
        a,b=map(tuple,r['uv']);color=colors[r['side']]
        d.line((a,b),fill=color,width=2);idx=counts.get(r['side'],0);counts[r['side']]=idx+1
        t=.16+(idx%4)*.20;pt=tuple((np.array(a)*(1-t)+np.array(b)*t).astype(int))
        d.text(pt,key,font=font,fill=color,stroke_width=2,stroke_fill='#182428')
    return page
