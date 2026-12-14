"""Offline RGB displacement review and independent tactile validation."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from activeppi.experiments.table.clutter_media import FixedViews
from activeppi.files import load, save
from activeppi.table.touch import collected, edge_intervals


def blobs(image):
    hsv=cv2.cvtColor(image,cv2.COLOR_RGB2HSV)
    # Inspection of cyan silhouettes in this fixture. Only used AFTER the episode.
    mask=cv2.inRange(hsv,(91,145,60),(101,255,255)); contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    out=[]
    for contour in contours:
        area=cv2.contourArea(contour);x,y,w,h=cv2.boundingRect(contour)
        if not 80<area<2400 or min(w,h)<8:continue
        local=contour-np.array([[[x,y]]],dtype=np.int32);m=np.zeros((h,w),np.uint8);cv2.drawContours(m,[local],-1,1,-1);mom=cv2.moments(m,True)
        c=np.array([x+mom['m10']/mom['m00'],y+mom['m01']/mom['m00']]);out.append(dict(c=c,box=(x,y,w,h),mask=m,contour=contour))
    return sorted(out,key=lambda d:d['c'][0])

def overlap(a,b):
    h=max(a.shape[0],b.shape[0]);w=max(a.shape[1],b.shape[1]);aa=np.zeros((h+2,w+2),bool);bb=aa.copy()
    for dst,src in [(aa,a),(bb,b)]:
        y=(h-src.shape[0])//2;x=(w-src.shape[1])//2;dst[y:y+src.shape[0],x:x+src.shape[1]]=src>0
    return np.sum(aa&bb)/np.sum(aa|bb)

def read_image(path):return np.asarray(Image.open(path).convert('RGB'))

def motion(run):
    views=FixedViews(run);capture_views=[]
    cams=['camera3','camera1'];ref={};cur={};tracks={};details={};end={}
    for k in cams:
        candidates=blobs(read_image(run/'initial'/(k+'.png')))
        ref[k]=[b for b in candidates if 16<=b['box'][2]<=40 and 20<=b['box'][3]<=42 and b['mask'].sum()>=400]
        cur[k]=[v['c'].copy() for v in ref[k]];tracks[k]=[[] for v in ref[k]]
    if len(ref['camera3'])!=3:raise ValueError('Verify initial cup silhouettes before scoring')
    def update(image,k):
        candidates=blobs(image);out=[]
        for j,r in enumerate(ref[k]):
            near=[b for b in candidates if np.linalg.norm(b['c']-cur[k][j])<68 and .87<=b['mask'].sum()/r['mask'].sum()<=1.15 and overlap(b['mask'],r['mask'])>=.85]
            if not near:out.append(None);continue
            b=min(near,key=lambda t:np.linalg.norm(t['c']-cur[k][j]));cur[k][j]=b['c'];out.append(b['c'].tolist())
            candidates=[t for t in candidates if t is not b]
        return out
    for file in sorted((run/'frames').glob('*.jpg')):
        im=read_image(file)
        names=[]
        for i,k in enumerate(cams):
            tile=im[:,i*640:i*640+640];actual=views.identify(tile,(k,('right','left')[i]));names.append(actual)
            visible=update(tile,k) if actual==k else [None]*len(ref[k])
            for tr,v in zip(tracks[k],visible):tr.append(v)
        capture_views.append(names)
    for k in cams:
        end[k]=update(read_image(run/'end'/(k+'.png')),k);rows=[]
        for t,r,e in zip(tracks[k],ref[k],end[k]):
            seen=np.array([v for v in t if v is not None]);drift=np.linalg.norm(seen-r['c'],axis=1)
            rows.append(dict(initial_uv=r['c'].tolist(),final_uv=e,final_px=None if e is None else float(np.linalg.norm(e-r['c'])),max_visible_px=float(drift.max()),p95_visible_px=float(np.quantile(drift,.95)),visible_frames=len(seen),total_frames=len(t)))
        details[k]=rows
    if len(tracks['camera1'])==3:
        both=[];timeline=[json.loads(x)['time_s'] for x in (run/'timeline.jsonl').read_text().splitlines()]
        for a,b in zip(tracks['camera3'],tracks['camera1']):
            seen=[x is not None or y is not None for x,y in zip(a,b)];indices=np.flatnonzero(seen)
            durations=np.diff([timeline[i] for i in indices]);longest=max([timeline[indices[0]]-timeline[0],timeline[-1]-timeline[indices[-1]],*durations]) if len(indices) else timeline[-1]-timeline[0]
            both.append(dict(visible_frames=int(sum(seen)),total_frames=len(seen),longest_gap_between_visible_observations_s=float(longest)))
        details['either_primary_view']=both
    save(run/'capture-views.json',capture_views)
    frame0=read_image(run/'initial/camera3.png');frame1=read_image(run/'end/camera3.png');font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',19,index=2)
    page=Image.new('RGB',(1080,328),'#182529');d=ImageDraw.Draw(page)
    for j,(label,img) in enumerate([('开始 · 固定俯视 RGB',frame0),('结束 · 同视角 RGB',frame1)]):
        d.text((540*j+10,6),label,font=font,fill='white');page.paste(Image.fromarray(img).crop((55,176,595,398)),(j*540,40))
        for i,r in enumerate(ref['camera3']):
            x,y,w,h=r['box'];x=x-55+j*540;y=y-176+40;d.rectangle((x-4,y-4,x+w+4,y+h+4),outline='#ffd784',width=2);d.text((x,y-31),str(i+1),font=font,fill='white',stroke_width=2,stroke_fill='#233135')
    d.text((10,273),'两图使用相同裁切与固定方框，可直接对照杯口和桌边。',font=font,fill='#bbd3cf');page.save(run/'cup-comparison.jpg',quality=95)
    save(run/'cup-tracks.json',dict(method='fixed RGB, hue silhouettes, full-shape matches; null for occlusion or poor fit',tracking=tracks))
    return details

def inspection(run):
    fit=load(run/'frozen-geometry.json') if (run/'frozen-geometry.json').exists() else None
    pts,recs=collected(run);held,hr=collected(run,True);out=dict(cups=motion(run),training_presses=len(pts),validation_presses=len(held),blocked=[r for r in recs+hr if r.get('error')]);
    if fit:
        from activeppi.table.table_report import contact_map
        basis=np.asarray(fit['basis']);edge=edge_intervals(held,hr,basis)
        for side,records in edge.items():
            for e in records:
                lo,hi=e['edge_range_m'];p=fit['fit_bounds'][side];e.update(midpoint_error_mm=1000*(p-(lo+hi)/2),interval_width_mm=1000*(hi-lo),distance_to_interval_mm=1000*max(0,lo-p,p-hi))
        # Direct held-out endpoints sometimes succeed before a later attempt to
        # bisect the same section is blocked. Preserve that coarse measured bound.
        coarse=[]
        by_id={p['id']:p for p in held}
        for rec in hr:
            a=rec['request']
            if a['type']!='bracket' or rec.get('status')=='bracketed':continue
            direct=[by_id[it['prefix']+it['point']] for it in hr if it['prefix']==rec['prefix'] and 'point' in it]
            pair=[next((p for p in direct if np.allclose(p['xy'],a[end])),None) for end in ('a','b')]
            if None in pair or pair[0]['supported']==pair[1]['supported']:continue
            side=a['side'];index=0 if side in ('right','left') else 1;extreme=max if side in ('left','front') else min
            lo,hi=sorted(float(extreme(np.asarray(p['footprint'])@basis[:,index])) for p in pair)
            v=fit['fit_bounds'][side];coarse.append(dict(side=side,points=[p['id'] for p in pair],command_xy=[p['xy'] for p in pair],interval_m=[lo,hi],width_mm=1000*(hi-lo),distance_to_interval_mm=1000*max(0,lo-v,v-hi)))
        out['coarse_endpoint_checks']=coarse
        out['edge_checks']=edge;out['sources']=fit['edge_sources'];ids={r['prefix']+r['point'] for r in hr if 'point' in r};out['height_errors_mm']=[float(1000*(np.dot(fit['plane'],[*p['hit']['xyz'][:2],1])-p['hit']['xyz'][2])) for p in held if p['id'] in ids and p['supported']]
        contact_map(run,fit,pts,recs,held,hr)
    save(run/'review.json',out)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);inspection(ap.parse_args().run)
