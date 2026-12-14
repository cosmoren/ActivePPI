"""Independent RGB-guided active boundary verification on the empty calibrated support."""
import argparse
import json
from pathlib import Path
import sys
import traceback
import cv2
import numpy as np
from PIL import Image,ImageDraw
from activeppi.files import write_json
from activeppi.models.gb10 import GB10
from activeppi.paths import DEFAULT_WORKCELL, ROOT
from activeppi.table.surface_estimates import project_plane

def candidates(im,contacts,K,T,c):
    pts=np.array([v['contact']['xyz'] for v in contacts if v['contact']])
    uv=((pts-T[:3,3])@T[:3,:3])@K.T;uv=(uv[:,:2]/uv[:,2:]).astype('int32')
    hull=cv2.convexHull(uv);seed=np.zeros(im.shape[:2],'uint8')
    cv2.fillConvexPoly(seed,hull,1);seed=cv2.erode(seed,np.ones((5,5),'uint8'))
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype(float);colors=lab[seed>0]
    med=np.median(colors,axis=0);dev=np.maximum(np.median(abs(colors-med),axis=0)*1.483,[16,4,5])
    d=np.linalg.norm((lab-med)/dev,axis=2)
    seg=np.where(d<3.8,cv2.GC_PR_FGD,cv2.GC_PR_BGD).astype('uint8')
    seg[d>6]=cv2.GC_BGD;seg[seed>0]=cv2.GC_FGD
    cv2.grabCut(im,seg,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
    mask=(seg%2).astype('uint8')
    _,labels=cv2.connectedComponents(mask);main=np.bincount(labels[seed>0]).argmax();mask=(labels==main).astype('uint8')
    raw=cv2.HoughLinesP(cv2.Canny(mask*255,20,80),1,np.pi/360,38,minLineLength=60,maxLineGap=35)
    edges=[]
    center=pts[:,:2].mean(0)
    for u,v,U,V in sorted((x[0] for x in raw),key=lambda x:-np.hypot(x[2]-x[0],x[3]-x[1])) if raw is not None else []:
        if not (6<(u+U)/2<634 and 6<(v+V)/2<474):continue
        points=[project_plane(uv,K,T,c) for uv in ([u,v],[U,V])]
        if not all(points):continue
        a,b=np.array(points)[:,:2];vec=b-a
        if np.linalg.norm(vec)<.045:continue
        side=np.array([-vec[1],vec[0]])/np.linalg.norm(vec)
        if (center-a)@side<0:side=-side
        if any(abs((a-np.array(prev['ends_m'][0])[:2])@side)<.012 and abs(np.dot(side,prev['inside_normal_xy']))>.98 for prev in edges):continue
        # Clip the interval to the tool workspace for the along-edge selector.
        f=np.linspace(0,1,101);xy=a+f[:,None]*vec
        ok=(abs(xy[:,0])<.27)&(xy[:,1]>.34)&(xy[:,1]<.70)
        if ok.sum()<3:continue
        edges.append({'uv':[[int(u),int(v)],[int(U),int(V)]],'ends_m':points,'valid_fraction':[float(f[ok][0]),float(f[ok][-1])],'inside_normal_xy':side.tolist()})
    return edges,mask

def bracket(bench,edge,fraction,width,precision,c):
    lo,hi=edge['valid_fraction'];f=lo+(hi-lo)*fraction/100
    a,b=np.array(edge['ends_m'])[:,:2];base=a+(b-a)*f
    n=np.array(edge['inside_normal_xy']);records=[]
    def probe(offset):
        xy=base+n*offset
        if abs(xy[0])>.30 or not .30<=xy[1]<=.75:raise ValueError('Point outside the probing workspace')
        z=float(c@[xy[0],xy[1],1])
        obs=bench.press(*xy,stop_z=z-.015);v=obs['contact']
        supported=bool(v and abs(v['xyz'][2]-c@[*v['xyz'][:2],1])<.009)
        records.append({'offset_m':offset,'supported_at_plane':supported,**obs})
        return supported
    inside=width/100;outside=-inside
    sin=probe(inside);sout=probe(outside)
    if sin!=sout:
        if not sin:inside,outside=outside,inside
        for _ in range(5):
            if abs(inside-outside)*1000<=precision:break
            mid=(outside+inside)/2
            if probe(mid):inside=mid
            else:outside=mid
        return {'bracketed':True,'points_xy_m':[(base+n*f).tolist() for f in (inside,outside)],
                'request_interval_mm':abs(inside-outside)*1000,'note':'Tool-centre crossing, includes finite finger footprint.'},records
    return {'bracketed':False,'both_supported_at_plane':sin},records

def run(b,prior,out,client):
    from activeppi.experiments.survey.survey_workcell import schema,integer
    data=json.loads((prior/'estimates.json').read_text())['plane'];c=np.array(data['z_eq_ax_by_c'])
    ims,poses,sensors=b.sample();T=poses['camera3'];K=np.array(b.camera_config['camera3']['intrinsics_K'])
    edges,mask=candidates(ims['camera3'],data['contacts'],K,T,c)
    raw=Image.fromarray(ims['camera3']);raw.save(out/'source.png')
    pic=raw.copy();draw=ImageDraw.Draw(pic)
    for i,e in enumerate(edges):
        a,z=map(tuple,e['uv']);draw.line([a,z],fill='cyan',width=3);draw.text(((a[0]+z[0])/2,(a[1]+z[1])/2-19),f'#{i}',fill='yellow',stroke_width=2,stroke_fill='black')
    pic.save(out/'input.jpg',quality=95);Image.fromarray(mask*255).save(out/'support-mask.png')
    write_json(out/'inputs.json',{'source_plane':str(prior),'candidates':edges,'fixed_camera':T.tolist(),'sensors':sensors})
    history=[];status='limit'
    for i in range(10):
        versions=[schema({'name':{'type':'string','enum':['finish']},'conclusion':{'type':'string'}})]
        if edges:versions.append(schema({'name':{'type':'string','enum':['bracket']},'edge':integer(0,len(edges)-1),'along_fraction':{'type':'number','minimum':0,'maximum':1},'offset_cm':integer(2,6),'precision_mm':integer(5,20)}))
        spec=schema({'tool':{'anyOf':versions},'purpose':{'type':'string'}})
        prompt='你是操作面边界调查者。相机 RGB 上编号的是从接触支持区和图像提取的边界候选。自行决定验证哪个位置、是否复测和何时结束。bracket 的 along_fraction 是沿候选线可达区间的位置分数（0和1为两端），只报告实际测过的位置；已有结果和相同位置复测要区分，offset_cm 定义初始两侧触点距线距离，precision_mm 是二分复核的工具中心区间宽度。请区分图像边缘、物理支撑边缘、未测区域。不读取仿真器真值。\n'+json.dumps({'candidates':edges,'history':history},ensure_ascii=False)
        write_json(out/f'{i:02d}-request.json',{'text':prompt,'schema':spec,'image':'input.jpg'})
        d,res,_=client.structured_vision((out/'input.jpg').read_bytes(),prompt,'edge_action',spec,max_tokens=700)
        write_json(out/f'{i:02d}-response.json',res);t=d['tool'];history.append(d)
        print('QWEN boundary',i,t,flush=True)
        if t['name']=='finish':
            status='qwen_finished';break
        if any(prev['tool']==t and 'outcome' in prev for prev in history[:-1]):
            d['error']='This exact crossing is already recorded; use the previous measurement, sample a different crossing, or finish.'
            write_json(out/'actions.json',history)
            continue
        try:
            outcome,traces=bracket(b,edges[t['edge']],100*t['along_fraction'],t['offset_cm'],t['precision_mm'],c)
            write_json(out/f'{i:02d}-presses.json',traces);d['outcome']=outcome
        except ValueError as exc:d['error']=str(exc)
        write_json(out/'actions.json',history)
    write_json(out/'result.json',{'status':status,'model':client.model,'history':history})
    return status=='qwen_finished'

def main():
    p=argparse.ArgumentParser();p.add_argument('prior',type=Path);p.add_argument('output',type=Path);p.add_argument('--gpu',type=int,default=0);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);sys.path.insert(0,str(DEFAULT_WORKCELL))
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':args.gpu,'physics_gpu':args.gpu,'multi_gpu':False});code=1
    try:
        from activeppi.robot.surface_motion import SurfaceBench
        b=SurfaceBench()
        try:code=0 if run(b,args.prior,args.output,GB10(ROOT/'config/gb10.toml')) else 2
        finally:b.close()
    except Exception as exc:traceback.print_exc();write_json(args.output/'error.json',{'message':str(exc)})
    finally:app.close(exit_code=code)
if __name__=='__main__':main()
