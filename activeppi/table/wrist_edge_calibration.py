"""Visually refine a rectangular tabletop from Qwen-selected guarded wrist RGB views."""
import argparse
import json
import sys
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
from activeppi.files import load, save, sheet
from activeppi.paths import ROOT, DEFAULT_WORKCELL
from activeppi.table.clutter_cameras import configure, snapshot
from activeppi.table.table_edges import lines, panel
from activeppi.table.touch import TableQwen

SIDES = ('left','right','back')
PREVIOUS = ROOT/'runs/clutter-table-006'


def view_menu(bench, fit, sides=SIDES):
    """Offer safe joint-space sightlines into the rough asset, without shooting any photos."""
    rng = np.random.default_rng(1127)
    seeds = np.array([bench.home, [1.69,-1.83,-1.72,-1.01,1.74,.08]])
    q = seeds[rng.integers(2,size=38000)] + rng.normal(size=(38000,6))*[.78,.55,.58,.89,.90,.72]
    q = q[np.all((q>bench.bounds[0]) & (q<bench.bounds[1]),axis=1)]
    T = np.stack([bench._wrist_pose(a) @ bench.camera_mount for a in q]);eye=T[:,:3,3];look=T[:,:3,2]
    ok=(eye[:,2]>.17)&(eye[:,2]<.76)&(eye[:,1]>.02)&(look[:,2]<-.20)
    q,eye,look=q[ok],eye[ok],look[ok]
    basis=np.asarray(fit['basis']);bound=fit['fit_bounds'];plane=fit['plane'];options={};previous={s:[] for s in sides}
    for fraction in (.50,.22,.78):
        for side in sides:
            axis=int(side in ('front','back'));ends=('left','right') if axis else ('front','back')
            along=(1-fraction)*bound[ends[0]]+fraction*bound[ends[1]]
            coords=np.array([along,bound[side]] if axis else [bound[side],along]);xy=basis@coords
            target=np.r_[xy,np.dot(plane,[*xy,1])];ray=target-eye;dist=np.linalg.norm(ray,axis=1);angle=np.arccos(np.clip(np.sum(look*ray,axis=1)/dist,-1,1))
            score=angle+.18*dist+.025*np.linalg.norm(q-bench.home,axis=1)
            attempts=0
            for idx in np.argsort(score):
                if angle[idx]>.29:continue
                if any(np.linalg.norm(eye[idx]-p)<.135 for p in previous[side]):continue
                attempts+=1
                try:
                    for waypoint in np.linspace(bench.home,q[idx],15):bench.guard.check(waypoint)
                    bench.segment_clear(bench.home,q[idx])
                except ValueError:
                    if attempts>=140:break
                    continue
                key=side[0].upper()+str(len(previous[side])+1);previous[side].append(eye[idx]);options[key]={'side':side,'aim_cm':np.round(target*100,1).tolist(),'eye_cm':np.round(eye[idx]*100,1).tolist(),'q':q[idx].tolist()};break
    return options


def observations(bench, folder, serial, goal, fit, sides=SIDES):
    folder.mkdir();bench.update_guard();bench.wayback=[]
    try:
        bench.travel(np.array(goal['q']));images,poses,sensors=bench.sample(32)
        T=poses['camera2'];K=np.array(bench.camera_config['camera2']['intrinsics_K']);raw=images['camera2']
        found=lines(raw,K,T,fit['plane'],fit['fit_corners'],str(serial))
        found={k:v for k,v in found.items() if v['side'] in sides}
        Image.fromarray(raw).save(folder/'raw.png');panel(raw,found).save(folder/'lines.png')
        save(folder/'sensors.json',dict(**sensors,K=K.tolist(),base_from_camera=T.tolist()));save(folder/'lines.json',found)
        return found
    finally:
        if bench.wayback:bench.finish_look()


def decide(model,folder,overview,shots,menu,history,candidates,fit,sides=SIDES):
    folder.mkdir();rows=[[('工作区 RGB · 初始参考',overview),('腕部 RGB · 停放姿态',overview.parent/'camera2.png')]]
    for key,photo in shots.items():rows.append([(f'{key} 腕部原图',photo/'raw.png'),(f'{key} · 平面直线候选',photo/'lines.png')])
    quality={}
    if shots:
        from activeppi.table.wrist_edge_projection import comparison
        quality,panels=comparison(folder.parent,folder,fit,candidates,sides)
        panels=[(side+' · 候选边全长重投影',path) for side,path in zip(sides,panels)]
        rows.extend(panels[i:i+2] for i in range(0,len(panels),2))
    sheet(rows,folder/'input.jpg',430 if len(rows)<7 else 354)
    menu_public={k:{a:b for a,b in v.items() if a!='q'} for k,v in menu.items()}
    state=dict(requested_edges=sides,reprojection_quality=quality,project_prior_m=fit['fit_bounds'],view_options_cm=menu_public,feedback=history,candidates={k:{'side':v['side'],'coord_m':round(v['coord'],4),'span_m':v['span_m']} for k,v in candidates.items()})
    prompt='''你是主动视觉测量代理 Qwen。本次用实际新拍的腕部 RGB 独立校准矩形操作面的 requested_edges；平面和已触测确认的边锁定。X朝右、Y向后。自行从可执行相机位姿菜单选择具体视角、照片数和何时结束。L/R/F/B表示该视角朝向哪条先验边，eye为镜头位置、aim为参考瞄点，厘米。look的views可一次选多个不同视角；收到真实照片后自行判断是否换位。候选线是像素线段反投影到已测桌面平面，颜色及序号不是置信结论。识别水平桌板外缘；后挡板顶边、挂条、墙缝、支架、杯口和倒影可能混入，需看桌面与挡板底部接缝，必要时选择不同入射角用视差区分，并说明看见了什么。视图里的明显直线若无候选，可在归一化图坐标0..1000自标两个端点，用custom格式。finish中各待测边分别给腕图候选ID数组（可多视角，同一物理边用中位数融合），证据不足留空保留旧值。先看腕部图，再对照候选在整桌延长线的投影；证据冲突可自主换视角。禁止用初始固定相机图直接拟合。action=look或finish；custom为数组，无自标则 []，自标如 [{"side":"back","view":"B1","uv1000":[[100,520],[900,510]]}]。验证候选：整桌重投影显示该候选延伸至桌面全长的位置。若线段只属于小物体而延长线跨过同色桌面，不能当桌边；median_rgb_step和fraction_step_over_15为沿延长线两侧的RGB变化，单靠纹理评分不足以证明真实边界。不同腕部视角下同一平面边的米制位置应一致。请在有歧义时自行选额外腕图。reason为简短公开依据。\n'''+json.dumps(state,ensure_ascii=False)
    props={'action':{'type':'string','enum':['look','finish']},'reason':{'type':'string'}}
    for k in ('views',*sides):props[k]={'type':'array','items':{'type':'string'}}
    point={'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
    props['custom']={'type':'array','items':{'type':'object','properties':{'side':{'type':'string','enum':list(sides)},'view':{'type':'string'},'uv1000':{'type':'array','items':point,'minItems':2,'maxItems':2}},'required':['side','view','uv1000'],'additionalProperties':False}};schema=dict(type='object',properties=props,required=list(props),additionalProperties=False)
    save(folder/'request.json',dict(prompt=prompt,schema=schema));model.effort='low'
    d,res,_=model.structured_vision((folder/'input.jpg').read_bytes(),prompt,'wrist_edge_action',schema,max_tokens=2400);res['choices'][0]['message'].pop('reasoning',None);save(folder/'response.json',res);save(folder/'decision.json',d);return d


def freeze(run,fit,decision,shots,candidates,sides=SIDES):
    from activeppi.table.surface_estimates import project_plane
    bounds=dict(fit['fit_bounds']);basis=np.array(fit['basis']);used={}
    for side in sides:
        used[side]=[]
        for key in dict.fromkeys(decision[side]):
            if key not in candidates or candidates[key]['side']!=side:raise ValueError(f'{side}: unknown/mismatched line {key}')
            used[side].append(dict(id=key,**candidates[key]))
    for ann in decision['custom']:
        side=ann['side'];s=load(shots[ann['view']]/'sensors.json');uv=np.asarray(ann['uv1000'],float)*[639/1000,479/1000]
        if side not in sides or uv.shape!=(2,2) or np.linalg.norm(uv[1]-uv[0])<30:raise ValueError('invalid custom line')
        xyz=np.array([project_plane(p,np.array(s['K']),np.array(s['base_from_camera']),fit['plane']) for p in uv]);axis=int(side in ('front','back'));coords=xyz[:,:2]@basis
        if abs(np.diff(coords[:,axis]).item())>.12*abs(np.diff(coords[:,1-axis]).item()):raise ValueError('custom line incompatible with edge direction')
        used[side].append(dict(id=ann['view']+'-manual',uv=uv.tolist(),coord=float(coords[:,axis].mean())))
    for s,values in used.items():
        if values:bounds[s]=float(np.median([v['coord'] for v in values]))
    if not (bounds['left']<bounds['right'] and bounds['front']<bounds['back']):
        raise ValueError('Selected boundaries do not form an ordered rectangle')
    corners=[]
    for x,y in [('left','front'),('right','front'),('right','back'),('left','back')]:
        xy=basis@[bounds[x],bounds[y]];corners.append([*xy,np.dot(fit['plane'],[*xy,1])])
    save(run/'frozen.json',dict(previous_bounds=fit['fit_bounds'],bounds=bounds,corners=corners,plane=fit['plane'],basis=fit['basis'],selected=used,decision=decision))


def look_at(eye,aim):
    f=np.subtract(aim,eye);f=f/np.linalg.norm(f);right=np.cross(f,[0,0,1]);right/=np.linalg.norm(right)
    T=np.eye(4);T[:3,3]=eye;T[:3,:3]=np.column_stack([right,np.cross(f,right),f]);return T


def held_out(bench,run):
    # Novel calibrated fixed viewpoints reserved exclusively for validation.
    for key,eye,aim in [('rear-a',[.02,.69,.42],[0,1.12,-.13]),('rear-b',[-.42,.78,.64],[0,1.12,-.13]),('side-a',[.15,.74,.90],[-.77,.68,-.13]),('side-b',[-.15,.72,.93],[.75,.67,-.13]),('front',[.65,.9,.60],[0,.42,-.13]),('wide',[.25,-.05,1.95],[0,.75,-.13])]:
        T=look_at(eye,aim);bench.camera_config['camera1']['matrix']=T.tolist();im,m,s=bench.sample(32);f=run/'holdout'/key;f.mkdir(parents=True);Image.fromarray(im['camera1']).save(f/'raw.png');save(f/'sensors.json',dict(K=bench.camera_config['camera1']['intrinsics_K'],base_from_camera=m['camera1'].tolist(),**s))
    configure(bench)


def experiment(bench,run,resume=None,touch=None):
    from activeppi.table.clutter_guard import ClutterGuard
    previous=touch or PREVIOUS
    fit=load(previous/'frozen-geometry.json')
    sides=tuple(side for side in ('left','right','back','front') if fit['edge_sources'][side] not in ('touch','bracket')) if touch else SIDES
    initial,poses=snapshot(bench,run/'initial');bench.guard=ClutterGuard(bench,previous/'empty-rgb');bench.guard.refresh(initial,poses,bench._encoders())
    if not sides:
        freeze(run,fit,{'custom':[],'reason':'All four boundaries measured by touch'}, {}, {}, sides)
        held_out(bench,run)
        return
    menu=view_menu(bench,fit,sides);save(run/'menu.json',menu);print('views',list(menu),flush=True)
    model=TableQwen(ROOT/'config/gb10.toml');shots={};candidates={};history=[]
    if resume is not None:
        for f in sorted(resume.glob('photo-*/raw.png')):
            src=f.parent;key=src.name.split('-',2)[-1];dest=run/src.name
            if not (src/'lines.json').exists():continue
            shutil.copytree(src,dest);shots[key]=dest;candidates.update(load(dest/'lines.json'))
        history.append('继承同一场景已采腕图。复核全部腕图候选的跨视角与整桌延长线一致性，自己决定再拍或结束。')
    for i in range(1,16):
        d=decide(model,run/f'call-{i:02}',run/'initial/camera3.png',shots,menu,history,candidates,fit,sides);print(i,d,flush=True)
        if d['action']=='finish':
            try:freeze(run,fit,d,shots,candidates,sides);break
            except (KeyError,ValueError,TypeError) as exc:history.append(str(exc));continue
        for key in d['views']:
            if key not in menu or key in shots:history.append(f'{key} invalid or already photographed');continue
            f=run/f'photo-{i:02}-{key}'
            if f.exists():
                history.append(f'{key}: motion already attempted in this batch');continue
            try:found=observations(bench,f,key,menu[key],fit,sides)
            except ValueError as exc:history.append(f'{key}: {exc}');continue
            shots[key]=f;candidates.update(found);history.append(f'{key} photo saved')
    else:raise RuntimeError('view decision budget exhausted')
    held_out(bench,run)


if __name__=='__main__':
    import traceback
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--resume',type=Path);p.add_argument('--touch',type=Path);args=p.parse_args();run=args.run.resolve();run.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(DEFAULT_WORKCELL));from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':1,'physics_gpu':1,'multi_gpu':False});code=1
    try:
        from activeppi.robot.clutter_fixture import arrange
        from activeppi.table.clutter_episode import GuardedBench
        b=GuardedBench(arrange(),setup=lambda e:e.reset(q_rad=[1.874120,-.739697,-2.147561,-1.631317,1.704867,.283070]));configure(b);experiment(b,run,args.resume,args.touch);b.close();code=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=code)
