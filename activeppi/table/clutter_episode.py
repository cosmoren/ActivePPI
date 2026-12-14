"""Live Qwen decision loop and synchronized recording on a guarded workcell."""
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw
from activeppi.files import load, save, sheet
from activeppi.paths import ROOT
from activeppi.robot.surface_motion import SurfaceBench
from activeppi.table.clutter_cameras import snapshot, capture
from activeppi.table.clutter_guard import ClutterGuard, pixels
from activeppi.table.clutter_verdict import verdict
from activeppi.table.table_edges import axes, lines, panel, SIDES
from activeppi.table.table_geometry import affine, project_layer
from activeppi.table.table_probe import collect
from activeppi.table.touch import actions, collected, derive, edge_intervals, edge_routes, plane_from, request_model, rounded, touch_fit, TableQwen


class GuardedBench(SurfaceBench):
    recorder=None
    guard=None
    def update_guard(self):
        q=self._encoders()
        im,T,_=capture(self,24)
        self.guard.refresh(im,T,q)
        try:
            self.guard.check(q)
        except ValueError:
            # A blocked starting configuration affects every proposed path.
            # Re-expose the stationary arm and rebuild the complete silhouette map.
            im,T,_=capture(self,48)
            self.guard.refresh(im,T,q,fresh=True)

    def segment_clear(self,start,goal):
        count=max(2,int(np.ceil(np.max(np.abs(goal-start))/.008))+1)
        for q in np.linspace(start,goal,count):
            if self._wrist_pose(q)[2,3]<.085:raise ValueError('free-space path below clearance')
            self.guard.check(q)

    def travel(self,q):
        start=self._encoders()
        try:
            self.segment_clear(start,q);route=[q]
        except ValueError as direct_error:
            # A detour can clear the arm sweep but never changes the requested target.
            self.guard.check(start);self.guard.check(q)
            H=self._wrist_pose(self.home);route=None
            for dx,dy,z in [(0,0,.37),(.14,0,.41),(-.14,0,.41),(0,.07,.49),(.17,.08,.49),(-.17,.08,.49)]:
                try:
                    via=self.solve([H[0,3]+dx,H[1,3]+dy,z],H[:3,:3],start)
                    self.segment_clear(start,via);self.segment_clear(via,q)
                except ValueError:continue
                route=[via,q];break
            if route is None:raise direct_error
        for target in route:
            previous=self._encoders();super().travel(target)
            if getattr(self,'wayback',None) is not None and np.max(np.abs(target-previous))>.01:
                self.wayback.append(previous)

    def finish_look(self):
        route=self.wayback or [];self.wayback=None
        for q in reversed(route):super().travel(q)

    def check_path(self,path):
        if self.guard:
            for q in path:self.guard.check(q)

    def check_load(self,delta):
        # A normal table load also creates a moment at the offset wrist sensor.
        axial=abs(delta[2]); lateral=np.linalg.norm(delta[:2]); moment=np.linalg.norm(delta[3:])
        if lateral>max(4.0,.85*axial) or moment>max(.75,.20*axial):
            raise ValueError('unexpected lateral force or torque; retracted, sample discarded')

    def press(self,x,y,**kwargs):
        self.state=dict(action='press',xy=[x,y],phase='approach')
        self.update_guard();self.record();self.wayback=[]
        try:
            result=super().press(x,y,**kwargs);self.wayback=None;return result
        except ValueError as e:
            self.state.update(phase='blocked',message=str(e));self.record()
            if np.max(np.abs(self._encoders()-self.home))>.027:self.finish_look()
            self.wayback=None;raise

    def surface_view(self,x,y,tilt):
        self.state=dict(action='look',xy=[x,y],phase='change view');self.update_guard();self.record();self.wayback=[]
        try:return super().surface_view(x,y,tilt)
        except ValueError as e:
            self.state.update(phase='blocked',message=str(e));self.record()
            if np.max(np.abs(self._encoders()-self.home))>.027:self.finish_look()
            self.wayback=None;raise

    def _advance(self,target,count,gripper=None):
        if not self.recorder:return super()._advance(target,count,gripper)
        if self.state.get('action')=='press':
            phase={25:'tare',42:'descend',24:'force check',12:'retract'}.get(count)
            if phase:self.state['phase']=phase
        end=self.elapsed_steps+count
        while self.elapsed_steps<end:
            t=min(self.next_frame,end);super()._advance(target,t-self.elapsed_steps,gripper)
            if t==self.next_frame:
                self.next_frame+=100;self.record()
        if count==24:self.record()

    def record(self):
        if not self.recorder:return
        im,_,s=self.sample(3);frame=len(self.timeline)
        output=np.concatenate([im[k] for k in ('camera3','camera1','camera2')],axis=1)
        file=self.recorder/f'{frame:05}.jpg';Image.fromarray(output).save(file,quality=94,subsampling=0)
        row=dict(frame=frame,group=self.group,tick=self.elapsed_steps,**self.state,**s)
        self.timeline.append(row)
        with (self.recorder.parent/'timeline.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')


def model_input(bench,run,folder,prior,plane):
    images,T=snapshot(bench,folder/'rgb');cam='camera3';K=np.asarray(bench.camera_config[cam]['intrinsics_K'])
    found=lines(images[cam],K,T[cam],plane,prior,'O') if plane is not None else {}
    grid=Image.fromarray(images[cam]);draw=ImageDraw.Draw(grid);z=plane[2] if plane is not None else np.mean(np.asarray(prior)[:,2]);
    # Show sensor-estimated clearance on the coordinate overlay. No fixture labels or poses.
    occ=bench.guard.tree.data
    band=occ[(occ[:,2]>z-.015)&(occ[:,2]<z+.20)&(occ[:,1]>.22)&(occ[:,1]<.86)&(abs(occ[:,0])<.76)]
    if len(band):
        tiles=np.unique(np.rint(band[:,:2]/.022).astype(int),axis=0)*.022
        uv,_=pixels(np.c_[tiles,np.full(len(tiles),z)],K,T[cam])
        for u,v in uv:draw.point((int(u),int(v)),fill='#ff674c')
    for x in range(-60,61,20):
        for y in range(30,91,15):
            uv,_=pixels(np.array([[x/100,y/100,z]]),K,T[cam]);u,v=uv[0]
            draw.ellipse((u-1,v-1,u+1,v+1),fill='white');draw.text((u+2,v),f'{x},{y}',fill='white',stroke_width=1,stroke_fill='black')
    grid.save(folder/'grid.png');panel(images[cam],found).save(folder/'edges.png')
    rows=[[('整桌 RGB · 原图',folder/'rgb/camera3.png'),('基座厘米 · 红点为 RGB 估计障碍或未知',folder/'grid.png')],
           [('斜视 RGB',folder/'rgb/camera1.png'),('腕部 RGB',folder/'rgb/camera2.png')]]
    recent=sorted(run.glob('call-*/probes/p*.png'))[-2:]
    if found:rows.append([('可见桌边线索',folder/'edges.png'),('侧面 RGB',folder/'rgb/right.png')])
    if recent:rows.append([('已请求的腕部观测',recent[0]),('最近的腕部观测',recent[-1])])
    sheet(rows,folder/'input.jpg',500)
    return found


def independent(hold,pts,recs,basis):
    for a in hold:
        if a['type']=='press' and any(np.linalg.norm(np.subtract(a['xy'],p['xy']))<.025 for p in pts):
            raise ValueError('复验点与训练点过近，请选独立点')
        if a['type']=='bracket':
            axis=1 if a['side'] in ('left','right') else 0
            m=np.mean([a['a'],a['b']],axis=0)@basis[:,axis]
            for rec in recs:
                old=rec['request']
                if old.get('side')==a['side'] and abs(m-np.mean([old['a'],old['b']],axis=0)@basis[:,axis])<.03:
                    raise ValueError('复验截面沿边与训练截面至少相隔3厘米')


def experiment(bench,run,base=None,*,project=None):
    if (run/'timeline.jsonl').exists():raise RuntimeError('choose a new output directory for each live episode')
    with_wrist_stage=base is not None or project is not None
    if project is not None:
        base=project
        initial_asset=base/'before.usda'
        transform=load(base/'project-prior.json')['table_transform']
    elif base is None:
        base=ROOT/'runs/blind-table-001'
        initial_asset=base/'before.usda'
        transform=load(base/'project.json')['table_transform']
    else:
        initial_asset=base/'after.usda'
        transform=load(base/'project-prior.json')['table_transform']
    prior=load(base/'project-prior.json')['corners_base_m'];basis=axes(prior)
    model=TableQwen(ROOT/'config/gb10.toml');bench.guard=ClutterGuard(bench,run/'empty-rgb')
    bench.group='initial';bench.state=dict(action='observe',phase='initial');bench.timeline=[]
    bench.recorder=run/'frames';bench.recorder.mkdir();bench.next_frame=bench.elapsed_steps+100
    initial,poses=snapshot(bench,run/'initial');bench.guard.refresh(initial,poses,bench._encoders());bench.record();errors=[];frozen=None
    stop_reason='qwen_finish'
    for i in range(1,33):
        group=f'call-{i:02}';folder=run/group;folder.mkdir();bench.group=group
        pts,recs=collected(run);plane=plane_from(pts,recs);brackets=edge_intervals(pts,recs,basis)
        if frozen:plane=frozen['plane']
        candidates=model_input(bench,run,folder,prior,plane)
        if frozen and verdict(run,folder)['decision']=='stop':break
        state=dict(prior_corners_m=prior,plane=plane,contacts=[dict(xy_cm=(100*np.array(p['xy'])).round(2).tolist(),support=p['supported'],z_m=p['hit']['xyz'][2] if p['hit'] else None) for p in pts if 'm' not in p['key']],transitions=brackets,
            actions=[dict(request=r['request'],status=r.get('error',r.get('status','ok'))) for r in recs],errors=errors[-5:],rgb_edges={k:{a:b for a,b in v.items() if a!='stream'} for k,v in candidates.items()})
        prompt='''你负责自主测量带杂物的刚性矩形桌面。只看当前相机RGB（标定基座xy厘米网格为近似投影）、编码器和腕力。你不知道桌面偏差和物体摆放。自己决定是否换视角、在哪里按、在哪里跨边复测、何时结束。避免触碰和移动物品，观察遮挡，安全控制器可能拒绝目标或路径；收到拒绝自行选下一步。项目先验用于起点。手腕轴线与指尖边界有偏移，工具可达 |x|≤75，25≤y≤85，半径≤82cm。y增加向桌内。工具每次竖直下降，触点以力确认。
返回 action 为 measure 或 finish；parameters 是 JSON 字符串，reason 用中文给简短观测依据。measure 字段可选：{"look":[[x厘米,y厘米,倾角-60到60]],"press_cm":[[x,y],...],"brackets":[{"side":"front","a_cm":[x,y],"b_cm":[x,y],"precision_mm":5}]}。要先看图再决定就单独请求look；同时请求look和press则先看再执行你指定的点。至少三个分散且非共线的有效内点才能拟合平面。随后可用支撑/悬空二分确认边线，每个子点均受避障检查。不同点可批量。所有动作 x/y 都用厘米，1 米写作 100；状态中的平面和边线参数以米为单位。'''
        if with_wrist_stage:
            state['edge_routes']=frozen['edge_routes'] if frozen else edge_routes(prior,candidates,brackets,recs)
            prompt+='''\nedge_routes 是程序按当前线索计算的每边状态。needs_touch_attempt 表示可能够到，由你选安全位置跨边触测，允许先补拍。两端在包络内，分别放在候选边的内外。touch_inconclusive 表示已有未成功的尝试；优先换一个安全截面或视角复查，仍无可行方案时可结束并说明原因。outside_probe_envelope 表示先验和最长 RGB 线索超出跨边探测包络，可直接交给后续腕部补拍。touch_confirmed 的边用力确认的支撑过渡拟合。固定相机的 RGB 候选线用于寻找探测点。尚未触测确认的边由下一阶段主动换视角测量。
finish 格式：{"holdout_cm":[[x,y]],"holdout_brackets":[{"side":"front","a_cm":[x,y],"b_cm":[x,y],"precision_mm":5}],"limitations":"证据不足之处"}。'''
        else:
            prompt+='\nfinish 格式：{"edges":{"front":"touch/正确RGB候选ID/prior","left":"...","right":"...","back":"..."},"holdout_cm":[[x,y]],"holdout_brackets":[{"side":"front","a_cm":[x,y],"b_cm":[x,y],"precision_mm":5}],"limitations":"证据不足之处"}。'
        prompt+='\n请选择与训练不同的高度触点、不同横截面的独立边缘复验点（沿边相隔至少3cm）。几何先冻结，复验数据单独记录。'
        if frozen:
            prompt+='\n几何已经冻结。根据复验失败反馈独立选择新复验位置，使用finish并给出holdout_cm及holdout_brackets。或说明无法安全完成。'
        prompt+='\n'+json.dumps(rounded(state),ensure_ascii=False)
        for attempt in range(3):
            try:
                decision=request_model(model,folder,prompt,folder/'input.jpg');break
            except RuntimeError:
                if attempt==2:raise
                time.sleep(3)
        print(group,decision,flush=True)
        try:
            p,_=json.JSONDecoder().raw_decode(decision['parameters'].strip())
            if decision['action']=='measure' and not frozen:
                # Preserve every model request; explicitly requested views precede probes.
                batch=actions(p)
                batch.sort(key=lambda action: action['type']!='look')
                job=dict(actions=batch,plane=plane);dest=folder/'probes';dest.mkdir();save(dest/'job.json',job);collect(bench,dest,job);continue
            if decision['action']!='finish':raise ValueError('几何已冻结，请使用finish')
            if plane is None:
                if not pts:
                    errors.append('尚无有效触点。若安全观测受限，可在limitations说明。')
                save(run/'incomplete.json',dict(decision=decision,reason='insufficient plane evidence'));break
            h=actions(dict(press_cm=p.get('holdout_cm',[]),brackets=p.get('holdout_brackets',[]))) if p.get('holdout_cm') or p.get('holdout_brackets') else []
            independent(h,pts,recs,basis)
            if not frozen:
                if with_wrist_stage:
                    frozen=touch_fit(prior,plane,brackets,state['edge_routes'])
                else:
                    frozen=derive(prior,plane,p['edges'],candidates,brackets)
                frozen.update(limitations=p.get('limitations',''),decision=decision);save(run/'frozen-geometry.json',frozen)
                project_layer(run/'after.usda',initial_asset,affine(prior,frozen['fit_corners'])@np.array(transform))
            if not h:break
            bench.group=f'validation-{i:02}';dest=run/bench.group/'probes';dest.mkdir(parents=True);job=dict(plane=plane,actions=h);save(dest/'job.json',job);collect(bench,dest,job)
            held,hr=collected(run,True);held_edges=edge_intervals(held,hr,basis)
            if any(held_edges.values()) and any(r.get('point') and next(t['supported'] for t in held if t['id']==r['prefix']+r['point']) for r in hr):break
            errors.append(dict(validation=load(dest/'results.json'),status='缺少独立边界或高度复验；可以换安全位置或结束并明确无法复验。'))
        except (KeyError,ValueError,TypeError) as e:errors.append(str(e));save(folder/'error.json',str(e))
    else:
        stop_reason='call_limit'
    bench.group='end';bench.state=dict(action='observe',phase='end');bench.record();snapshot(bench,run/'end')
    save(run/'episode.json',dict(stop_reason=stop_reason,model=model.model,frames=len(bench.timeline),errors=errors,freeze_sha256=hashlib.sha256((run/'frozen-geometry.json').read_bytes()).hexdigest() if frozen else None))
