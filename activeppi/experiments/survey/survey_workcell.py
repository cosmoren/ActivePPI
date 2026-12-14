"""Qwen-driven illumination, rigid support and appearance survey of an empty UR5e workcell."""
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
from activeppi.table.surface_estimates import edge_candidates, lighting, material, plane_fit, project_plane

def schema(props):
    return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}
def integer(lo,hi):return {'type':'integer','minimum':lo,'maximum':hi}
text={'type':'string'}
xy={'x_cm':integer(-30,30),'y_cm':integer(32,72)}
angles={'azimuth_deg':integer(-180,180),'elevation_deg':integer(-20,88)}
surface={**xy,'tilt_deg':integer(-35,35)}
ACTIONS=[
 {'look':angles,'shadow':xy,'end_light':{**angles,'illumination_hypothesis':text,'uncertainty':text}},
 {'touch':xy,'edge':{'segment':integer(0,9)},'end_plane':{**xy,'boundary_summary':text}},
 {'photo':surface,'end_material':{**surface,'material':text,'roughness_initial':{'type':'number','minimum':0,'maximum':1},'uncertainty':text}}]
INSTRUCTIONS=[
 '环视上方及四周，估计可见亮区、方向、相对强度/颜色与可能光源，注意灰蓝天空或墙壁自身不能证明灯数。look 的方位0沿基座+x，90沿+y，仰角90朝天。shadow 把夹爪移到你选的区域上方，比较固定相机图里的阴影。end_light 说明假设和未知，并选择一个和已采视角部分重合但不同的留出方向作独立验证。',
 '估计刚性平面及边界。touch 按所选位置，下探时由腕力停止；使用分散且不共线的触点。edge 选固定墙相机图中真正的桌面边线编号，投影到已测平面。区分可触支持区和实际边缘；可在选中的可达边缘两侧试按以夹定边界。end_plane 选择与训练点分开的台面内复验触点，说明已确认及未知边界。',
 '以已测操作面为坐标，在支持多边形内用 photo 选择同一区域的不同腕部角度，保留重叠，估计纹理、表观颜色和材质。end_material 给出粗糙度候选与歧义，自选一个观察同一区域的新角度作独立复验。']
def board(items):
    canvas=Image.new('RGB',(3*320,((len(items)+2)//3)*263),'#202830')
    draw=ImageDraw.Draw(canvas)
    for i,(label,im) in enumerate(items):
        x=i%3*320;y=i//3*263
        canvas.paste(Image.fromarray(im).resize((320,240)),(x,y+22));draw.text((x+6,y+4),label,fill='white')
    return canvas

def run(b,model,out,limit,resume_plane=None):
    K=np.array(b.camera_config['camera2']['intrinsics_K'])
    K3=np.array(b.camera_config['camera3']['intrinsics_K'])
    write_json(out/'calibration.json',{'cameras':b.camera_config,'frame':'UR base, metres, z up','tool':'FK of both finger links and lowest calibrated robot fingertip vertex','camera_response':'SDK RGB8, uncalibrated radiance; no grey card'})
    history=[];views=[];touches=[];edges=[];samples=[];sky=[];report={};phase=0
    def capture(label):
        ims,T,s=b.sample()
        folder=out/label;folder.mkdir(exist_ok=True)
        for c,im in ims.items():Image.fromarray(im).save(folder/(c+'.png'))
        write_json(folder/'sensors.json',{'base_from_camera':{k:t.tolist() for k,t in T.items()},**s})
        frame={'id':label,'file':label+'/camera2.png','pose':T['camera2'].tolist()}
        return ims,T,frame
    ims,T,_=capture('initial')
    initial_wall=ims['camera3'].copy()
    fixed=initial_wall.copy()
    lines=edge_candidates(fixed)
    for i,(x,y,X,Y) in enumerate(lines):
        cv2.line(fixed,(x,y),(X,Y),(255,70,20),2)
        u,v=(x+X)//2,(y+Y)//2
        cv2.putText(fixed,str(i),(u,v-3),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),4)
        cv2.putText(fixed,str(i),(u,v-3),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,245,0),2)
    Image.fromarray(fixed).save(out/'boundary-candidates.png')
    state={}
    if resume_plane is not None:
        source=json.loads((resume_plane/'estimates.json').read_text())
        report={k:source[k] for k in ('illumination','plane')}
        touches=report['plane']['contacts']
        phase=2
        state['plane_z_eq_ax_by_c']=report['plane']['z_eq_ax_by_c']
        state['confirmed_contact_xyz_m']=[t['contact']['xyz'] for t in touches if t['contact']]
        write_json(out/'resume.json',{'sensor_estimates_from':str(resume_plane.resolve()),'new_calibration_phase':3})
    tips=lambda:[p['contact'] for p in touches if p['contact']]
    count=0
    while phase<3 and count<limit:
        count+=1
        folder=out/f'call-{count:02d}';folder.mkdir()
        options={**ACTIONS[phase],'insufficient':{'missing':text}}
        if phase==2:
            used={v['request'][2] for v in samples}
            choices=[i for i in range(-35,36) if i not in used]
            options['end_material']={k:v for k,v in options['end_material'].items() if k!='tilt_deg'}
            options['end_material']['new_validation_tilt_deg']={'type':'integer','enum':choices}
        layouts=[schema({'name':{'type':'string','enum':[n]},**props}) for n,props in options.items()]
        spec=schema({'tool':{'anyOf':layouts},'purpose':text})
        coef=plane_fit(tips())
        if phase==1 and coef is not None:
            from activeppi.experiments.survey.survey_boundary import candidates as support_lines
            proposed,_=support_lines(initial_wall,touches,K3,T['camera3'],coef)
            lines=[[*e['uv'][0],*e['uv'][1]] for e in proposed]
            fixed=initial_wall.copy()
            for i,(x0,y0,x1,y1) in enumerate(lines):
                cv2.line(fixed,(x0,y0),(x1,y1),(255,160,0),3)
                cv2.putText(fixed,str(i),((x0+x1)//2,(y0+y1)//2-5),cv2.FONT_HERSHEY_SIMPLEX,1,(255,230,0),2)
            Image.fromarray(fixed).save(out/'boundary-candidates.png')
        items=[('Fixed wall / edge candidate IDs' if phase==1 else 'Fixed wall',fixed if phase==1 else ims['camera3']),
               ('Live wrist',ims['camera2']),('Fixed front',ims['camera1'])]
        for v in views[-6:]:
            items.append((v['id'],np.array(Image.open(out/v['file']))))
        board(items).save(folder/'input.jpg',quality=92)
        coef=plane_fit(tips())
        candidates=[]
        if phase==1 and coef is not None:
            for i,(x,y,X,Y) in enumerate(lines):
                candidates.append({'id':i,'ends_xy_cm':[np.round(np.array(hit[:2])*100,1).tolist() if hit else None for hit in (project_plane([x,y],K3,T['camera3'],coef),project_plane([X,Y],K3,T['camera3'],coef))]})
        prompt=('你在真实运行的空工位仿真中自主调查环境。每次选择一个工具，自己决定往哪看、按哪里、何时测够。只依赖传感器及标定。'
                '目前的任务：'+INSTRUCTIONS[phase]+' 没有灰卡。end_* 的参数指定留出观测，该观测不会用于拟合。若确实无法完成，可用 insufficient 并说明。\n'+
                json.dumps({'stage':phase+1,'results':state,'boundary_candidates':candidates,'history':[{'tool':r['tool'],'result':r['result']} for r in history if r['stage']==phase+1]},ensure_ascii=False))
        write_json(folder/'request.json',{'text':prompt,'schema':spec,'image':'input.jpg'})
        for token_limit in (1000,2000):
            try:
                decision,response,_=model.structured_vision((folder/'input.jpg').read_bytes(),prompt,'survey_action',spec,max_tokens=token_limit)
                break
            except RuntimeError as err:
                if 'length' not in str(err) or token_limit==2000:raise
        write_json(folder/'response.json',response)
        a=decision['tool'];name=a['name'];label=f'{count:02d}-{name}';row={'call':count,'stage':phase+1,**decision}
        print('QWEN',label,a,flush=True)
        try:
            x=a.get('x_cm',0)/100;y=a.get('y_cm',50)/100
            tilt=a.get('new_validation_tilt_deg',a.get('tilt_deg'))
            if name=='insufficient':
                row['result']='Model stopped with unresolved evidence';history.append(row);break
            if name in ('look','end_light'):
                if name=='end_light' and (not sky or any(abs(a['elevation_deg']-f['el'])<2 and abs((a['azimuth_deg']-f['az']+180)%360-180)<3 for f in sky)):
                    raise ValueError('Independent view requires a new direction and at least one training image.')
                b.panorama(a['azimuth_deg'],a['elevation_deg'])
                ims,T,f=capture(label);f.update(az=a['azimuth_deg'],el=a['elevation_deg'])
                if name=='look':
                    sky.append(f);views.append(f);state['light_observations']=lighting(out,sky,K)
                else:
                    report['illumination']={**lighting(out,sky,K,f),'model_hypothesis':a['illumination_hypothesis'],'uncertainty':a['uncertainty'],'training_views':sky,'heldout_view':f}
                    phase+=1;views=[]
            elif name=='shadow':
                b.reset_view();before,_,_=capture(label+'-without-hover')
                b.surface_view(x,y,0)
                ims,T,f=capture(label)
                board([('Wall / initial',before['camera3']),('Wall / hover',ims['camera3']),('Wrist',ims['camera2'])]).save(out/(label+'.jpg'))
                views.extend([{'id':label+' wall before','file':label+'-without-hover/camera3.png'},{'id':label+' wall after','file':label+'/camera3.png'}])
            elif name in ('touch','end_plane'):
                if name=='end_plane':
                    if coef is None:raise ValueError('Plane undefined; three separated noncollinear contacts needed.')
                    if any(np.hypot(x-p['requested_xy_m'][0],y-p['requested_xy_m'][1])<.025 for p in touches):raise ValueError('Holdout must be away from training locations')
                obs=b.press(x,y);write_json(folder/'press.json',obs)
                compact={k:v for k,v in obs.items() if k!='trace'}
                ims,T,_=capture(label)
                if name=='touch':
                    touches.append(compact);state['presses']=touches
                    plane=plane_fit(tips())
                    if plane is not None:state['plane_z_eq_ax_by_c']=plane.tolist()
                else:
                    c=obs['contact']
                    error=abs(c['xyz'][2]-coef@[c['xyz'][0],c['xyz'][1],1])*1000 if c else None
                    report['plane']={'z_eq_ax_by_c':coef.tolist(),'contacts':touches,'heldout':compact,'heldout_abs_error_mm':error,
                                     'visual_edges':edges,'boundary_summary':a['boundary_summary']};phase+=1;views=[]
            elif name=='edge':
                if coef is None:raise ValueError('Need fitted plane for metric edge projection')
                if a['segment']>=len(lines):raise ValueError('Line index unavailable')
                x1,y1,x2,y2=lines[a['segment']]
                ends=[project_plane(v,K3,T['camera3'],coef) for v in ([x1,y1],[x2,y2])]
                if not all(ends):raise ValueError('Edge rays do not intersect observed plane')
                e={'segment':a['segment'],'uv':[[x1,y1],[x2,y2]],'base_xyz_m':ends,'source':'initial/camera3.png'}
                edges.append(e);state['selected_edges']=edges
            elif name in ('photo','end_material'):
                if name=='end_material' and (len(samples)<2 or any((x,y,tilt)==tuple(v['request']) for v in samples)):
                    raise ValueError('Multi-view texture requires two training images and a distinct held-out pose')
                b.surface_view(x,y,tilt)
                ims,T,f=capture(label);f['request']=[x,y,tilt]
                if name=='photo':
                    samples.append(f);views.append(f)
                else:
                    report['material']={**material(out,samples,f,K,coef,tips(),a['roughness_initial']),
                                        'material_hypothesis':a['material'],'roughness_initial':a['roughness_initial'],
                                        'uncertainty':a['uncertainty'],'training_views':samples,'heldout_view':f};phase+=1
            row['result']='ok'
        except ValueError as exc:
            row['result']=str(exc)
        history.append(row)
        write_json(out/'actions.json',history)
        write_json(out/'estimates.json',report)
    write_json(out/'actions.json',history)
    status='qwen_finished' if phase==3 else ('qwen_insufficient' if history[-1]['tool']['name']=='insufficient' else 'resource_limit')
    write_json(out/'result.json',{'status':status,'actions':len(history),'completed_stages':phase,'model':model.model,'estimates':report})
    return 0 if phase==3 else 2

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=Path);ap.add_argument('--gpu',type=int,default=1)
    ap.add_argument('--max-actions',type=int,default=40);ap.add_argument('--resume-plane-run',type=Path,help='Start an independent material session using previously recorded sensor-only plane contacts.');args=ap.parse_args()
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(DEFAULT_WORKCELL))
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':args.gpu,'physics_gpu':args.gpu,'multi_gpu':False})
    code=1
    try:
        from activeppi.robot.surface_motion import SurfaceBench
        b=SurfaceBench()
        try:
            model=GB10(ROOT/'config/gb10.toml')
            code=run(b,model,out,args.max_actions,args.resume_plane_run)
            if code==0 and args.resume_plane_run is None:
                from activeppi.experiments.survey.survey_boundary import run as check_boundary
                dest=out/'boundary-check';dest.mkdir()
                boundary_finished=check_boundary(b,out,dest,model)
                from activeppi.experiments.survey.survey_review import review
                review(out,None)
                if not boundary_finished:code=2
        finally:b.close()
    except Exception as exc:
        code=1
        traceback.print_exc();write_json(out/'error.json',{'message':str(exc)})
    finally:app.close(exit_code=code)
    return code
if __name__=='__main__':sys.exit(main())
