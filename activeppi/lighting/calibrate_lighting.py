"""Blind RGB-only lighting calibration with Qwen-selected observations and rendering experiments."""
import argparse
import copy
import json
from pathlib import Path
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image

from activeppi.files import load, save, sheet
from activeppi.lighting.lighting_render import invoke_renderer
from activeppi.models.gb10 import LocalQwen
from activeppi.paths import DEFAULT_WORKCELL, ROOT


def metrics(rendered, observed, *, clear_wrist=False):
    with Image.open(rendered) as a, Image.open(observed) as b:
        x, y = (np.asarray(im, dtype=np.float32) for im in (a,b))
    diff = x-y
    if clear_wrist:
        mask_path=Path(observed).parent/'wrist-clear.png'
        if mask_path.is_file():
            with Image.open(mask_path) as mask:
                diff=diff[np.asarray(mask)>0]
        else:
            diff=diff[12:285,12:628]
    diff=diff.reshape(-1,3)
    return {'mae':round(float(np.abs(diff).mean()),3),
            'signed_rgb':np.round(diff.mean(axis=0).astype(float),2).tolist()}


def gain_change(state, names, log_rgb):
    """Apply a radiance gain per RGB channel, normalizing USD color's largest component to one."""
    state = copy.deepcopy(state)
    for lamp in names:
        old = state[lamp]
        rgb = np.array(old['color'])*np.exp(log_rgb)
        power = float(np.max(rgb))
        state[lamp] = {'color':(rgb/power).tolist(),'intensity':old['intensity']*power}
    return state


def power_change(state,names,scale):
    state=copy.deepcopy(state)
    for name in names:
        state[name]['intensity']*=float(scale)
    return state


def channel(view):
    return 'camera3' if view=='home' else 'camera2'


def clear_bins(sensor_root,view):
    path=sensor_root/'observations'/view/'wrist-clear.png'
    if not path.exists():
        return None
    mask=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)[12:285,12:628].astype('float32')/255
    return cv2.resize(mask,(64,48),interpolation=cv2.INTER_AREA)>.99999


def pixels(run, version, views, *, clear_wrist=False, sensor_root=None):
    blocks=[]
    for view in views:
        a = cv2.imread(str(run/version/view/(channel(view)+'.png')))
        if a is None:
            raise ValueError('Missing RGB for '+view)
        if clear_wrist and channel(view)=='camera2':
            a=a[12:285,12:628]
        small=cv2.resize(a[:,:,::-1],(64,48),interpolation=cv2.INTER_AREA)
        if clear_wrist and channel(view)=='camera2':
            keep=clear_bins(sensor_root or run,view)
            if keep is not None:
                small=small[keep]
        blocks.append(small.astype('float64').ravel())
    values=np.concatenate(blocks)
    if not values.size:raise ValueError('No unobstructed pixels in the selected views')
    return values


def groups_from(request, state):
    names = set(state)
    groups = [sorted(names) if g==['*'] else g for g in request]
    flat = [name for group in groups for name in group]
    if not groups or not all(groups) or not set(flat)<=names or len(flat)!=len(set(flat)):
        raise ValueError('Use nonempty disjoint groups of current project lights or [["*"]].')
    return groups


def fit(run, folder, views, state, groups, freedom):
    # Every derivative comes from a rendered project probe. The only target is sensor RGB.
    axes = np.eye(3) if freedom=='rgb' else np.ones((1,3))
    directions = [(group,axis) for group in groups for axis in axes]
    probe_step = .14
    probes={'center':state}
    for i,(group,axis) in enumerate(directions):
        probes[f'p{i}']=(power_change(state,group,np.exp(probe_step)) if freedom=='power' else gain_change(state,group,probe_step*axis))
    jobs=folder/'probes'
    invoke_renderer(jobs,jobs,views,probes,sensor_root=run)
    clear_wrist=(run/'wrist-survey').is_dir()
    center=pixels(jobs,'center',views,clear_wrist=clear_wrist,sensor_root=run)
    target=pixels(run,'observations',views,clear_wrist=clear_wrist)
    residual=target-center
    jac=np.column_stack([(pixels(jobs,f'p{i}',views,clear_wrist=clear_wrist,sensor_root=run)-center)/probe_step for i in range(len(directions))])
    weight=np.sqrt(np.minimum(1,24/np.maximum(abs(residual),1)))
    weighted=jac*weight[:,None]
    gram=weighted.T@weighted
    damping=max(1.,np.max(np.diag(gram))*.0003)
    step=np.linalg.solve(gram+np.eye(len(directions))*damping,weighted.T@(weight*residual))
    step=np.clip(step,-.65,.65)
    trials={}
    for label,fraction in [('full',1),('half',.5)]:
        candidate=state
        for (group,axis),amount in zip(directions,step):
            candidate=(power_change(candidate,group,np.exp(amount*fraction)) if freedom=='power'
                       else gain_change(candidate,group,axis*amount*fraction))
        trials[label]=candidate
    jobs2=folder/'trials'
    invoke_renderer(jobs2,jobs2,views,trials,sensor_root=run)
    losses={k:float(np.mean(abs(pixels(jobs2,k,views,clear_wrist=clear_wrist,sensor_root=run)-target))) for k in trials}
    losses['center']=float(np.mean(abs(residual)))
    best=min(losses,key=losses.get)
    save(folder/'fit.json',{'groups':groups,'freedom':freedom,'views':list(views),'log_steps':step.tolist(),'losses':losses,'accepted':best,'clear_wrist_region':clear_wrist})
    return state if best=='center' else trials[best]


def assess(run, version, views):
    return {view:metrics(run/version/view/(channel(view)+'.png'),run/'observations'/view/(channel(view)+'.png')) for view in views}


def save_project(run, label, lights):
    from pxr import Gf
    sys.path.insert(0,str(DEFAULT_WORKCELL))
    from ur5e_workcell.scene import compose_scene
    path=run/(label+'.usda')
    if path.exists():return
    stage=compose_scene(path,[])
    if (run/'project-prior.json').is_file():
        from activeppi.table.table_geometry import apply_table_matrix
        apply_table_matrix(stage,load(run/'project-prior.json')['table_transform'])
    for name,val in lights.items():
        prim=stage.GetPrimAtPath('/World/Workcell/Lighting/'+name)
        prim.GetAttribute('inputs:intensity').Set(val['intensity'])
        prim.GetAttribute('inputs:color').Set(Gf.Vec3f(*val['color']))
    stage.GetRootLayer().Save()


def report(run,before,selected,version,views,history,decision):
    invoke_renderer(run,run/'final-render',{'home':{'type':'home'},'overview':{'type':'overview'}},{'after':selected})
    stats={}
    for view,camera,file in [('overview','camera3','whole-table'),('home','camera1','heldout-camera1'),('home','camera3','camera3')]:
        items=[(title,run/name/view/(camera+'.png')) for name,title in [('before','项目侧 · 校准前'),('after','项目侧 · Qwen 校准后'),('observations','假真机 · 同视角原始 RGB')]]
        sheet([items],run/(file+'.png'),640)
        stats[file]={}
        for name,index in [('before',0),('after',1)]:
            stats[file][name]=metrics(items[index][1],items[2][1])
            def pose(version):
                return load(run/version/view/'sensors.json')['base_from_camera'][camera]
            if not np.allclose(pose(name),pose('observations'),atol=1e-5):raise RuntimeError('Camera pose mismatch')
    for label,state in [('before',before),('after',selected)]:save_project(run,label,state)
    save(run/'result.json',{'model':load(run/'call-01'/'response.json')['model'],'selection':decision,'chosen_version':version,
         'before':before,'after':selected,'observed_views':views,'actions':history,'validation':stats,
         'metric':'Full RGB-frame MAE, 8-bit code values. Overview and camera1 withheld until finish. Overview is a dedicated evaluation RGB viewpoint in the unmodified sensor workcell.'})


def run_loop(run, wrist_first=False):
    model=LocalQwen(ROOT/'config/gb10.toml')
    before=load(run/'initial-lights.json')
    views={'home':{'type':'home'}};versions={'before':before};latest='before';history=[]
    survey_data=None
    fixed_scan=False
    associations=[]
    adjustable=before
    if wrist_first:
        from activeppi.lighting.wrist_light_survey import identify_sources
        from activeppi.lighting.robot_sky import LEGACY, PATTERN, survey
        survey_data=survey(run)
        fixed_scan=survey_data.get('pattern') in (PATTERN,LEGACY)
        observed=list(survey_data['views'])
        if fixed_scan:
            from activeppi.lighting.hemisphere_map import match_project_lights
            save_project(run,'before',before)
            angular=survey_data['angular']
            labels=identify_sources(run,angular['sources'],model)
            associations=match_project_lights(run/'before.usda',angular,before)
            for src in associations:
                src['appearance']=labels[src['id']]
                if src['appearance']['kind'] not in ('lamp','window','sky'):
                    src['project_light']=None
            matched={s['project_light'] for s in associations if s['project_light']}
            adjustable={k:before[k] for k in before if k in matched} if matched else before
            save(run/'wrist-survey/project-associations.json',dict(sources=associations,
                adjustable_lights=list(adjustable),mode='direction_matches' if matched else 'project_prior_only'))
            # Keep the model context bounded even when the scan has many raw
            # frames. Include source evidence plus evenly spaced scan views.
            observed=[key for key in observed if (keep:=clear_bins(run,key)) is None or keep.any()]
            anchors=[s['evidence_views'][0] for s in associations if s['evidence_views']]
            general=[observed[i] for i in np.linspace(0,len(observed)-1,min(8,len(observed)),dtype=int)]
            observed=[k for k in dict.fromkeys(anchors+general) if k in observed]
        views.update({k:survey_data['views'][k] for k in observed})
    schema={'type':'object','properties':{'action':{'type':'string','enum':['look','table','fit','edit','finish']},'parameters':{'type':'string'},'evidence':{'type':'string'}},'required':['action','parameters','evidence'],'additionalProperties':False}
    if fixed_scan:
        schema['properties']['action']['enum']=['fit','edit','finish']
    for i in range(1,31):
        f=run/f'call-{i:02}';f.mkdir(exist_ok=True)
        if (f/'checkpoint.json').exists():
            cp=load(f/'checkpoint.json');latest=cp['latest'];views=cp['views'];versions=cp['versions'];history=cp['history'];continue
        missing={v:cmd for v,cmd in views.items() if not (run/latest/v/(channel(v)+'.png')).exists()}
        if missing:invoke_renderer(run,f/'render-current',missing,{latest:versions[latest]})
        display=list(dict.fromkeys(['home',*list(views)[-2:]]))
        sheet([[(v+' 项目侧',run/latest/v/(channel(v)+'.png')),(v+' 假真机 RGB',run/'observations'/v/(channel(v)+'.png'))] for v in display],f/'input.jpg',400)
        state={'current':latest,'views':views,'sensor_comparison':assess(run,latest,views),'project_lights':versions[latest],'history':history[-12:],'available_versions':list(versions)}
        if survey_data:
            state['clear_scene_rgb'] = {v:metrics(run/latest/v/'camera2.png',run/'observations'/v/'camera2.png',clear_wrist=True) for v in views if v!='home'}
            state['comparable_version_errors']={}
            for label in versions:
                keys=[v for v in survey_data['views'] if (run/label/v/'camera2.png').exists()]
                clean=[metrics(run/label/v/'camera2.png',run/'observations'/v/'camera2.png',clear_wrist=True)['mae'] for v in keys]
                if clean:
                    state['comparable_version_errors'][label]={'mean_wrist_clear_MAE':round(float(np.mean(clean)),3),'views':len(clean),'fixed3_MAE':assess(run,label,['home'])['home']['mae']}
            state['clear_scene_note']='腕部整帧含夹爪和支架。clear_scene_rgb 单独给出相机中用于环视方向图的环境区域（x 12..627, y 12..284；有连杆遮挡掩膜时同时排除）；请结合两种测量自行判断。后续环境光拟合采用该腕部区域及所选固定相机整帧。'
            state['history']=[{k:v for k,v in rec.items() if k!='result'} for rec in history[-8:]]
        prompt='''你是负责校准本工位照明的 Qwen。只有假真机相机 RGB、标定和编码器可作观测。与对应姿态的项目渲染对比，决定往哪看、是否补拍、如何调整灯、何时停止。未知偏差，不改材质/相机。光源清单是当前项目的可调参数。留出固定机位和整桌全景用于结束后独立评分。图左项目，右传感器；signed_rgb 是项目减传感器的平均码值。请自行选择一个动作，parameters 为 JSON 对象的字符串，evidence 为简短公开依据。
look: {"azimuth":度数,"elevation":度数} 用腕部环视，可看四周及上方；table: {"x_cm":基座x,"y_cm":基座y,"tilt":腕部倾角} 观察桌面。若重复会提示已有观测。
fit: {"base":"已渲染版本","groups":[["灯名",...],...],"freedom":"rgb或power","views":["已采集的视角名",...]}。你定拟合哪几组灯与哪些视角，工具在项目副本做有限差分重渲染，以观测 RGB 作目标执行一轮逆渲染，回报实际误差。每组共享一组增益。单组 ["*"] 表示全部一起调；也能分灯或仅调某灯。rgb 调能量和色度，power 只调强度。
edit: {"base":"版本","lights":["灯名",...],"gain":[线性R,G,B乘数]} 直接试你指定的参数，灯名可为 "*"。finish: {"version":"已渲染版本","reason":"停止/是否补拍的理由和仍有的歧义"}。按观测决定是否需要继续。\n'''+json.dumps(state,ensure_ascii=False)
        if fixed_scan:
            state['angular_sources']=associations
            state['adjustable_lights']=list(adjustable)
            prompt=('固定腕部扫描已完成。现在只用已采视角和项目重渲染优化灯强，锁定灯的位置和颜色。'
                    'angular_sources是观测到的亮区方向与项目灯的候选对应，未匹配者保留待测。'
                    '列表为空时仅能估计项目已有光照，不能据此确认灯的数量。'
                    'fit的parameters为JSON字符串，含base、groups（灯名数组的数组，[["*"]]为全部可调灯）、'
                    'freedom固定为power、views为已采视角名，含至少一个腕部视角。'
                    'edit含base、lights、gain（一个正数或三个相同乘数）。finish含version及reason。'
                    '由你选择强度试验、拟合视角及停止时机。\n'+json.dumps(state,ensure_ascii=False))
        elif survey_data:
            prompt+='\n主动环视已完成。你自己的腕部观测总结：'+json.dumps(survey_data['decision'],ensure_ascii=False)+'。基于这些真实腕部图像决定采用哪些视角拟合；至少纳入一个实际腕部视角，可同时纳入固定机位。单色墙面或天空的亮度与入射光不同，请保留不确定性。'
        save(f/'request.json',{'text':prompt,'image':'input.jpg','schema':schema})
        if (f/'decision.json').exists():dec=load(f/'decision.json')
        else:
            dec,response,_=model.structured_vision((f/'input.jpg').read_bytes(),prompt,'calibrate_lights',schema,max_tokens=2800)
            response['choices'][0]['message'].pop('reasoning',None)
            save(f/'response.json',response);save(f/'decision.json',dec)
        action=dec['action'];rec={'call':i,**dec}
        try:
            p,end=json.JSONDecoder().raw_decode(dec['parameters'].strip())
            if dec['parameters'].strip()[end:].strip(' }'):raise ValueError('Invalid trailing characters')
            if action=='finish':
                v=p['version'];report(run,before,versions[v],v,views,history+[rec],dec);return
            if action in ('look','table'):
                if fixed_scan:raise ValueError('Fixed sensor scan is complete')
                if action=='look':
                    cmd=dict(type='look',azimuth=float(p['azimuth']),elevation=float(p['elevation']))
                    if not (-360<=cmd['azimuth']<=360 and -70<=cmd['elevation']<=90):raise ValueError('Outside wrist look range')
                else:
                    cmd=dict(type='table',**{k:float(p[k]) for k in ('x_cm','y_cm','tilt')})
                    if not (-30<=cmd['x_cm']<=30 and 35<=cmd['y_cm']<=75 and -60<=cmd['tilt']<=60):raise ValueError('Outside wrist tabletop range')
                if cmd in views.values():raise ValueError('This viewpoint already exists')
                key=f'view{i}';observe={key:cmd}
                invoke_renderer(run,f/'sensor-capture',observe)
                views[key]=cmd
            else:
                base=versions[p['base']]
                if action=='fit':
                    use={k:views[k] for k in p['views']}
                    if not use or p['freedom'] not in ('rgb','power'):raise ValueError('Select views and valid freedom')
                    if wrist_first and not any(k in survey_data['views'] for k in use):
                        raise ValueError('Include wrist RGB acquired during the survey in the fit.')
                    if fixed_scan and p['freedom']!='power':raise ValueError('Use power for fixed-direction intensity fitting')
                    state=fit(run,f,use,base,groups_from(p['groups'],adjustable),p['freedom'])
                else:
                    ids=groups_from([p['lights']],adjustable)[0];gain=np.array(p['gain'],dtype=float)
                    if fixed_scan:
                        if gain.ndim==0:gain=np.repeat(gain,3)
                        if gain.shape!=(3,) or not np.all(gain==gain[0]):raise ValueError('Use one scalar intensity gain')
                    if gain.shape!=(3,) or not np.all((gain>=.2)&(gain<=5)):raise ValueError('Expected RGB factors in [0.2,5]')
                    state=power_change(base,ids,gain[0]) if fixed_scan else gain_change(base,ids,np.log(gain))
                name=f'v{i}';invoke_renderer(run,f/'verify',views,{name:state})
                latest=name;versions[name]=state;rec['result']=assess(run,latest,views)
        except (ValueError,KeyError,TypeError) as exc:rec['error']=str(exc)
        except subprocess.CalledProcessError:
            if action not in ('look','table'):raise
            log=(f/'sensor-capture'/'render.log').read_text()
            if 'ValueError:' not in log:raise
            rec['error']=log[log.rindex('ValueError:'):].splitlines()[0]
        history.append(rec);save(f/'checkpoint.json',dict(views=views,versions=versions,latest=latest,history=history))
    raise RuntimeError('Resource cap reached without a Qwen stop decision')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--wrist-first',action='store_true')
    modes.add_argument('--prepare-project',action='store_true',
                       help='write the initial project USD from the saved prior')
    args=parser.parse_args()
    run=args.run.resolve()
    if args.prepare_project:
        save_project(run,'before',load(run/'project-prior.json')['lights'])
    else:
        run_loop(run,args.wrist_first)
