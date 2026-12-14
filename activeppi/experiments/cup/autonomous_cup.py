"""Run Qwen's tool loop against a project cup and a four-photo case-01 capture."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np
from scipy.optimize import lsq_linear

from activeppi.experiments.cup.case01_blind_fit import compare, obj, plate_mask, read, rgb, sheet, write
from activeppi.experiments.cup.case01_capture import BATCH
from activeppi.experiments.cup.case01_select_fit import digest, verify
from activeppi.experiments.cup.cup_asset import BOUNDS, build
from activeppi.experiments.cup.measure_cup_rim import measure
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT

TASK = '根据四张传感器照片校准项目杯子的几何和材质，自行决定如何操作、选用哪版以及何时结束，说明局限。'
TOOLS = {
    'inspect': '查看选定版本的四视角对照及其参数。',
    'measure_rim': '从已采集的两张腕部 RGB、相机标定和初始桌面摆位估计杯口直径和高度。',
    'measure_color': '对选定项目材质的三个线性反照率通道做有限差分渲染，输出 RGB 残差及可选的局部拟合估计。',
    'edit': '从选定版本派生资产，提交要替换的绝对参数。程序写入 USD 并以四个视角渲染，回传照片对照和误差。',
    'finish': '选择已有版本作为最终资产，说明选版和停止的依据。有证据不足的部分可明确记录。',
}

def tool_schema(versions):
    version={'type':'string','enum':list(versions)}
    actions=[]
    for name in TOOLS:
        fields={'name':{'type':'string','enum':[name]}}
        if name!='measure_rim':
            fields['version']=version
        if name=='edit':
            props={k:{'type':'number','minimum':lo,'maximum':hi} for k,(lo,hi) in BOUNDS.items()}
            props['albedo_linear_rgb']={'type':'array','items':{'type':'number','minimum':0,'maximum':1},
                                        'minItems':3,'maxItems':3}
            fields['parameters']={'type':'object','properties':props,'minProperties':1,'additionalProperties':False}
        actions.append(obj(fields))
    return obj({'tool':{'anyOf':actions},'note':{'type':'string'}})

def render(capture,versions,gpu,folder,background=None):
    cmd=[sys.executable,'-m','activeppi.experiments.cup.case01_render_assets',str(capture),*map(str,versions),'--gpu',str(gpu)]
    if background is not None:
        cmd+=['--background',str(background)]
    with (folder/'render.log').open('w') as log:
        subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=360)

def compare_version(out,capture,version):
    stats,pairs=compare(out,capture,version)
    originals=[rgb(capture/p['path']) for p in read(capture/'photos.json')]
    sheet([('Sensor full frame',originals),('Sensor crop',[a for a,b in pairs]),
           ('Project '+version.name,[b for a,b in pairs])],version/'input.png')
    return stats

def measure_color(folder,version,capture,gpu):
    params=read(version/'params.json')
    base=np.array(params['albedo_linear_rgb'],dtype=float)
    steps=np.where(base<=.85,.15,-.15)
    reference=folder/'reference'
    reference.mkdir()
    shutil.copyfile(version/'cup.usdc',reference/'cup.usdc')
    probes=[]
    for i,c in enumerate('rgb'):
        path=folder/c
        path.mkdir()
        color=base.copy()
        color[i]+=steps[i]
        build(path/'cup.usdc',{**params,'albedo_linear_rgb':color.tolist()})
        probes.append(path)
    render(capture,[reference,*probes],gpu,folder,folder/'plates')
    slopes=[]; errors=[]
    for p,stats in zip(read(capture/'photos.json'),read(version/'fit.json')['views'],strict=True):
        name=Path(p['path']).name
        obs=rgb(capture/p['path'])
        project=rgb(reference/'render'/name)
        plate=rgb(folder/'plates'/name)
        box=stats['roi_xywh_px']
        common=plate_mask(obs,plate,box)&plate_mask(project,plate,box)
        core=cv2.erode(common,np.ones((17,17),np.uint8))>0
        if core.sum()<200:
            raise ValueError('Insufficient overlapping cup pixels for a color probe')
        def delta(im):
            return np.median(im[core].astype(float)-project[core],axis=0)
        slopes.append(np.column_stack([delta(rgb(path/'render'/name))/s for path,s in zip(probes,steps)]))
        errors.append(delta(obs))
    fit=lsq_linear(np.vstack(slopes),np.concatenate(errors),bounds=(-base,1-base))
    return {'linear_rgb_estimate':(base+fit.x).round(3).tolist(),'sensor_minus_render_rgb8':np.array(errors).tolist(),
            'local_jacobians':np.round(slopes,2).tolist(),'probe_steps':steps.tolist(),
            'assumptions':'Fixed geometry and all other material parameters, local linearization on overlapping cup pixels.'}

def run(args):
    capture=args.capture.resolve()
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    before=out/'before'
    before.mkdir()
    initial=read(args.prior_params)
    write(before/'params.json',initial)
    build(before/'cup.usdc',initial)
    model=GB10(ROOT/'config/gb10.toml')
    manifest={'task':args.task,'model':model.model,'revision':model.revision,'max_calls':args.max_calls,
              'photo_sha256':{p['path']:digest(capture/p['path']) for p in read(capture/'photos.json')},
              'prior_parameters':initial,'tool_catalog':TOOLS,
              'program_sha256':{p:digest(Path(__file__).with_name(p)) for p in ['autonomous_cup.py','cup_asset.py','case01_render_assets.py',
                                                          'case01_blind_fit.py','measure_cup_rim.py']}}
    write(out/'manifest.json',manifest)
    render(capture,[before],args.gpu,out,out/'plates')
    fit=compare_version(out,capture,before)
    versions={}
    def register(name,fit):
        versions[name]={'parameters':read(out/name/'params.json'),'rgb_mae':fit['mean_rgb_mae_roi'],
                        'approx_mask_iou':fit['mean_silhouette_iou_est'],'asset_sha256':verify(out/name)}
    register('before',fit)
    current='before'
    history=[]
    selected=None
    status='call_limit'
    measurements={}
    for index in range(1,args.max_calls+1):
        turn=out/f'call-{index:02d}'
        turn.mkdir()
        prompt=('你是此程序的资产校准决策者。每次选择一个工具并简短说明用途。编辑参数以毫米、线性 RGB 和 0–1 材质权重表示；'
                '杯底直径小于杯口直径。对照图依次为原照全景、原照局部、所查看的项目渲染局部。'
                '每列视角固定。局部 RGB 误差越低越接近，背景差分轮廓 IoU 是近似值。\n'+
                json.dumps({'user_task':args.task,'tools':TOOLS,'viewing':current,'versions':versions,
                            'current_view_measurements':read(out/current/'fit.json')['views'],
                            'tool_measurements':measurements,'actions':history},ensure_ascii=False))
        schema=tool_schema(versions)
        shutil.copyfile(out/current/'input.png',turn/'input.png')
        write(turn/'request.json',{'text':prompt,'image':'input.png','schema':schema})
        for attempt in range(2):
            try:
                decision,response,_=model.structured_vision((turn/'input.png').read_bytes(),prompt,'tool_call',schema,max_tokens=1100)
                break
            except (RuntimeError,subprocess.TimeoutExpired):
                if attempt: raise
                time.sleep(2)
        write(turn/'response.json',response)
        action=decision['tool']
        name=action['name']
        target=action.get('version',current)
        entry={'call':index,**decision}
        history.append(entry)
        print(f'Qwen call {index}: {name} ({target})',flush=True)
        try:
            if name=='finish':
                status='qwen_finished'
                selected=target
            elif name=='inspect':
                current=target
            elif name=='edit':
                candidate={**versions[target]['parameters'],**action['parameters']}
                if candidate in [v['parameters'] for v in versions.values()]:
                    raise ValueError('This exact parameter set already exists. Select its version to inspect it.')
                new_name=f'v{index:02d}'
                folder=out/new_name
                folder.mkdir()
                build(folder/'cup.usdc',candidate)
                write(folder/'params.json',candidate)
                render(capture,[folder],args.gpu,folder)
                register(new_name,compare_version(out,capture,folder))
                current=new_name
                entry['created']=new_name
            else:
                key='rim' if name=='measure_rim' else 'color@'+target
                if key not in measurements:
                    if name=='measure_rim':
                        cfg=read(BATCH/'workcell/ur5e_workcell/configs/cameras.json')
                        observation=measure(capture,capture/'photos',cfg)
                    else:
                        observation=measure_color(turn,out/target,capture,args.gpu)
                    measurements[key]=observation
                entry['observation']=key
                write(turn/'observation.json',measurements[key])
        except (ValueError,subprocess.SubprocessError) as error:
            entry['tool_error']=str(error)
        write(out/'decisions.json',history)
        if selected is not None: break
    result={'status':status,'selected':selected,'calls':len(history),'versions':versions,'model':model.model}
    if selected:
        _,initial_images=compare(out,capture,before)
        _,final_images=compare(out,capture,out/selected)
        sheet([('Sensor',[a for a,b in final_images]),('Before',[b for a,b in initial_images]),
               ('Qwen / '+selected,[b for a,b in final_images])],out/'comparison.jpg')
        result.update(asset=selected+'/cup.usdc',stop_note=history[-1]['note'],
                      changes={k:[old,versions[selected]['parameters'][k]] for k,old in initial.items()
                               if old!=versions[selected]['parameters'][k]})
    write(out/'result.json',result)
    return 0 if selected else 2

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--prior-params',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--task',default=TASK)
    ap.add_argument('--gpu',type=int,default=1)
    ap.add_argument('--max-calls',type=int,default=20,help='Resource ceiling; reaching it records an unfinished run.')
    args=ap.parse_args()
    if args.max_calls<1: ap.error('--max-calls must be positive')
    return run(args)
if __name__=='__main__':sys.exit(main())
