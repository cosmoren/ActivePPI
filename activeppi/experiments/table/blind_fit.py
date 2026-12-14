"""Early blind tabletop calibration using saved RGB and guarded probes."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from activeppi.files import load, save, sheet
from activeppi.paths import DEFAULT_WORKCELL, ROOT
from activeppi.table.table_edges import axes, lines, panel
from activeppi.table.touch import (
    TableQwen, actions, collected, derive, edge_intervals, plane_from, request_model, rounded,
)


def run_probes(folder, actions, plane):
    folder.mkdir(parents=True,exist_ok=True)
    job={'actions':actions,'plane':plane}
    if (folder/'complete').exists():
        if load(folder/'job.json')!=job:raise RuntimeError('Cached probe batch differs from this request')
        return
    save(folder/'job.json',job)
    with (folder/'render.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-m','activeppi.table.table_probe',str(folder)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)


def visual(run,folder,prior,plane):
    cfg=load(DEFAULT_WORKCELL/'ur5e_workcell/configs/cameras.json')
    candidates={};images=[]
    for key,view,cam in [('O','overview','camera3'),('F','home','camera1')]:
        base=run/'observations'/view
        raw=np.asarray(Image.open(base/(cam+'.png')).convert('RGB'))
        pose=np.array(load(base/'sensors.json')['base_from_camera'][cam])
        K=np.array(cfg[cam]['intrinsics_K'])
        found=lines(raw,K,pose,plane,prior,key) if plane is not None else {}
        candidates.update(found)
        file=folder/(key+'-lines.png');panel(raw,found).save(file);images.append(file)
    return candidates,images


def search(run):
    model=TableQwen(ROOT/'config/gb10.toml')
    prior=load(run/'project-prior.json')['corners_base_m']
    for i in range(2,31):
        folder=run/f'call-{i:02}';folder.mkdir(exist_ok=True)
        if (folder/'outcome.json').exists() and load(folder/'outcome.json').get('error')!="'bracket'":
            continue
        points,recs=collected(run);plane=plane_from(points,recs)
        candidates,imgs=visual(run,folder,prior,plane)
        brackets=edge_intervals(points,recs,axes(prior))
        save(folder/'visual-lines.json',candidates)
        extra=[(r['prefix'],run/r['prefix']/'probes'/r['image']) for r in recs if 'image' in r]
        rows=[[('假真机 · 俯视 RGB',run/'observations/overview/camera3.png'),('RGB 候选线 O',imgs[0])],
              [('固定相机 1 · RGB 候选线 F',imgs[1]),extra[-1] if extra else ('项目侧整桌先验',run/'before/overview/camera3.png')]]
        sheet(rows,folder/'input.jpg',490)
        detail=[{'cmd_cm':(np.array(p['xy'])*100).round(1).tolist(),'height_m':p['hit']['xyz'][2] if p['hit'] else None,'support':p['supported']} for p in points if 'm' not in p['key']]
        feedback=[{'request':r['request'],'status':r.get('status',r.get('error','done'))} for r in recs if r.get('error') or r['request']['type']=='bracket']
        history=[load(f) for f in sorted(run.glob('call-*/outcome.json')) if 'error' in load(f)]
        state=dict(prior=prior,plane=plane,measurements=detail,probe_feedback=feedback,brackets=brackets,lines={k:{a:b for a,b in v.items() if a!='stream'} for k,v in candidates.items()},feedback=history[-2:])
        prompt='''你是自主刚性桌面校准代理 Qwen。根据 RGB、编码器、指尖标定和腕力决定下一步。未知项目偏差。整桌矩形，维持项目长轴方向，校准平面 z=ax+by+c 与左、右、前(靠机器人)、后四条边线。图片整桌 F/O 标签是基于你测得的平面和 RGB 直线的多个候选，不保证编号1正确：注意立起的后挡板/墙/桌腿、指尖遮挡与真实水平操作面有别。每条候选 coord 是边法向坐标(m)，span_m 是与先验边重叠的长度。你选证据，未覆盖请说明。工具指令坐标均指腕部轴线，接触判定为去同姿态空载偏置的轴向腕力连续超过阈值；双指有宽度。每次返回一个动作，参数为 JSON 字符串。
measure: {"press_cm":[[x,y],...],"brackets":[{"side":"front或其他边","a_cm":[x,y],"b_cm":[x,y],"precision_mm":5}],"look":[[x_cm,y_cm,倾角度数],...]} 三字段可任选。自主在疑似边的两侧选点，最好让连线垂直边。外与内均支撑或均无支撑时可挪位置/扩大范围；结果相反会按你选精度二分。也可选别的横向位置复查。范围 |x|≤75,25≤y≤85,径向≤82cm；实际还需 IK 可达。超出可达部分可以用视觉更新或保留未知。仅使用独立近似非共线直接触点拟合高度；若缺点请继续。拟合同时给每个已夹住的过渡用双指底部轮廓将工具中心区间换算成物理边缘估计，仍有手指形状/阈值误差。
finish: 何时足够由你决定。{"edges":{"front":"touch 或正确候选ID 或 prior","back":"...","left":"...","right":"..."},"holdout_cm":[[x,y],...],"holdout_brackets":[{"side":"front","a_cm":[x,y],"b_cm":[x,y],"precision_mm":5}],"limitations":"哪些边有/无物理证据"}。合法独立验收要求：选未用于训练的可达内部点（离训练按点至少25mm），可同时选择未用于拟合的边缘截面，沿边与所有训练截面相距至少30mm。模型与边线在执行这些触点之前冻结，结果不用来拟合。若缺证据，明确区分 RGB、接触与外推。不要将无接触伸达区以外猜作真实边界。返回简短公开依据。\n'''+json.dumps(rounded(state),ensure_ascii=False)
        dec=load(folder/'decision.json') if (folder/'decision.json').exists() else request_model(model,folder,prompt,folder/'input.jpg')
        try:
            p,_=json.JSONDecoder().raw_decode(dec['parameters'].strip())
            if dec['action']=='measure':
                batch=actions(p);run_probes(folder/'probes',batch,plane)
                save(folder/'outcome.json',{'measured':len(batch)})
            else:
                if plane is None:raise ValueError('Need at least three separated, noncollinear contacts to fit a plane')
                fit=derive(prior,plane,p['edges'],candidates,brackets)
                h=actions({'press_cm':p['holdout_cm'],'brackets':p.get('holdout_brackets',[])})
                direct=[a for a in h if a['type']=='press']
                if not direct:raise ValueError('Choose independent height check points')
                prior_xy=np.array([t['xy'] for t in points])
                for a in direct:
                    if len(prior_xy) and np.min(np.linalg.norm(prior_xy-a['xy'],axis=1))<.025:raise ValueError('Holdout directly overlaps training sample; choose fresh positions.')
                for a in h:
                    if a['type']!='bracket':continue
                    ax=1 if a['side'] in ('left','right') else 0
                    m=np.mean([a['a'],a['b']],axis=0)@axes(prior)[:,ax]
                    for rec in recs:
                        q=rec['request']
                        if q.get('side')==a['side'] and abs(m-np.mean([q['a'],q['b']],axis=0)@axes(prior)[:,ax])<.03:raise ValueError('Independent edge section overlaps training section')
                fit.update(decision=dec,holdout_actions=h,limitations=p.get('limitations',''))
                save(run/'frozen-geometry.json',fit)
                return fit
        except (ValueError,KeyError,TypeError) as exc:
            save(folder/'outcome.json',{'error':str(exc)})
    raise RuntimeError('Qwen did not signal completion within the call budget')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);run=ap.parse_args().run.resolve()
    frozen=run/'frozen-geometry.json'
    fit=load(frozen) if frozen.exists() else search(run)
    digest=hashlib.sha256(frozen.read_bytes()).hexdigest()
    run_probes(run/'validation-01/probes',fit['holdout_actions'],fit['plane'])
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==digest
    from activeppi.table.table_report import finish
    finish(run,fit,digest)


if __name__=='__main__':main()
