"""Let the live model explicitly accept partial held-out evidence or request more.
This decision is separate from freezing the training geometry.
"""
import argparse
from pathlib import Path
import json
import numpy as np
from activeppi.files import load, save
from activeppi.paths import ROOT
from activeppi.table.touch import collected, edge_intervals, TableQwen


def verdict(run, observation):
    fit=load(run/'frozen-geometry.json');held,records=collected(run,True);out=run/'validation-verdict'/observation.name;out.mkdir(parents=True,exist_ok=True)
    pts=[dict(xy_cm=(np.asarray(p['xy'])*100).round(1).tolist(),supported=p['supported'],height=p['min_z'],finger_front_m=max(np.asarray(p['footprint'])@np.asarray(fit['basis'])[:,1])) for p in held]
    payload=dict(frozen_bounds_m=fit['fit_bounds'],sources=fit['edge_sources'],training_intervals=fit['training_edge_brackets'],heldout_contacts=pts,heldout_intervals=edge_intervals(held,records,np.array(fit['basis'])),heldout_actions=[dict(request=r['request'],result=r.get('error',r.get('status','observed'))) for r in records])
    train,_=collected(run)
    direct={r['prefix']+r['point'] for r in records if 'point' in r}
    payload['independent_height_points']=[p['xy'] for p in held if p['id'] in direct and p['supported']
         and all(np.linalg.norm(np.subtract(p['xy'],t['xy']))>=.025 for t in train)]
    prompt='你是指挥本轮桌面测量的Qwen。桌面几何已由你冻结，这是同一场景刚拍的图以及冻结后实际执行反馈。用户希望复验桌面高度和边界。independent_height_points列出实际成功、与训练点相隔至少2.5厘米的独立高度触点；为空时高度尚未独立复验。结合可达范围和避障反馈自主决定是否另选安全位置。请你独立决定：结束物理复验并报告现有证据和不足(stop)，还是继续安全补测(continue)。两种选择都有效。注意训练区间与独立复验区间不同；同一独立截面一内一外的实际触点可给粗区间。RGB另可核对，图像分辨率有限。若选择continue，解释接下来还值得补什么证据。'+json.dumps(payload,ensure_ascii=False)
    schema={'type':'object','properties':{'decision':{'type':'string','enum':['stop','continue']},'reason':{'type':'string'}},'required':['decision','reason'],'additionalProperties':False}
    sample=(observation/'input.jpg').read_bytes();(out/'input.jpg').write_bytes(sample);save(out/'request.json',dict(prompt=prompt,schema=schema))
    model=TableQwen(ROOT/'config/gb10.toml');d,response,_=model.structured_vision(sample,prompt,'validation_verdict',schema,max_tokens=1800);response['choices'][0]['message'].pop('reasoning',None);save(out/'response.json',response);save(out/'decision.json',d);return d

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('observation',type=Path);args=p.parse_args();print(verdict(args.run,args.observation))
