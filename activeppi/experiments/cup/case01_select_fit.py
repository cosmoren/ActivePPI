"""Ask the local model to select the final rendered cup and audit the authored USD."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom
from activeppi.experiments.cup.case01_blind_fit import compare, sheet, read, write, obj
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def verify(version):
    p=read(version/'params.json')
    s=Usd.Stage.Open(str(version/'cup.usdc'))
    m=UsdGeom.Mesh.Get(s,'/Cup/Body')
    pts=np.array(m.GetPointsAttr().Get())*1000
    span=np.ptp(pts,axis=0)
    assert np.allclose(span,[p['rim_diameter_mm'],p['rim_diameter_mm'],p['height_mm']],atol=.01)
    base=pts[np.isclose(pts[:,2],1.05,atol=.001)]
    assert np.isclose(np.max(np.linalg.norm(base[:,:2],axis=1))*2,p['base_diameter_mm'],atol=.01)
    mdl=s.GetPrimAtPath('/Cup/Plastic/MDL')
    for key,attr in [('reflection_weight','specular_reflection_weight'),('reflection_roughness','specular_reflection_roughness'),
                     ('subsurface_weight','subsurface_weight'),('albedo_linear_rgb','diffuse_reflection_color')]:
        assert np.allclose(mdl.GetAttribute('inputs:'+attr).Get(),p[key],atol=.00001)
    return digest(version/'cup.usdc')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path);ap.add_argument('capture',type=Path)
    args=ap.parse_args()
    run=args.run.resolve()
    versions=['before',*[p.name for p in sorted(run.glob('step-*')) if (p/'fit.json').is_file()]]
    stats={}; photos={}; fingerprints={}
    for v in versions:
        fit,pairs=compare(run,args.capture,run/v)
        fingerprints[v]=verify(run/v)
        stats[v]={k:fit[k] for k in ['mean_rgb_mae_roi','mean_silhouette_iou_est']}
        stats[v]['params']=read(run/v/'params.json')
        photos[v]=[b for a,b in pairs]
    reference=[a for a,b in pairs]
    rows=[('Sensor',reference)]+[(v,photos[v]) for v in versions]
    sheet(rows,run/'versions.png')
    prompt=('请为项目选择最终的杯子资产。第一行是四张传感器照片的裁剪，下面按行标签列出同一回放中可选的各版。'
            '每列拍摄视角、光照和裁剪固定。请结合外轮廓、杯底和反光及颜色选择最接近四张照片的一版。'
            'RGB MAE 越小越好，背景差分轮廓 IoU 越大越好。四张均用于拟合，指标只描述重建。'
            '只在列出的版本中选择。指出仍然存在的差距，尤其区分外观吻合与材质参数的可辨识性。\n'+str(stats))
    spec=obj({'selected':{'type':'string','enum':versions},'reason':{'type':'string'},'remaining':{'type':'string'}})
    client=GB10(ROOT/'config/gb10.toml')
    write(run/'selection-request.json',{'model':client.model,'text':prompt,'image':'versions.png','schema':spec})
    decision,res,_=client.structured_vision((run/'versions.png').read_bytes(),prompt,'select_asset',spec,max_tokens=800)
    write(run/'selection-response.json',res)
    chosen=decision['selected']
    sheet([('Sensor',reference),('Before',photos['before']),('After / '+chosen,photos[chosen])],run/'comparison.jpg')
    diff={k:{'before':v,'after':stats[chosen]['params'][k]} for k,v in stats['before']['params'].items() if v!=stats[chosen]['params'][k]}
    write(run/'result.json',{'selected':chosen,'asset':chosen+'/cup.usdc','qwen_selection':decision,'actual_edits':diff,
                             'fit_by_version':stats,'verified_visual_asset_sha256':fingerprints,
                             'sensor_input_sha256':{p['path']:digest(args.capture/p['path']) for p in read(args.capture/'photos.json')}})
    print(decision,flush=True)
if __name__=='__main__':main()
