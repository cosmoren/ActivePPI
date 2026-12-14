"""Render two versions of the project tabletop with identical camera, arm and illumination."""
from pathlib import Path
import sys
import traceback
import numpy as np
from PIL import Image
from activeppi.files import load, save, sheet
from activeppi.paths import ROOT, DEFAULT_WORKCELL
from activeppi.table.table_geometry import affine, apply_table_matrix, project_layer


def render(run,base=None,light_names=None,original=None):
    from pxr import Usd,UsdGeom,Gf
    from activeppi.robot.surface_motion import SurfaceBench
    from activeppi.table.clutter_cameras import configure
    base=base or ROOT/'runs/clutter-table-006';src=base/'after.usda';prior=load(base/'frozen-geometry.json');fit=load(run/'frozen.json')
    before_stage=Usd.Stage.Open(str(src));table='/World/Workcell/Table';before=np.array(UsdGeom.Xformable(before_stage.GetPrimAtPath(table)).GetLocalTransformation()).T
    after=affine(prior['fit_corners'],fit['corners'])@before
    path=run/'after.usda';project_layer(path,src,after)
    layers=[('before',Usd.Stage.Open(str(original)) if original else before_stage),('after',Usd.Stage.Open(str(path)))]
    lightnames=light_names if light_names is not None else load(ROOT/'runs/blind-table-001/final-render.json')['versions']['after'].keys()
    target=load(run/'initial/sensors.json');b=SurfaceBench(setup=lambda e:e.reset(q_rad=target['arm_q_rad']));configure(b)
    meta={}
    for name,stage in layers:
        matrix=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(table)).GetLocalTransformation()).T
        if name=='after' and not np.allclose(matrix,after):raise ValueError('Composed table transform mismatch')
        apply_table_matrix(b._env.stage,matrix)
        lights={}
        for light in lightnames:
            prim='/World/Workcell/Lighting/'+light
            for attr in ['inputs:intensity','inputs:color']:
                v=stage.GetPrimAtPath(prim).GetAttribute(attr).Get();b._env.stage.GetPrimAtPath(prim).GetAttribute(attr).Set(v)
                lights[light+'/'+attr]=float(v) if attr.endswith('intensity') else list(v)
        im,T,s=b.sample(36);assert np.allclose(T['camera3'],target['base_from_camera']['camera3']);Image.fromarray(im['camera3']).save(run/(name+'.png'))
        corners = np.asarray(prior['prior_corners'] if name=='before' and original else
                             prior['fit_corners'] if name=='before' else fit['corners'])
        plane = np.linalg.lstsq(np.c_[corners[:,:2],np.ones(4)],corners[:,2],rcond=None)[0]
        meta[name]=dict(plane=plane.tolist(),matrix=matrix.tolist(),base_from_camera=T['camera3'].tolist(),arm_q_rad=s['arm_q_rad'],lights=lights)
        for raw_sensor in sorted((run/'holdout').glob('*/sensors.json')):
            held=load(raw_sensor)
            b.camera_config['camera1']['matrix']=held['base_from_camera']
            im,poses,_=b.sample(32)
            assert np.allclose(poses['camera1'],held['base_from_camera'])
            Image.fromarray(im['camera1']).save(raw_sensor.parent/(name+'.png'))
        configure(b)
    assert meta['before']['lights']==meta['after']['lights'];save(run/'render-log.json',meta)
    sheet([[('项目侧 · 改前',run/'before.png'),('项目侧 · 改后',run/'after.png'),('假真机 · 同视角 RGB',run/'initial/camera3.png')]],run/'whole-table.png',640);b.close()

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--touch',type=Path)
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--lighting',type=Path)
    source.add_argument('--project',type=Path)
    args=parser.parse_args();run=args.run.resolve();sys.path.insert(0,str(DEFAULT_WORKCELL));from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':1,'physics_gpu':1,'multi_gpu':False});code=1
    try:
        lights,original=None,None
        if args.project:
            lights=load(args.project/'project-prior.json')['lights'].keys()
            original=args.project/'before.usda'
        elif args.lighting:
            lights=load(args.lighting/'result.json')['after'].keys()
            original=args.lighting/'after.usda'
        render(run,args.touch,lights,original)
        code=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=code)
