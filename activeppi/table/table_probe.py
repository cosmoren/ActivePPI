"""Execute model-requested probes on the sensor-only UR5e workcell."""
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from PIL import Image
from activeppi.paths import DEFAULT_WORKCELL


def in_probe_envelope(xy):
    """Check base-frame XY in metres, also accepting batches of positions."""
    xy = np.asarray(xy, dtype=float)
    x, y = np.moveaxis(xy, -1, 0)
    return (np.abs(x) <= .75) & (y >= .25) & (y <= .85) & (np.linalg.norm(xy, axis=-1) <= .82)


def collect(bench, root, job):
    root.mkdir(parents=True,exist_ok=True)
    plane=job.get('plane')
    if plane is not None:plane=np.array(plane)
    snapshot=[]
    def press(xy,tag):
        xy=np.array(xy,float)
        if xy.shape!=(2,) or not in_probe_envelope(xy):
            raise ValueError(f'outside probe envelope: requested base XY cm {(xy*100).tolist()}, expected |x|<=75 cm, 25<=y<=85 cm, radius<=82 cm')
        estimate=plane@[*xy,1] if plane is not None else None
        obs=bench.press(*xy,stop_z=-.237 if estimate is None else float(estimate)-.020,record_footprint=True)
        (root/(tag+'.json')).write_text(json.dumps(obs))
        hit=obs['contact']
        ok=bool(hit and (plane is None or abs(hit['xyz'][2]-plane@[*hit['xyz'][:2],1])<.010))
        if hit and not ok and getattr(bench,'guard',None) is not None:
            raise ValueError('unexpected contact height; discarded, edge class unknown')
        trace=obs['trace']
        idx=-1 if ok or plane is None else int(np.argmin([abs(p['tip_xyz'][2]-plane@[*p['tip_xyz'][:2],1]) for p in trace]))
        row={'key':tag,'xy':xy.tolist(),'hit':hit,'supported':ok,'footprint':trace[idx]['footprint_xy'],'min_z':min(x['tip_xyz'][2] for x in trace)}
        snapshot.append(row)
        (root/'points.json').write_text(json.dumps(snapshot,indent=2))
        print(tag,xy,ok,flush=True)
        return row
    results=[]
    for i,action in enumerate(job['actions'],1):
        rec={'request':action};tag=f'p{i:02}'
        try:
            if action['type']=='press':
                rec['point']=press(action['xy'],tag)['key']
            elif action['type']=='look':
                bench.surface_view(action['x'],action['y'],action['tilt'])
                images,poses,s=bench.sample()
                Image.fromarray(images['camera2']).save(root/(tag+'.png'))
                if hasattr(bench,'finish_look'):bench.finish_look()
                (root/(tag+'-camera.json')).write_text(json.dumps({**s,'pose':poses['camera2'].tolist()}));rec['image']=tag+'.png'
            elif action['type']=='bracket':
                if plane is None:raise ValueError('fit a plane before probing an edge')
                precision=float(action['precision_mm'])
                if not 2<=precision<=35:raise ValueError('precision_mm must be 2..35')
                a,b=[press(action[key],tag+suffix) for key,suffix in [('a','a'),('b','b')]]
                if a['supported']==b['supported']:rec['status']='both supported' if a['supported'] else 'neither supported'
                else:
                    inside,outside=(a,b) if a['supported'] else (b,a)
                    for j in range(9):
                        mid=(np.array(inside['xy'])+outside['xy'])/2
                        if np.linalg.norm(mid-inside['xy'])*2000<=precision:break
                        v=press(mid,tag+f'm{j}')
                        if v['supported']:inside=v
                        else:outside=v
                    rec.update(status='bracketed',inside=inside['key'],outside=outside['key'],width_mm=1000*float(np.linalg.norm(np.subtract(inside['xy'],outside['xy']))))
            else:raise ValueError('unsupported action')
        except ValueError as err:rec['error']=str(err)
        results.append(rec)
        (root/'results.json').write_text(json.dumps(results,indent=2))
    (root/'complete').touch()


if __name__=='__main__':
    folder=Path(sys.argv[1]);job=json.loads((folder/'job.json').read_text())
    sys.path.insert(0,str(DEFAULT_WORKCELL))
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':1,'physics_gpu':1,'multi_gpu':False});code=1
    try:
        from activeppi.robot.surface_motion import SurfaceBench
        bench=SurfaceBench();collect(bench,folder,job);bench.close();code=0
    except Exception:traceback.print_exc()
    finally:app.close(exit_code=code)
