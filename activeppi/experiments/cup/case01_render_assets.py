"""Replay sensor acquisition in a disposable workcell, rendering project visuals at each stop."""
import argparse
import json
from pathlib import Path
import sys
from PIL import Image
from activeppi.experiments.cup.case01_capture import BATCH, REFERENCE, Session, setup_case

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('capture',type=Path)
    ap.add_argument('versions',nargs='+',type=Path,help='directories containing cup.usdc')
    ap.add_argument('--background',type=Path,help='also capture background plates for RGB evaluation')
    ap.add_argument('--gpu',type=int,default=1)
    args=ap.parse_args()
    sys.path[:0]=[str(BATCH/'workcell'),str(REFERENCE)]
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':args.gpu,'physics_gpu':args.gpu,'multi_gpu':False,
                       'renderer':'RaytracedLighting','extra_args':['--/app/asyncRendering=false']})
    code=1
    try:
        from activeppi.robot.local_workcell import CupBench
        from pxr import UsdGeom
        layout=json.loads((BATCH/'inputs/case_01.json').read_text())
        photos=json.loads((args.capture/'photos.json').read_text())
        objects=[{'name':k,'asset':k,**v} for k,v in layout['initial_request']['objects'].items()]
        bench=CupBench(objects,setup=setup_case(layout))
        stage=bench._env.stage
        cup='/World/Workcell/Foreground/cup'
        UsdGeom.Imageable(stage.GetPrimAtPath(cup+'/SourceVisual')).MakeInvisible()
        variants=[]
        for i,version in enumerate(args.versions):
            visual=UsdGeom.Xform.Define(stage,f'{cup}/ProjectCup{i}')
            if not (version/'cup.usdc').is_file(): raise FileNotFoundError(version/'cup.usdc')
            visual.GetPrim().GetReferences().AddReference(str((version/'cup.usdc').resolve()))
            visual.MakeInvisible()
            (version/'render').mkdir(exist_ok=True)
            variants.append((version/'render',visual))
        if args.background:
            args.background.mkdir(exist_ok=True)
            variants.append((args.background,None))
        class Replay(Session):
            def capture(self):
                self.frame_count+=1
            def photo(self,kind,camera,params):
                p=photos[len(self.photos)]
                assert (p['kind'],p['camera'],p['requested'])==(kind,camera,params)
                self.photos.append(p)
                for dest,visual in variants:
                    if visual: visual.MakeVisible()
                    images,_,_=bench.sample(samples=24)
                    Image.fromarray(images[camera]).save(dest/Path(p['path']).name)
                    if visual: visual.MakeInvisible()
        session=Replay(bench,layout,None,None,None)
        for row in json.loads((args.capture/'decisions.json').read_text()):
            a=row['decision']
            if a['action']=='wrist_photo':session.wrist(a['x_cm'],a['y_cm'],a['z_cm'])
            elif a['action']=='grasp_lift':session.grasp()
            elif a['action']=='bottom_photo':session.bottom(a['camera'],a['tilt_deg'],a['yaw_deg'])
        assert len(session.photos)==len(photos)
        bench.close()
        code=0
    finally:
        app.close(exit_code=code)
    return code
if __name__=='__main__':sys.exit(main())
