"""Run one persistent sensor-only tabletop episode; an empty fixture provides RGB background plates."""
import argparse
import sys
import traceback
from pathlib import Path
from activeppi.paths import DEFAULT_WORKCELL
from activeppi.table.clutter_cameras import configure, snapshot

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--plates',action='store_true')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--lighting',type=Path)
    source.add_argument('--project',type=Path)
    args=parser.parse_args();run=args.folder.resolve()
    sys.path.insert(0,str(DEFAULT_WORKCELL))
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'active_gpu':1,'physics_gpu':1,'multi_gpu':False});code=1
    try:
        from activeppi.robot.surface_motion import SurfaceBench
        # Robot reset pose specified before the episode. Park above the base so fixed
        # cameras can observe the table during the first clearance reconstruction.
        def park(env):
            env.reset(q_rad=[1.874120,-.739697,-2.147561,-1.631317,1.704867,.283070])
        if args.plates:
            bench=SurfaceBench(setup=park);configure(bench);snapshot(bench,run/'empty-rgb')
        else:
            from activeppi.robot.clutter_fixture import arrange
            from activeppi.table.clutter_episode import GuardedBench, experiment
            bench=GuardedBench(arrange(),setup=park);configure(bench)
            experiment(bench,run,args.lighting,project=args.project)
        bench.close();code=0
    except BaseException:traceback.print_exc()
    finally:app.close(exit_code=code)
