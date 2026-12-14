"""Model-free wrist-camera survey in a level metric reference frame (+Z up)."""
import math
from pathlib import Path

import numpy as np

from activeppi.files import load, save, sheet
from activeppi.lighting.hemisphere_map import gap_directions, stitch
from activeppi.robot.sky_adapter import SkyView, WristScanAdapter

PATTERN = 'robot-sky-v3'
LEGACY = 'upper-hemisphere-v2'


class IncompleteHemisphere(RuntimeError):
    """The robot exhausted its view or centre budget with unobserved directions."""


def candidate_centers(bounds):
    low, high = np.asarray(bounds, dtype=float)
    if low.shape != (3,) or not np.isfinite([low, high]).all() or np.any(low > high):
        raise ValueError('Expected finite ordered XYZ bounds in the level reference frame')
    mid = (high + low) / 2
    half = (high - low) / 2
    # Prefer moving up, then away from/around a blocking arm. Stay inside the
    # adapter envelope. A flat or point envelope naturally has fewer candidates.
    offsets = [(0,0,0), (0,0,.8), (0,.8,.8), (0,-.8,.8), (.8,0,.5), (-.8,0,.5), (0,0,-.8)]
    return list(dict.fromkeys(tuple(mid + half*offset) for offset in offsets))


def scan_angles(K, roi, full):
    x0,y0,x1,y1 = roi
    inv = np.linalg.inv(K)
    cx,cy = (x0+x1)/2,(y0+y1)/2
    axis = inv @ [cx,cy,1]
    axis /= np.linalg.norm(axis)
    # Angular distance to each ROI side through the chosen central ray.
    normals = [K.T @ line for line in ([1,0,-x0],[-1,0,x1],[0,1,-y0],[0,-1,y1])]
    radius = min(math.degrees(math.asin(np.clip(n@axis/np.linalg.norm(n),0,1))) for n in normals)
    if radius < 1:
        raise ValueError('The clear field of view is too narrow for this scanner')
    step = min(60., 1.5*radius)
    count = math.ceil(90/step)
    ring_heights = np.linspace(.4*step,90,count+1)[:-1].tolist()+[90.]
    if full:
        ring_heights = [-el for el in reversed(ring_heights)] + ring_heights
    positions = []
    for ring,el in enumerate(ring_heights):
        n = max(1,math.ceil(360*math.cos(math.radians(el))/(1.2*step)))
        positions.extend(((i+.5*(ring%2))*360/n,el) for i in range(n))
    return positions, axis.tolist(), radius*.7


def survey(run, adapter: WristScanAdapter | None = None, *, full=False, start_center=None):
    run = Path(run)
    out = run/'wrist-survey'
    out.mkdir(parents=True,exist_ok=True)
    status_path = out/'survey.json'
    previous = load(status_path) if status_path.exists() else {}
    if previous.get('pattern') == LEGACY:
        if adapter is None and not full and start_center is None and previous['angular']['complete']:
            return previous
        raise ValueError('Start a fresh run for a new robot scan')
    if adapter is None:
        from activeppi.robot.ur5e_sky_adapter import SimCheckUR5e
        adapter = SimCheckUR5e()
    K = np.asarray(adapter.K,dtype=float)
    roi = list(adapter.roi)
    if (K.shape != (3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or
        not np.allclose(K[2],[0,0,1]) or len(roi)!=4 or not all(isinstance(x,int) for x in roi)
        or not (0<=roi[0]<roi[2] and 0<=roi[1]<roi[3])):
        raise ValueError('Invalid calibrated pinhole intrinsics or integer clear ROI')
    if not np.isfinite(adapter.origin_tolerance_m) or adapter.origin_tolerance_m<=0:
        raise ValueError('Expected positive camera-origin tolerance in metres')
    if Path(adapter.camera).name != adapter.camera or not adapter.camera:
        raise ValueError('Expected a local camera channel name')
    centers = candidate_centers(adapter.center_bounds)
    plan_path = out/'scan-plan.json'
    if start_center is None and plan_path.exists():
        start_center = load(plan_path).get('requested_start_center_m')
    if start_center is not None:
        start_center = np.asarray(start_center, dtype=float)
        low,high = adapter.center_bounds
        if (start_center.shape != (3,) or not np.isfinite(start_center).all()
                or np.any(start_center < low) or np.any(start_center > high)):
            raise ValueError('Requested start center outside adapter bounds')
        centers = [tuple(start_center)] + [c for c in centers if not np.allclose(c,start_center,rtol=0,atol=1e-9)]
    positions, ray, radius = scan_angles(K,roi,full)
    plan = dict(pattern=PATTERN,adapter=adapter.name,camera=adapter.camera,
                target='sphere' if full else 'upper',origin_tolerance_m=adapter.origin_tolerance_m,
                centers_base_m=[list(c) for c in centers],roi_xyxy=roi,intrinsics_K=K.tolist(),
                first_pass_azimuth_elevation_deg=[list(p) for p in positions],planner='deterministic')
    if start_center is not None:
        plan['requested_start_center_m'] = start_center.tolist()
    if plan_path.exists() and load(plan_path)!=plan:
        raise ValueError('Scan adapter, calibration or plan changed. Start a new directory.')
    save(plan_path,plan)
    if previous.get('angular',{}).get('complete'):
        return previous

    history = []
    best = None
    for ci,center in enumerate(centers):
        views,failures = {},{}
        aims = positions
        last_missing = None
        for attempt in range(5):
            batch = f'r{ci}-{attempt}'
            commands = {f'{batch}_{i:03}': SkyView(type='look', azimuth=float(az), elevation=float(el),
                        aim_ray=ray, avoid_self=True, center_base_m=list(center)) for i,(az,el) in enumerate(aims)}
            pending = {}
            for key,cmd in commands.items():
                f = run/'observations'/key
                if not ((f/(adapter.camera+'.png')).is_file() and (f/'sensors.json').is_file()
                        or (f/'motion-error.json').is_file()):
                    pending[key] = cmd
            if pending:
                adapter.capture(run,batch,pending)
            for key,cmd in commands.items():
                f = run/'observations'/key
                if (f/'motion-error.json').is_file():
                    failures[key] = load(f/'motion-error.json')
                elif (f/(adapter.camera+'.png')).is_file() and (f/'sensors.json').is_file():
                    views[key] = cmd
                else:
                    raise IOError(f'Adapter returned neither a reading nor a motion rejection for {key}')
            kwargs = dict(camera=adapter.camera,occlusion=adapter.occlusion,full=full,
                          center=center,origin_tolerance_m=adapter.origin_tolerance_m)
            angular,covered = stitch(run,views,K,roi,**kwargs)
            kept = {k:v for k,v in views.items() if k not in angular['rejected_origins']}
            missing = int((~covered).sum())
            history.append(dict(center_index=ci,batch=batch,center_base_m=list(center),frames=len(kept),
                                solid_angle_fraction=angular['solid_angle_fraction'],
                                motion_failures=failures.copy(),rejected_origins=angular['rejected_origins'],missing_grid_cells=missing))
            result = dict(pattern=PATTERN,adapter=adapter.name,target=plan['target'],views=kept,
                          center_index=ci,angular=angular,motion_failures=failures.copy(),attempts=history)
            print(f"{batch}: {len(kept)} images, {100*angular['solid_angle_fraction']:.4f}% observed",flush=True)
            if angular['complete']:
                items = [(k,run/'observations'/k/(adapter.camera+'.png')) for k in kept]
                sheet([items[i:i+6] for i in range(0,len(items),6)],out/'wrist-photos.jpg',220)
                save(status_path,result)
                return result
            save(status_path,result)
            if best is None or missing < best[0]:
                best = (missing,result,views.copy(),kwargs)
            if not kept or missing == last_missing:
                break
            last_missing = missing
            aims = gap_directions(covered,attempt,full=full,radius_deg=radius)
    # Report the best *single* centre, even if the last one was worse.
    _,result,views,kwargs = best
    stitch(run,views,K,roi,**kwargs)
    save(status_path,result)
    raise IncompleteHemisphere(f"Budget exhausted; see {status_path} and environment-mask.png")
