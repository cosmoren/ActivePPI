"""Record an autonomous Qwen inspection of a kitchen handle in Isaac Sim."""
import argparse
from functools import partial
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from activeppi.files import load, save
from activeppi.models.gb10 import GB10
from activeppi.paths import KITCHEN_SCENE, ROOT, DEFAULT_WORKCELL

FIXED_ORIGIN = np.array([0., 4.10, -1.10])
SHOTS = {
    'front': (0., -.35, .015),
    'left': (-.14, -.35, .015),
    'right': (.14, -.35, .015),
    'high': (0., -.35, .135),
    'low': (0., -.35, -.10),
    'upper_left': (-.12, -.35, .105),
    'upper_right': (.12, -.35, .105),
}
# Camera centres are expressed relative to the project-side aim point, metres.
STATION_AIM = np.array([0., .84, .382])


def choose(client, folder, image, prompt, name, props):
    folder.mkdir(parents=True, exist_ok=True)
    schema = dict(type='object', properties=props, required=list(props), additionalProperties=False)
    save(folder/'request.json', {'image': str(image), 'prompt': prompt, 'schema': schema})
    decision, response, elapsed = client.structured_vision(
        image.read_bytes(), prompt, name, schema, max_tokens=1600)
    for key in ('reasoning', 'reasoning_content'):
        response['choices'][0]['message'].pop(key, None)
    save(folder/'response.json', response)
    save(folder/'decision.json', {**decision, 'wall_seconds': elapsed, 'model': response['model']})
    return decision


def choices(items):
    return dict(type='string', enum=list(items))


def initial_prior():
    """Read the shared project asset in a separate USD stage, before observing."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(KITCHEN_SCENE))
    transform = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(0, ['default'])
    camera = UsdGeom.Camera(stage.GetPrimAtPath('/World/ReferenceCamera'))
    view = np.array(transform.GetLocalToWorldTransform(camera.GetPrim())).T
    focal = float(camera.GetFocalLengthAttr().Get()) / float(camera.GetHorizontalApertureAttr().Get()) * 960
    grips, obstacles = {}, []
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        extent = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        low, high = np.array(extent.GetMin()), np.array(extent.GetMax())
        if not np.isfinite([low, high]).all() or np.any(high <= low):
            continue
        obstacles.append({'name': str(prim.GetPath()), 'low': low.tolist(), 'high': high.tolist()})
        if not prim.GetName().endswith('HandleGrip'):
            continue
        center = (low + high) / 2
        a,b,d = (center - view[:3, 3]) @ view[:3, :3]
        u,v = 480-focal*a/d, 270+focal*b/d
        grips[str(prim.GetPath())] = {'center': center, 'uv': [u,v], 'low': low, 'high': high}
    return grips, obstacles


def station(run, annotated):
    grips, obstacles = initial_prior()
    names = list(grips)
    tree = cKDTree([grips[name]['uv'] for name in names])
    candidates = []
    for index, item in enumerate(load(annotated/'qwen-contacts-refined.json')['contacts'], 1):
        if item['category'] != '抓拉':
            continue
        dist, j = tree.query(np.array(item['point_2d']) * [.959, .539])
        name = names[j]
        if dist > 18:
            continue
        grip = grips[name]
        # The available fixed station configuration approaches the straight rear
        # row along +Y, above the worktop. Side-mounted and low units need a
        # different robot mount and are reported unavailable in this run.
        eligible = '/UpperDoor' in name and -.70 < grip['center'][0] < .90
        candidates.append({'id': index, 'name': item['name'], 'prior_prim': name,
                           'distance_from_fixed_shoulder_m': round(float(np.linalg.norm(
                               grip['center']+FIXED_ORIGIN-[0,0,.1625])), 3),
                           'eligible_new_station': bool(eligible)})
    save(run/'initial-candidates.json', candidates)
    possible = {str(row['id']):row for row in candidates if row['eligible_new_station']}
    if not possible:
        raise RuntimeError('No annotated rear upper handle has a supported station')
    client = GB10(ROOT/'config/gb10.toml')
    prompt = f"""你负责在 Isaac Sim 自主检查一个柜门把手。图中有34个候选标号。
原固定UR5e工位够不到这些把手。程序可在回合开始前按你选的目标配置一个固定初始工位，之后底座和厨房保持固定。
只可从以下经粗先验匹配的后排吊柜把手选一个：{possible}。
选正面可见、与相邻把手容易区分的目标；再选第一张腕部照片：front 正面，left 左侧，right 右侧，
high 上方，low 下方，upper_left 左上，upper_right 右上。均从门前的走道拍摄。报告简短理由。"""
    verdict = choose(client, run/'station', annotated/'kitchen-contacts.png', prompt, 'handle_station',
                     {'target': choices(possible), 'view': choices(SHOTS), 'reason': {'type':'string'}})
    chosen = possible[verdict['target']]
    aim = grips[chosen['prior_prim']]['center']
    shift = STATION_AIM - aim
    base_obstacles = []
    for box in obstacles:
        name = box['name']
        # The floor is below the robot pedestal; use the individual scene
        # pieces, rather than the bounding box of a whole articulated cabinet.
        if 'Floor' in name or 'Ceiling' in name:
            continue
        low,high = np.array(box['low'])+shift, np.array(box['high'])+shift
        if np.any(high < [-1.3,-1.3,-.3]) or np.any(low > [1.3,1.3,1.3]):
            continue
        base_obstacles.append({'name': name, 'low': low.tolist(), 'high': high.tolist()})
    save(run/'initial-station.json',
         {'origin_m': shift.tolist(), 'aim_prior_m': STATION_AIM.tolist(), 'target': chosen,
          'first_view':verdict['view'], 'obstacles':base_obstacles, 'asset':str(KITCHEN_SCENE),
          'original_origin_m': FIXED_ORIGIN.tolist(),
          'asset_data_scope':'shared initial project prior for mapping, framing and motion guard only',
          'runtime_decision_source':'local Qwen; no developer in loop'})


def capture(bench, name, run, view, aim):
    delta = np.array(SHOTS[view])
    center = aim + delta
    focal_ray = np.linalg.solve(bench.camera_config['camera2']['intrinsics_K'], [320,155,1])
    route = bench.view(*center, -delta, camera_ray=focal_ray, avoid_self=True, from_current=True)
    frame, poses, sensors = bench.sample(samples=24)
    folder = run/'observations'/name
    folder.mkdir(parents=True, exist_ok=True)
    for channel in frame:
        Image.fromarray(frame[channel]).save(folder/(channel+'.png'))
    save(folder/'sensors.json', {**sensors, 'base_from_camera': poses['camera2'].tolist(),
                                'view':view, 'route':route, 'planned_center_m':center.tolist()})
    return folder/'camera2.png'


def inspect(bench, run, setup):
    from activeppi.experiments.kitchen.kitchen_handle_geometry import fit_collision, segment_metal
    from activeppi.experiments.kitchen.kitchen_handle_motion import probe_target

    client = GB10(ROOT/'config/gb10.toml')
    target = np.array(setup['aim_prior_m'])
    view = setup['first_view']
    failures, evidence, actions = {}, [], []
    last_image = None
    last_folder = None
    probes = []
    captured = []
    intrinsic = bench.camera_config['camera2']['intrinsics_K']
    for i in range(1, 9):
        if view:
            try:
                last_image = capture(bench, f'{i:02d}-{view}', run, view, target)
                last_folder = last_image.parent
                captured.append(view)
                pose = np.array(load(last_folder/'sensors.json')['base_from_camera'])
                polygon = segment_metal(last_image, pose, intrinsic, target)
                if polygon:
                    evidence.append({'folder':str(last_folder), 'polygon':polygon,
                                     'source':'wrist_RGB_connected_component'})
            except ValueError as exc:
                failures[view] = str(exc)
        if last_image is None:
            last_image = run/'overview.png'
            last_folder = None
        remaining = [name for name in SHOTS if name not in captured and name not in failures]
        allowed = ['finish']
        if remaining:
            allowed.append('capture')
        if len(evidence) + bool(last_folder and not any(
                e['folder']==str(last_folder) for e in evidence)) >= 2 and not probes:
            allowed.append('probe')
        pixels = dict(type='array', items={'type':'integer','minimum':0,'maximum':1000},
                      minItems=2,maxItems=2)
        quality = fit_collision(run, intrinsic, evidence, target, probes, export=False)
        prompt = f"""你要重建第 {setup['target']['id']} 号柜门把手。输入图是{
            '腕部原生640×480 RGB，目标预计在图像中部偏上；只描出目标，不包含相邻拉手。'
            if last_folder else '厨房全景；上个机位未执行，请选择另一个拍摄机位。'}
可用新机位 {dict((name,SHOTS[name]) for name in remaining)} 的偏移沿机器人基座 XYZ；已拍 {captured}；失败 {failures}；
程序从RGB提取的轮廓和当前几何复核结果 {quality}；探触结果 {probes[-1:] or '无'}。
若程序没有提取该帧轮廓且你看清目标，可以沿实际轮廓依序填写 polygon，保留细长部分并贴边，坐标归一化到0..1000，
左上[0,0]，右下[1000,1000]。从头回到起点的重复点不用填。不可见就空数组。
action=capture 选择一个尚未拍摄的新机位；只有这个动作使用 view 字段；
action=probe 请求一次短距离腕力测量，用于区分仍未知的厚度或接触位置，至少要有两个可用视角；
action=finish 证据够用或无可执行动作时停止。建议至少比较三个可用轮廓再判定碰撞初值是否可用，
并说明内侧净空等不可见区是否值得接触测量。如果接触无法提供可靠新证据，可以保留未知并停止。
说明本次证据、下一步目的与未知。"""
        decisions = {'action':choices(allowed), 'view':choices(remaining or ('unused',)),
                     'polygon':dict(type='array',items=pixels,maxItems=32), 'reason':{'type':'string'}}
        reply = choose(client, run/'decisions'/f'{i:02d}', last_image, prompt,
                       'handle_observation', decisions)
        actions.append({'step': i, **reply})
        if last_folder and len(reply['polygon']) >= 3 and not any(e['folder']==str(last_folder) for e in evidence):
            evidence.append({'folder':str(last_folder), 'polygon':reply['polygon'],
                             'source':'qwen_polygon'})
        save(run/'evidence.json', {'silhouettes':evidence,'probes':probes,'failures':failures,'actions':actions})
        print(f"step {i}: {reply['action']}, {len(evidence)} silhouettes",flush=True)
        view = None
        if reply['action']=='finish':
            break
        if reply['action']=='capture':
            if reply['view'] not in captured and reply['view'] not in failures:
                view = reply['view']
            else:
                failures['last_request'] = 'requested an already captured or rejected camera station'
        if reply['action']=='probe':
            if len(evidence)<2 or probes:
                probes.append({'status':'rejected', 'reason':'needs two views and at most one probe attempt'})
            else:
                fit = fit_collision(run, bench.camera_config['camera2']['intrinsics_K'],
                                    evidence, target, probes, export=False)
                probes.append(probe_target(bench, run, fit, target))
    summary = fit_collision(run, bench.camera_config['camera2']['intrinsics_K'],
                            evidence, target, probes, export=True)
    save(run/'result.json', {**summary, 'target':setup['target'],
                            'captures':captured,'view_failures':failures,
                            'model_stop':actions[-1]['action']=='finish',
                            'budget_exhausted':len(actions)==8 and actions[-1]['action']!='finish',
                            'probes':probes,
                            'developer_intervention_during_run':False})
    print('RESULT', summary, flush=True)


def worker(run):
    from isaacsim import SimulationApp
    app = SimulationApp({'headless':True, 'active_gpu':1,'physics_gpu':1,'multi_gpu':False})
    exit_code = 1
    try:
        sys.path.insert(0,str(DEFAULT_WORKCELL))
        from activeppi.robot.kitchen_fixture import setup_kitchen
        from activeppi.experiments.kitchen.kitchen_handle_motion import HandleBench

        setup = load(run/'initial-station.json')
        bench = HandleBench(partial(setup_kitchen, origin=setup['origin_m']), setup['obstacles'])
        try:
            save(run/'camera-calibration.json', bench.camera_config)
            inspect(bench,run,setup)
        finally:
            bench.close()
        exit_code = 0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        save(run/'failure.json', {'error':str(exc)})
    finally:
        app.close(exit_code=exit_code)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('station','run'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--annotated',type=Path)
    args=parser.parse_args()
    run=args.output.resolve()
    if args.mode=='station':
        run.mkdir(parents=True,exist_ok=False)
        annotated=args.annotated.resolve()
        (run/'overview.png').write_bytes((annotated/'kitchen-contacts.png').read_bytes())
        station(run,annotated)
    else:
        worker(run)


if __name__=='__main__':
    main()
