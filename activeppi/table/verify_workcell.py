"""Independently identify held-out tabletop edges in RGB and score the frozen asset."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from activeppi.files import load, save, sheet
from activeppi.paths import ROOT
from activeppi.table.review_wrist_edges import localize
from activeppi.table.surface_estimates import project_plane
from activeppi.table.table_edges import lines
from activeppi.table.touch import TableQwen, collected, edge_intervals

VIEWS = {'side-a':'left', 'side-b':'right', 'rear-a':'back', 'rear-b':'back', 'front':'front'}
COLORS = ['#ff682a', '#f849d3', '#6dff5c', '#62d3ff']


def table_dimensions(corners):
    points = np.asarray(corners, dtype=float)
    return dict(width=float(np.linalg.norm(points[1]-points[0])),
                depth=float(np.linalg.norm(points[3]-points[0])),
                center_height_base_z=float(points[:,2].mean()))


def independent_candidates(wrist, geometry):
    """Find possible edges in each image without using the fitted boundary positions."""
    frames = sorted((wrist/'holdout').glob('*/raw.png'))
    renders = load(wrist/'render-log.json')
    planes = {v: renders[v].get('plane',geometry['plane']) for v in ('before','after')}
    planes['raw'] = geometry['plane']
    candidates = {}
    for path in frames:
        folder = path.parent
        sensor = load(folder/'sensors.json')
        candidates[folder.name] = {}
        for version, plane in planes.items():
            with Image.open(folder/(version+'.png')) as im:
                candidates[folder.name][version] = list(lines(
                    np.asarray(im), np.array(sensor['K']), np.array(sensor['base_from_camera']),
                    plane, geometry['prior_corners'], folder.name).values())
    return candidates, planes


def supported_options(all_lines, view, version, side):
    # The rear trim is particularly ambiguous. Its apparent position on the
    # table plane shifts with perspective; require both reserved rear sightlines.
    agreement_m = .009
    scores = []
    observations = {v:[c for c in variants[version] if c['side']==side]
                    for v,variants in all_lines.items()}
    for c in observations[view]:
        support = [v for v,items in observations.items()
                   if any(abs(item['coord']-c['coord'])<agreement_m for item in items)]
        if len(support)<2 or (side=='back' and not {'rear-a','rear-b'}<=set(support)):
            continue
        scores.append((c,support))
    best = max((len(views) for _,views in scores),default=0)
    return [(c,views) for c,views in scores if len(views)==best]


def review_view(folder, output, side, geometry, model, all_lines, planes):
    output.mkdir()
    sensor = load(folder/'sensors.json')
    K, T = np.array(sensor['K']), np.array(sensor['base_from_camera'])
    plane, corners = geometry['plane'], geometry['prior_corners']
    # No fitted boundary coordinates, prior review annotations or calibration
    # conversation are included in this independent question.
    # The held-out cameras can look sideways. Project the *direction* of the
    # requested base-frame edge, without indicating its calibrated position.
    vertices = np.array(corners)[:,:2]
    center = vertices.mean(axis=0)
    ends = {'left':(0,3), 'right':(1,2), 'front':(0,1), 'back':(2,3)}
    toward = vertices[list(ends[side])].mean(axis=0)
    xy = np.array([center,center+.1*(toward-center)])
    xyz = np.c_[xy,np.c_[xy,np.ones(2)]@plane]
    projected = (xyz-T[:3,3])@T[:3,:3]@K.T
    delta = np.diff(projected[:,:2]/projected[:,2:],axis=0)[0]
    # Screen y increases downwards. An inward-to-outward direction is useful
    # even when the held-out camera does not see the tabletop center.
    direction = (100*delta/np.linalg.norm(delta)).round().astype(int).tolist()
    candidates, support, schema, rows = {}, {}, {}, []
    for label, version in zip(('A','B','C'), ('after','raw','before')):
        path = folder/(version+'.png')
        raw = Image.open(path).convert('RGB')
        selected = supported_options(all_lines,folder.name,version,side)
        options = {str(i):c['uv'] for i,(c,views) in enumerate(selected,1)}
        support[version] = {str(i):views for i,(c,views) in enumerate(selected,1)}
        candidates[version] = options
        marked = raw.copy()
        draw = ImageDraw.Draw(marked)
        font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',18)
        for i,(key,uv) in enumerate(options.items()):
            a,b = np.array(uv)
            draw.line([tuple(a),tuple(b)], fill=COLORS[i], width=2)
            xy = a+(b-a)*(.2+.16*i)
            draw.text(tuple(xy), key, fill=COLORS[i], stroke_width=2, stroke_fill='black', font=font)
        marked.save(output/(label+'.png'))
        rows.append([(label+' RGB',path),(label+' 候选',output/(label+'.png'))])
        schema[label] = dict(type='string',enum=['unknown',*options])
    sheet(rows,output/'input.jpg',540)
    prompt = (f'独立复验矩形桌面 {side} 边。在每行的原图和标线图中选择同一行真正的桌面外缘编号。'
              '后侧取桌面和立挡板相交的底部接缝。侧边取棕色水平面与外部背景分界。前边取桌板靠机器人一侧外缘。'
              '排除杯子、架子、墙缝和挡板顶部。每行独立选择，编号只在本行有效。没有清楚对应候选则选unknown。')
    prompt+=f' 相机侧视，{side}是基座方位。图上从桌板内部向被测边走的方向向量为{direction}（右为+x，下为+y）。只比较这些与目标边平行的编号线段，选择落在桌板外沿/挡板底缝的一条，线段可仅显示外沿的一部分。'
    spec = dict(type='object',properties=schema,required=list(schema),additionalProperties=False)
    save(output/'request.json',dict(prompt=prompt, schema=spec, lines=candidates, support=support))
    response={}
    ambiguous=any(len(options)>1 for options in candidates.values())
    if ambiguous:
        response, _, _ = model.structured_vision((output/'input.jpg').read_bytes(),prompt,'verify_edges',spec,max_tokens=1500)
    # A single reproducible geometric match is sufficient. Qwen only breaks
    # ties between competing multi-view matches, and may abstain.
    chosen={label:(response.get(label,'unknown') if len(options)>1 else next(iter(options),'unknown'))
            for label,options in zip(('A','B','C'),candidates.values())}
    save(output/'decision.json',dict(chosen=chosen,model_response=response))
    measured = {}
    axis = np.array(geometry['basis'])[:,int(side in ('front','back'))]
    for label, (version, options) in zip(('A','B','C'),candidates.items()):
        key=chosen[label]
        if key=='unknown':
            continue
        try:
            with Image.open(folder/(version+'.png')) as im:
                uv,_ = localize(np.asarray(im),options[key])
            xyz=[project_plane(p,K,T,planes[version]) for p in uv]
            if any(p is None for p in xyz):
                continue
            measured[version]=float(np.median(np.array(xyz)[:,:2]@axis))
        except ValueError:
            continue
    return {v:1000*(measured[v]-measured['raw']) if v in measured and 'raw' in measured else None
            for v in ('before','after')}


def verify(wrist, touch, out):
    model=TableQwen(ROOT/'config/gb10.toml')
    model.effort='none'
    geometry=load(touch/'frozen-geometry.json')
    candidates, planes=independent_candidates(wrist,geometry)
    observations={}
    for view,side in VIEWS.items():
        observations[view]=review_view(wrist/'holdout'/view,out/view,side,geometry,model,candidates,planes)
    scores={}
    for side in ('left','right','front','back'):
        pairs=[row for view,row in observations.items() if VIEWS[view]==side and all(v is not None for v in row.values())]
        scores[side]={v:float(np.mean([abs(p[v]) for p in pairs])) if pairs else None for v in ('before','after')}
        scores[side]['paired_views']=len(pairs)
    held, records=collected(touch,validation=True)
    independent={r['prefix']+r['point'] for r in records if 'point' in r}
    plane=np.array(geometry['plane'])
    heights=[]
    for p in held:
        if p['id'] in independent and p['supported']:
            x,y,z=p['hit']['xyz']
            heights.append(dict(id=p['id'], error_mm=1000*float(plane@[x,y,1]-z)))
    photos=sorted(wrist.glob('photo-*/raw.png'))
    if photos:
        items=[(p.parent.name,p) for p in photos]
        sheet([items[i:i+3] for i in range(0,len(items),3)],out/'wrist-photos.jpg',400)
    from activeppi.table.table_report import contact_map
    train,train_records=collected(touch)
    contact_map(out,geometry,train,train_records,held,records)
    fit=load(wrist/'frozen.json')
    tactile_edges=edge_intervals(held,records,np.array(geometry['basis']))
    for side, intervals in tactile_edges.items():
        for interval in intervals:
            lo,hi=interval['edge_range_m']
            estimate=fit['bounds'][side]
            interval['midpoint_error_mm']=1000*(estimate-(lo+hi)/2)
            interval['distance_to_interval_mm']=1000*max(lo-estimate,estimate-hi,0.)
    sources={side:('wrist_rgb' if fit['selected'].get(side) else source)
             for side,source in geometry['edge_sources'].items()}
    touch_stop=load(touch/'episode.json').get('stop_reason','unrecorded')
    complete=(touch_stop!='call_limit' and bool(heights) and all(s['paired_views'] for s in scores.values())
              and 'prior' not in sources.values())
    save(out/'verification.json',dict(complete=complete,model=model.model,touch_stop=touch_stop,edge_sources=sources,
         edge_routes=geometry.get('edge_routes',{}),
         method='Multi-view held-out RGB; sensor pixels projected onto the tactile plane, render pixels onto their project plane. Signed render minus sensor along the table axes.',
         signed_errors_mm=observations, mean_absolute_error_mm=scores, heldout_heights=heights,
         dimensions_m={'before':table_dimensions(geometry['prior_corners']),'after':table_dimensions(fit['corners'])},
         heldout_touch_edges=tactile_edges, initial_bounds_m=geometry['prior_bounds'], final_bounds_m=fit['bounds']))


if __name__ == '__main__':
    verify(*map(Path,sys.argv[1:]))
