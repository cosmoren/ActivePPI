"""Fit a tabletop from guarded probes and record the local Qwen decisions."""

import numpy as np

from activeppi.files import load, save
from activeppi.models.gb10 import LocalQwen
from activeppi.table.surface_estimates import plane_fit
from activeppi.table.table_edges import SIDES, axes, bounds
from activeppi.table.table_probe import in_probe_envelope


def actions(p):
    result=[dict(type='press',xy=(np.array(pair,float)/100).tolist()) for pair in p.get('press_cm',[])]
    for bracket in p.get('brackets',[]):
        side=bracket['side']
        if side not in SIDES:raise ValueError('side not recognized')
        result.append(dict(type='bracket',side=side,a=(np.array(bracket['a_cm'],float)/100).tolist(),b=(np.array(bracket['b_cm'],float)/100).tolist(),precision_mm=float(bracket['precision_mm'])))
    for v in p.get('look',[]):
        if len(v)!=3 or not (-.7<=v[0]/100<=.7 and .25<=v[1]/100<=.85 and -60<=v[2]<=60):raise ValueError('Invalid wrist view')
        result.append(dict(type='look',x=v[0]/100,y=v[1]/100,tilt=v[2]))
    if not result:raise ValueError('No probe or view requested')
    return result


def collected(run,validation=False):
    groups=sorted(run.glob(('validation-*' if validation else 'call-*')+'/probes'))
    points=[];records=[]
    for f in groups:
        if not (f/'complete').exists():continue
        prefix=f.parent.name+'/'
        rows=load(f/'points.json') if (f/'points.json').exists() else []
        for p in rows:points.append({**p,'id':prefix+p['key']})
        for rec in load(f/'results.json'):
            records.append({**rec,'prefix':prefix})
    return points,records


def plane_from(points,records):
    usable={r['prefix']+r['point'] for r in records if 'point' in r}
    xyz=[p['hit'] for p in points if p['id'] in usable and p['supported']]
    plane=plane_fit(xyz)
    return None if plane is None else plane.tolist()


def edge_intervals(points,records,basis):
    lookup={p['id']:p for p in points};intervals={s:[] for s in SIDES}
    for rec in records:
        if rec.get('status')!='bracketed':continue
        side=rec['request']['side'];axis=0 if side in ('left','right') else 1
        lower_side=side in ('left','front')
        leading=max if lower_side else min
        values=[]
        for typ in ('inside','outside'):
            p=lookup[rec['prefix']+rec[typ]]
            values.append(float(leading(np.asarray(p['footprint'])@basis[:,axis])))
        # Support must be on the interior side of the transition.
        if (lower_side and values[0]<=values[1]) or (not lower_side and values[0]>=values[1]):
            continue
        intervals[side].append({'inside':rec['prefix']+rec['inside'],'outside':rec['prefix']+rec['outside'],'edge_range_m':sorted(values),'command_width_mm':round(rec['width_mm'],2)})
    return intervals


def edge_routes(prior, candidates, brackets, records):
    """Route each unmeasured side using the probe envelope and attempted probes."""
    basis = axes(prior)
    limits = bounds(prior, basis)
    routes = {}
    for index, side in enumerate(SIDES):
        if brackets[side]:
            routes[side] = {'status': 'touch_confirmed'}
            continue

        axis = index // 2
        along = 1 - axis
        lo, hi = [limits[s] for s in SIDES[2*along:2*along+2]]
        visible = [line for line in candidates.values() if line['side'] == side]
        # The longest line and the project asset are search hints. Short lines
        # can be used to design probes, but clutter alone should not require one.
        coords = [limits[side]]
        if visible:
            coords.append(max(visible, key=lambda line: line['span_m'])['coord'])
        # Leave room for a probe on each side of the candidate edge.
        sections = np.zeros((len(coords), 101, 2, 2))
        sections[..., axis] = np.asarray(coords)[:, None, None] + [-.01, .01]
        sections[..., along] = np.linspace(lo, hi, 101)[None, :, None]
        possible = in_probe_envelope(sections @ basis.T).all(axis=-1)
        if not possible.any():
            routes[side] = {'status': 'outside_probe_envelope'}
            continue

        hints = coords + [line['coord'] for line in visible]
        attempts = []
        for record in records:
            request = record['request']
            if request.get('type') != 'bracket' or request.get('side') != side:
                continue
            ends = np.asarray([request['a'], request['b']], dtype=float)
            if ends.shape != (2, 2) or not in_probe_envelope(ends).all() or not 2 <= request['precision_mm'] <= 35:
                continue
            section = ends @ basis
            lower, upper = sorted(section[:, axis])
            if not lo <= section[:, along].mean() <= hi or not any(lower < c < upper for c in hints):
                continue
            outcome = record.get('error') or record.get('status')
            if outcome == 'bracketed':
                outcome = 'support transition inconsistent with the requested side'
            if outcome:
                attempts.append({'step': record['prefix'].rstrip('/'), 'request': request, 'outcome': outcome})

        routes[side] = {'status': 'touch_inconclusive' if attempts else 'needs_touch_attempt',
                        'attempts': attempts}
    return routes


def touch_fit(prior, plane, brackets, routes):
    pending = [side for side, route in routes.items() if route['status'] == 'needs_touch_attempt']
    if pending:
        raise ValueError('请针对以下边先选一处包络内的安全跨边触测再结束：' + ', '.join(pending))
    sources = {side: 'touch' if brackets[side] else 'prior' for side in SIDES}
    return {**derive(prior, plane, sources, {}, brackets), 'edge_routes': routes}


def derive(prior,plane,selected,candidates,brackets):
    basis=axes(prior);old=bounds(prior,basis);new=old.copy()
    for s in SIDES:
        source=selected[s]
        if source=='prior':continue
        if source in ('touch','bracket'):
            if not brackets[s]:raise ValueError('No support transition for '+s)
            new[s]=float(np.median([np.mean(b['edge_range_m']) for b in brackets[s]]))
        else:
            c=candidates[source]
            if c['side']!=s:raise ValueError('Wrong side for '+source)
            new[s]=c['coord']
    if new['right']<=new['left'] or new['back']<=new['front']:raise ValueError('Degenerate bounds')
    coords=np.array([[new['left'],new['front']],[new['right'],new['front']],[new['right'],new['back']],[new['left'],new['back']]])@basis.T
    pts=np.c_[coords,np.c_[coords,np.ones(4)]@plane]
    return dict(prior_corners=prior,fit_corners=pts.tolist(),plane=plane,basis=basis.tolist(),prior_bounds=old,fit_bounds=new,edge_sources=selected,training_edge_brackets=brackets)


def rounded(v):
    if isinstance(v,float):return round(v,4)
    if isinstance(v,dict):return {k:rounded(t) for k,t in v.items()}
    if isinstance(v,list):return [rounded(t) for t in v]
    return v


def projected(xyz,K,T):
    p=(np.array(xyz)-T[:3,3])@T[:3,:3]@K.T
    return p[:,:2]/p[:,2,None]


class TableQwen(LocalQwen):
    effort = 'low'


def request_model(model,folder,prompt,image):
    schema={'type':'object','properties':{'action':{'type':'string','enum':['measure','finish']},'parameters':{'type':'string'},'reason':{'type':'string'}},'required':['action','parameters','reason'],'additionalProperties':False}
    save(folder/'request.json',dict(text=prompt,image=image.name,schema=schema))
    d,res,_=model.structured_vision(image.read_bytes(),prompt,'table_geometry_action',schema,max_tokens=2600)
    res['choices'][0]['message'].pop('reasoning',None);save(folder/'response.json',res);save(folder/'decision.json',d)
    return d
