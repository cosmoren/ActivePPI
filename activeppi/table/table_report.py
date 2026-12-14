"""Validate frozen tabletop geometry on independent contacts and render whole-scene comparisons."""
import hashlib
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from activeppi.files import load, save, sheet
from activeppi.lighting.calibrate_lighting import metrics
from activeppi.paths import ROOT
from activeppi.table.table_edges import SIDES
from activeppi.table.table_geometry import affine, project_layer


def contact_map(run, fit, train, train_recs, held, held_recs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False,'font.size':10})
    rows=[]
    train_direct={r['prefix']+r['point'] for r in train_recs if 'point' in r}
    hold_direct={r['prefix']+r['point'] for r in held_recs if 'point' in r}
    for records,pts,is_hold in [(train_recs,train,False),(held_recs,held,True)]:
        for rec in records:
            if rec['request']['type']!='bracket':continue
            ordinal=records.index(rec)  # each record belongs to a batch with local pNN keys
            siblings=[x for x in records[:ordinal] if x['prefix']==rec['prefix']]
            prefix=rec['prefix']+f'p{len(siblings)+1:02}'
            sample=[p for p in pts if p['id'].startswith(prefix)]
            if sample:rows.append((rec['request']['side'],is_hold,sample))
    fig,(ax,right)=plt.subplots(1,2,figsize=(13,6),gridspec_kw={'width_ratios':[1.5,1]})
    colors={'old':'#a46729','new':'#087c77','hit':'#156a5d','miss':'#c54937','hold':'#6d4fa1'}
    for name,title,style,c in [('prior_corners','校准前','--',colors['old']),('fit_corners','校准后','-',colors['new'])]:
        xy=np.array(fit[name])[:,:2]*100
        ax.plot(*np.r_[xy,xy[:1]].T,ls=style,c=c,lw=2,label=title)
    for pts,ids,valid in [(train,train_direct,False),(held,hold_direct,True)]:
        for i,p in enumerate(pts):
            x,y=np.array(p['xy'])*100
            direct=p['id'] in ids
            mark='D' if valid and direct else 'o' if p['supported'] else 'x'
            color=colors['hold'] if valid and p['supported'] else colors['hit'] if p['supported'] else colors['miss']
            ax.scatter(x,y,s=40 if direct else 22,c=color,marker=mark,zorder=3)
            if direct:ax.annotate(('V' if valid else 'T')+str(i+1),(x,y),xytext=(3,5),textcoords='offset points',fontsize=9)
    ax.set_aspect('equal',adjustable='box');ax.set(xlabel='基座 x（cm）',ylabel='基座 y（cm）',title='整桌轮廓与各次按压指令位置')
    ax.grid(alpha=.2);ax.legend(loc='upper right');ax.margins(.10)
    right.axvline(0,color=colors['new'],ls='--',lw=1.5,label='拟合边线')
    labels=[]
    for i,(side,valid,pts) in enumerate(rows):
        axis=0 if side in ('left','right') else 1;normal=np.array(fit['basis'])[:,axis]
        sign=1 if side in ('front','left') else -1
        labels.append(('复验' if valid else '训练')+' '+side+' '+str(i+1))
        for p in pts:
            inward=sign*(np.array(p['footprint'])@normal-fit['fit_bounds'][side])
            val=float(inward.max()*1000)
            right.scatter(val,i,c=colors['hit'] if p['supported'] else colors['miss'],marker='o' if p['supported'] else 'x',s=32,alpha=.86)
    right.set_yticks(range(len(labels)),labels);right.set_xlabel('双指前缘到拟合边线的距离（mm，正值朝桌内）');right.set_title('各截面的跨边复测');right.grid(alpha=.22)
    if not rows:right.text(.5,.5,'无跨边测量',transform=right.transAxes,ha='center')
    fig.legend(handles=[Line2D([],[],ls='',marker='o',color=colors['hit'],label='支撑'),Line2D([],[],ls='',marker='x',color=colors['miss'],label='未在平面确认支撑'),Line2D([],[],ls='',marker='D',color=colors['hold'],label='独立复验点')],loc='lower center',ncol=3)
    fig.tight_layout(rect=[0,.08,1,1]);fig.savefig(run/'contact-map.png',dpi=145,bbox_inches='tight');plt.close(fig)


def finish(run,fit,digest):
    from activeppi.table.touch import collected,edge_intervals
    train,tr=collected(run);held,hr=collected(run,True)
    plane=np.array(fit['plane']);old=np.array(fit['prior_corners']);oldplane=np.linalg.lstsq(np.c_[old[:,:2],np.ones(4)],old[:,2],rcond=None)[0]
    lookup={p['id']:p for p in held};checks=[]
    for row in hr:
        if 'point' not in row:continue
        p=lookup[row['prefix']+row['point']]
        if p['hit'] is None:continue
        x,y,z=p['hit']['xyz'];column=np.array([x,y,1])
        checks.append(dict(id=p['id'],requested_xy_m=p['xy'],actual_tip_xyz_m=[x,y,z],before_error_mm=float((oldplane@column-z)*1000),after_error_mm=float((plane@column-z)*1000),confirm_N=p['hit']['confirm_N'],last_descent_interval_mm=1000*(p['hit']['previous_tip_z']-z) if p['hit']['previous_tip_z'] is not None else None))
    if not checks:raise RuntimeError('No independent height contact confirmed; need new validation locations with model frozen.')
    edge_check=edge_intervals(held,hr,np.array(fit['basis']))
    for side,data in edge_check.items():
        for item in data:
            lo,hi=item['edge_range_m'];t=(lo+hi)/2
            item.update(before_midpoint_error_mm=1000*(fit['prior_bounds'][side]-t),after_midpoint_error_mm=1000*(fit['fit_bounds'][side]-t),after_distance_to_interval_mm=1000*max(0,lo-fit['fit_bounds'][side],fit['fit_bounds'][side]-hi))
    config=load(run/'project.json');base=load(run/'setup-private.json')
    matrix=(affine(fit['prior_corners'],fit['fit_corners'])@np.array(config['table_transform'])).tolist()
    config['versions']={'after':config['versions']['before']};config['table_transform']=matrix
    if not (run/'after.usda').exists():project_layer(run/'after.usda',Path(base['source']),matrix)
    save(run/'final-render.json',config)
    with (run/'final-render.log').open('w') as log:
        subprocess.run([sys.executable,'-u','-m','activeppi.lighting.lighting_render',str(run/'final-render.json')],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=400)
    scores={}
    for key,view,cam in [('whole-table','overview','camera3'),('camera3','home','camera3'),('camera1','home','camera1')]:
        items=[(label,run/n/view/(cam+'.png')) for n,label in [('before','项目侧 · 校准前'),('after','项目侧 · 校准后'),('observations','假真机 · 同视角原始 RGB')]]
        sheet([items],run/(key+'.png'),640)
        scores[key]={n:metrics(items[i][1],items[2][1]) for i,n in enumerate(['before','after'])}
        for n in ['before','after']:
            a,b=[load(run/name/view/'sensors.json')['base_from_camera'][cam] for name in [n,'observations']]
            if not np.allclose(a,b,atol=1e-5):raise ValueError('Review camera pose mismatch')
    assert hashlib.sha256((run/'frozen-geometry.json').read_bytes()).hexdigest()==digest
    contact_map(run,fit,train,tr,held,hr)
    def summary(key):
        a=np.array([p[key] for p in checks])
        return dict(mae_mm=float(np.abs(a).mean()),rms_mm=float(np.sqrt(np.mean(a**2))),max_abs_mm=float(np.abs(a).max()))
    save(run/'result.json',dict(model=load(run/'call-01/response.json')['model'],freeze_sha256=digest,fit=fit,prior_plane=oldplane.tolist(),
        independent_heights=checks,height_error_before=summary('before_error_mm'),height_error_after=summary('after_error_mm'),independent_edge_brackets=edge_check,
        points_count={'training':len(train),'validation':len(held)},rgb_comparison=scores,lights_source=base['source']))
    save(run/'all-points.json',{'training':train,'validation':held,'training_actions':tr,'validation_actions':hr})
