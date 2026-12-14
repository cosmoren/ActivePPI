"""Review a completed sensor survey and optionally sample an external real-video reference."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from activeppi.files import write_json

def review(out,videos):
    read=lambda p:json.loads(p.read_text())
    data=read(out/'estimates.json')
    material_dir=out
    supplementary=out/'material-check'
    if (supplementary/'result.json').is_file() and 'material' in read(supplementary/'result.json')['estimates']:
        material_dir=supplementary
        data['material']=read(material_dir/'result.json')['estimates']['material']
    cal=read(out/'calibration.json')['cameras'];actions=read(out/'actions.json')
    pl=data['plane'];coef=np.array(pl['z_eq_ax_by_c'])
    fixed=cal['camera3'];T=np.array(fixed['matrix']);K=np.array(fixed['intrinsics_K'])
    def pixel(xyz):
        v=K@(T[:3,:3].T@(np.array(xyz)-T[:3,3]))
        return tuple(map(int,np.rint(v[:2]/v[2])))
    pic=Image.open(out/'initial/camera3.png').convert('RGB');pen=ImageDraw.Draw(pic)
    boundary=out/'boundary-check'
    edge_results=read(boundary/'result.json') if (boundary/'result.json').exists() else {}
    accepted=[]
    for idx,event in enumerate(edge_results.get('history',[])):
        result=event.get('outcome',{})
        if result.get('bracketed'):
            xy=np.array(result['points_xy_m'])
            mid=xy.mean(0)
            u,v=pixel([*mid,coef@[*mid,1]])
            pen.ellipse((u-6,v-6,u+6,v+6),fill='#00eaff',outline='black')
            traces=read(boundary/f'{idx:02d}-presses.json')
            observations=[]
            for target in xy:
                trace=min(traces,key=lambda t:np.linalg.norm(np.array(t['requested_xy_m'])-target))
                if trace['supported_at_plane']:
                    pt=trace['contact']['xyz']
                else:
                    pt=min((t['tip_xyz'] for t in trace['trace']),
                           key=lambda v:abs(v[2]-coef@[*v[:2],1]))
                observations.append({'tip_xyz_m':pt,'supported':trace['supported_at_plane']})
            accepted.append({'supported_and_unsupported_command_xy_m':xy.tolist(),
                             'encoder_tip_near_plane':observations,'command_interval_mm':result['request_interval_mm']})
    hits=[]
    for i,entry in enumerate(pl['contacts']+[pl['heldout']]):
        hold=i==len(pl['contacts'])
        hit=entry['contact']
        x,y=entry['requested_xy_m']
        pos=hit['xyz'] if hit else [x,y,coef@[x,y,1]]
        u,v=pixel(pos)
        color='#ff3262' if hold else ('#54ff75' if hit else '#ffbd31')
        pen.ellipse((u-5,v-5,u+5,v+5),fill=color,outline='black')
        pen.text((u+7,v-6),('test' if hold else str(i+1)) + ('' if hit else ' miss'),fill=color,stroke_width=1,stroke_fill='black')
        if hit and not hold:hits.append(pos)
    pic.save(out/'contact-map.jpg',quality=94)
    xyz=np.array(hits); residual=xyz[:,2]-np.c_[xyz[:,:2],np.ones(len(xyz))]@coef
    qa={'training_contact_count':len(hits),'rms_training_mm':float(1000*np.sqrt(np.mean(residual**2))),
        'validation_contact_mm':pl['heldout_abs_error_mm'],'tilt_degrees':float(np.degrees(np.arctan(np.linalg.norm(coef[:2])))),
        'stop_calls':[a['call'] for a in actions if a['tool']['name'].startswith('end_') and a['result']=='ok']}
    coarse=[]
    positive=[t for t in pl['contacts'] if t['contact'] and abs(t['contact']['xyz'][2]-coef@[*t['contact']['xyz'][:2],1])<.009]
    for miss in (t for t in pl['contacts'] if not t['contact']):
        if positive:
            xy=np.array(miss['requested_xy_m'])
            hit=min(positive,key=lambda t:np.linalg.norm(np.array(t['requested_xy_m'])-xy))
            coarse.append({'unsupported_command_xy':xy.tolist(),'nearest_supported_command_xy':hit['requested_xy_m'],
                           'separation_m':float(np.linalg.norm(np.array(hit['requested_xy_m'])-xy))})
    qa['sampled_support_transitions']=coarse
    qa['bracketed_crossings']=accepted
    qa['material_session']=str(material_dir.relative_to(out))
    qa['illumination_validation']=data['illumination']['heldout']
    if 'material' in data:qa['material_validation']=data['material']['heldout']
    if videos:
        streams=sorted(videos.glob('observation.images.*'))
        eps=sorted(set.intersection(*[set(p.name for p in d.glob('*.mp4')) for d in streams]))
        name=eps[0];items=[];files=[]
        for d in streams:
            cap=cv2.VideoCapture(str(d/name));ok,im=cap.read()
            if not ok:raise RuntimeError('Unable to decode '+str(d/name))
            files.append({'stream':d.name,'file':str((d/name).resolve()),'fps':cap.get(cv2.CAP_PROP_FPS),'width':im.shape[1],'height':im.shape[0],'frame':0})
            cap.release()
            cam=d.name.split('.')[-1]
            items.append((cam,Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),Image.open(out/('initial/'+cam+'.png'))))
        preview=Image.new('RGB',(3*384,2*312),'#1b242e');draw=ImageDraw.Draw(preview)
        for i,(cam,real,sim) in enumerate(items):
            for j,(label,img) in enumerate([('Real video  /  episode 0  /  frame 0',real),('Simulation  /  initial observation',sim)]):
                preview.paste(img.resize((384,288)),(384*i,312*j+22))
                draw.text((384*i+5,312*j+2),cam+'  |  '+label,fill='white')
        preview.save(out/'real-reference.jpg',quality=94)
        qa['external_reference']={'common_episodes':len(eps),'files':files,'use':'Illustrative, not pose-matched or used for fitting.'}
    light=data['illumination']; mat=data.get('material',{})
    qa['source_sessions']={'plane_and_light':'.','material':str(material_dir.relative_to(out)),'boundary':'boundary-check'}
    qa['plane']={'z_eq_ax_by_c':coef.tolist(),'frame':'UR base, metres','press_trace':'call-*/press.json'}
    qa['light']={'map':'directional-rgb.png','observed_sphere_fraction':light['solid_angle_fraction'],
                 'dominant_bright_regions':light['bright_region_candidates_not_emitter_count'],
                 'hypothesis':light['model_hypothesis'],'uncertainty':light['uncertainty']}
    if mat:
        qa['material']={k:mat[k] for k in ('material_hypothesis','roughness_initial','observed_median_srgb8','covered_area_m2','multi_view_area_m2','uncertainty')}
        qa['material']['asset']=str((material_dir/'surface.usda').relative_to(out))
        qa['material']['model_stop_call']=[a['call'] for a in read(material_dir/'actions.json') if a['tool']['name']=='end_material' and a['result']=='ok']
    qa['boundary_scope']='Only bracketed tool-centre crossings are contact-supported. Raw model statements and RGB-only lines are hypotheses. Side boundaries and workspace beyond tested crossings remain unknown.'
    if mat:
        sky_view=max(light['training_views'],key=lambda v:v['el'])
        panels=[('Wrist  /  upper hemisphere',Image.open(out/sky_view['file'])),
                ('Support  /  touches and edge checks',pic),
                ('Wrist  /  held-out surface view',Image.open(material_dir/mat['heldout_view']['file']))]
        canvas=Image.new('RGB',(1080,295),'#1b242e')
        header=ImageDraw.Draw(canvas)
        for i,(label,img) in enumerate(panels):
            header.text((360*i+5,4),label,fill='white')
            canvas.paste(img.convert('RGB').resize((360,270),Image.Resampling.LANCZOS),(360*i,23))
        canvas.save(out/'overview.jpg',quality=94)
    qa['boundary_stop']=edge_results.get('status','pending')
    qa['checks']={
        'illumination_heldout_has_overlap':bool(light['heldout']['overlap']>0),
        'plane_has_independent_contact':pl['heldout_abs_error_mm'] is not None,
        'physical_boundary_bracket_observed':bool(accepted),
        'texture_has_multiview_and_heldout_support':bool(mat and mat['multi_view_area_m2']>0 and mat['heldout']['shared_area_m2']>0),
    }
    write_json(out/'review.json',qa)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--real-videos',type=Path)
    a=p.parse_args();review(a.run,a.real_videos)
