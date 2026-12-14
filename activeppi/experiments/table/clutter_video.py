"""Render the recorded RGB triplets in capture order, without replaying motion."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import textwrap
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from activeppi.files import load
from activeppi.paths import DEFAULT_WORKCELL

@lru_cache(maxsize=None)
def font(size,bold=False):
    return ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-'+('Bold' if bold else 'Regular')+'.ttc',size,index=2)

def title(d,x,y,txt,size,color='white',bold=False):d.text((x,y),txt,font=font(size,bold),fill=color,anchor='lt')

PHASE={'initial':'观察初始桌面','end':'回合结束','approach':'接近测点','tare':'空载腕力采样','descend':'指尖下探','force check':'腕力复核','retract':'回撤','blocked':'执行器拦截','change view':'调整腕部视角'}

def movie(run):
    rows=[json.loads(x) for x in (run/'timeline.jsonl').read_text().splitlines()];out=run/'clutter-probing.mp4';fps=18
    ref=load(run/'initial/sensors.json');T=np.asarray(ref['base_from_camera']['camera3']);K=np.asarray(load(DEFAULT_WORKCELL/'ur5e_workcell/configs/cameras.json')['camera3']['intrinsics_K']);plane=load(run/'frozen-geometry.json')['plane'] if (run/'frozen-geometry.json').exists() else None
    captured=load(run/'capture-views.json');labels={'camera3':'固定俯视','camera1':'斜视固定相机','right':'右侧固定相机','left':'左侧固定相机','unknown':'固定 RGB'}
    cuts={};count=0;last=None;previous_group=None
    decisions={p.parent.name:load(p) for p in run.glob('call-*/decision.json')}
    video=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x766','-r',str(fps),'-i','-','-c:v','libx264','-threads','3','-crf','19','-preset','fast','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],stdin=subprocess.PIPE)
    for i,s in enumerate(rows):
        im=Image.open(run/'frames'/f'{i:05}.jpg');page=Image.new('RGB',(1280,766),'#152226');d=ImageDraw.Draw(page)
        group=s['group'];state=s['phase'];xy=s.get('xy');key=(group,s['action'],tuple(xy or []));change=key!=last
        last=key;flag=('独立复验' if group.startswith('validation') else '自主测量') if xy else '固定相机观测'
        title(d,16,13,'杂物桌面盲测',28,'#f1f7f5',True);title(d,232,18,flag+'  /  '+PHASE.get(state,state),23,'#ffbd90' if state=='blocked' else '#91ded0',True)
        title(d,988,20,f"仿真时间  {s['time_s']-rows[0]['time_s']:6.1f} 秒",20,'#c5d3d4')
        bx,by,bw,bh=14,66,832,624;page.paste(im.crop((0,0,640,480)).resize((bw,bh),Image.Resampling.BILINEAR),(bx,by))
        for j,(label,y) in enumerate([(labels[captured[i][1]],66),('腕部相机',387)]):
            tile=im.crop(((j+1)*640,0,(j+2)*640,480)).resize((400,300),Image.Resampling.BILINEAR);page.paste(tile,(861,y));d.rectangle((861,y,1015,y+28),fill='#23373a');title(d,869,y+5,label,17,'white')
        d.rectangle((bx,by,bx+150,by+30),fill='#23373a');title(d,bx+8,by+5,labels[captured[i][0]],18)
        if xy and plane is not None and captured[i][0]=='camera3':
            xyz=np.r_[xy,np.dot(plane,[*xy,1])];p=(xyz-T[:3,3])@T[:3,:3]@K.T;u,v=np.rint(p[:2]/p[2]*1.3).astype(int);u+=bx;v+=by
            col='#ff9b79' if state=='blocked' else '#ffdc80';d.ellipse((u-14,v-14,u+14,v+14),outline=col,width=2);d.line((u-5,v,u+5,v),fill=col,width=2);d.line((u,v-5,u,v+5),fill=col,width=2)
        if xy:
            action='按压' if s['action']=='press' else '补拍';title(d,16,704,f'{action}目标（基座厘米）  x {xy[0]*100:+.1f}   y {xy[1]*100:.1f}',22,'#ffdc80',True)
        else:title(d,16,704,'三路 RGB 同步采集',22,'#ffdc80',True)
        if state=='blocked':msg='路径或下探未获准，结果反馈给 Qwen'
        elif state=='force check':msg='保持当前指令，再次采样腕力以确认接触'
        elif group.startswith('validation'):msg='项目侧几何已冻结，当前触点仅用于验收'
        else:msg='圆环是请求的位置；观测与动作按实际顺序播放'
        title(d,600,706,msg,20,'#c2d5d2');title(d,16,742,'传感器实录   /   常规段约 3.6 倍速，动作切换处短暂停留',15,'#9fb3b4')
        if group not in cuts:cuts[group]=count/fps
        if group!=previous_group and group.startswith(('call-','validation-')):
            card=page.copy();cd=ImageDraw.Draw(card);cd.rounded_rectangle((55,334,1216,628),radius=16,fill='#15272c',outline='#89c7bb',width=2)
            validation=group.startswith('validation-');source=('call-'+group.split('-')[-1]) if validation else group
            title(cd,83,358,'几何已冻结 · 独立复验' if validation else f'Qwen 第 {int(group.split("-")[-1])} 次决策',28,'#a1e5d5',True)
            reason=decisions.get(source,{}).get('reason','')
            for j,line in enumerate(textwrap.wrap(reason,width=42)[:4]):title(cd,83,415+j*39,line,23,'#f2f5f2')
            title(cd,83,593,'模型当时的判断，测量结果见后续画面。',17,'#b7c5c0')
            raw=card.tobytes()
            for _ in range(50):video.stdin.write(raw)
            count+=50
        previous_group=group
        repeat=1
        if change:repeat=9
        if state=='blocked' and (i==0 or rows[i-1]['phase']!='blocked'):repeat=16
        if state=='force check' and (i==0 or rows[i-1]['phase']!='force check'):repeat=6
        if i in (0,len(rows)-1):repeat=22
        video.stdin.write(page.tobytes()*repeat);count+=repeat
    if (run/'review.json').exists():
        review=load(run/'review.json');final=Image.new('RGB',(1280,766),'#152226');dd=ImageDraw.Draw(final)
        title(dd,35,34,'回合结束 · 传感器复核',34,'#afe5d9',True)
        pair=Image.open(run/'cup-comparison.jpg');final.paste(pair.resize((1188,361)),(46,110))
        for j,c in enumerate(review['cups']['camera3']):
            value='遮挡' if c['final_px'] is None else f"{c['final_px']:.2f} 像素"
            title(dd,50+j*400,491,f'{j+1} 号杯首末位移   {value}',22,'#f7e0a1')
        checks=[(side,x) for side,items in review.get('edge_checks',{}).items() for x in items]
        if checks:
            side,e=checks[0];label={'front':'前','back':'后','left':'左','right':'右'}[side]
            msg=f"{label}边独立触测区间宽 {e['interval_width_mm']:.1f} mm，拟合边线距区间中点 {abs(e['midpoint_error_mm']):.1f} mm。"
        elif review.get('coarse_endpoint_checks'):
            width=review['coarse_endpoint_checks'][0]['width_mm']
            msg=f'独立触点给出 {width:.1f} mm 宽的前边区间，继续二分时路径被拦截。'
        else:msg='本轮缺少成功夹住桌边的独立触测区间。'
        title(dd,50,566,msg,25,'white');title(dd,50,666,'位移来自同一固定相机的杯子轮廓中心。遮挡帧与逐边证据见测量记录。',20,'#b7c5c0')
        cuts['review']=count/fps;raw=final.tobytes()
        for _ in range(78):video.stdin.write(raw)
        count+=78
    video.stdin.close();rc=video.wait()
    if rc:raise RuntimeError(f'ffmpeg exit {rc}')
    (run/'video-chapters.json').write_text(json.dumps(dict(fps=fps,frames=count,capture_frames=len(rows),starts_s=cuts),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);movie(p.parse_args().run)
