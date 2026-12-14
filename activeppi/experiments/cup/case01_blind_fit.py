"""Calibrate a parameterized project cup from RGB observations and rendered versions with GB10."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from activeppi.experiments.cup.cup_asset import BOUNDS, build
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT

def read(path):return json.loads(path.read_text())
def write(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2))
def rgb(path):return np.array(Image.open(path).convert('RGB'))
def blob(mask):
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'))
    if n<2:raise ValueError('No foreground in comparison')
    return (labels==1+stats[1:,cv2.CC_STAT_AREA].argmax()).astype('uint8')
def plate_mask(image,plate,box=None):
    dist=np.max(np.abs(image.astype(float)-plate),axis=2)
    fg=(dist>32)&(image.mean(2)>54)
    if box:
        x,y,w,h=box
        allowed=np.zeros_like(fg)
        allowed[y:y+h,x:x+w]=True
        fg&=allowed
    return blob(cv2.medianBlur(fg.astype('uint8'),5))

def compare(run,capture,version):
    metrics=[]; pairs=[]
    for p in read(capture/'photos.json'):
        name=Path(p['path']).name
        src=rgb(capture/p['path']); target=rgb(version/'render'/name)
        plate=rgb(run/'plates'/name)
        rough=rgb(run/'before'/'render'/name)
        x,y,w,h=cv2.boundingRect(plate_mask(rough,plate))
        margin=round(.35*max(w,h))
        x0=max(0,x-margin);y0=max(0,y-margin)
        x1=min(640,x+w+margin);y1=min(480,y+h+margin)
        box=(x0,y0,x1-x0,y1-y0)
        masks=[plate_mask(im,plate,box) for im in (src,target)]
        area=np.logical_or(*masks); overlap=np.logical_and(*masks)
        stats=[]
        for im,mask in zip((src,target),masks):
            eroded=cv2.erode(mask,np.ones((5,5),np.uint8))
            colors=im[eroded>0]
            stats.append({'bbox_xywh_px':cv2.boundingRect(mask),'area_px':int(mask.sum()),
                          'median_rgb8':np.median(colors,axis=0).round(1).tolist()})
        diff=np.abs(src.astype(float)-target)
        metrics.append({'photo':name,'roi_xywh_px':box,'observed':stats[0],'rendered':stats[1],
                        'rgb_mae_roi':round(float(diff[y0:y1,x0:x1].mean()),3),
                        'silhouette_iou_est':round(float(overlap.sum()/area.sum()),4)})
        pairs.append((src[y0:y1,x0:x1],target[y0:y1,x0:x1]))
    result={'views':metrics,'mean_rgb_mae_roi':round(float(np.mean([m['rgb_mae_roi'] for m in metrics])),3),
            'mean_silhouette_iou_est':round(float(np.mean([m['silhouette_iou_est'] for m in metrics])),4)}
    write(version/'fit.json',result)
    return result,pairs

def sheet(rows,path):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    canvas=Image.new('RGB',(4*320,len(rows)*278),'#16202a')
    draw=ImageDraw.Draw(canvas)
    for j,(label,images) in enumerate(rows):
        for i,im in enumerate(images):
            # The same pixel crop and enlargement for every asset at a given view.
            scale=min(320/im.shape[1],244/im.shape[0])
            pic=Image.fromarray(im).resize((round(im.shape[1]*scale),round(im.shape[0]*scale)),Image.Resampling.LANCZOS)
            x=i*320+(320-pic.width)//2;y=j*278+26+(244-pic.height)//2
            canvas.paste(pic,(x,y))
            draw.text((i*320+6,j*278+3),f'{label}   |   {["Wrist A","Wrist B","Base A","Base B"][i]}',font=font,fill='white')
    if path.suffix.lower() in ('.jpg','.jpeg'):
        canvas.save(path,quality=94)
    else:
        canvas.save(path)

def obj(props):return {'type':'object','properties':props,'required':list(props),'additionalProperties':False}
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path);ap.add_argument('capture',type=Path);ap.add_argument('current');ap.add_argument('next',nargs='?')
    args=ap.parse_args(); run=args.run.resolve();current=run/args.current
    stats,pairs=compare(run,args.capture,current)
    originals=[rgb(args.capture/p['path']) for p in read(args.capture/'photos.json')]
    sheet([('Sensor full frame',originals),('Sensor crop',[a for a,b in pairs]),('Project crop',[b for a,b in pairs])],current/'input.png')
    if args.next is None:return
    dest=run/args.next;dest.mkdir(exist_ok=False)
    model=GB10(ROOT/'config/gb10.toml')
    params=read(current/'params.json')
    previous=[]
    for loc in [run/'before',*sorted(run.glob('step-*'))]:
        if loc!=current and (loc/'fit.json').is_file():
            f=read(loc/'fit.json')
            previous.append({'settings':read(loc/'params.json'),'mean_rgb_mae':f['mean_rgb_mae_roi'],'mean_mask_iou':f['mean_silhouette_iou_est'],'rendered_rgb8_each_view':[v['rendered']['median_rgb8'] for v in f['views']]})
    prompt=('你是项目的资产校准模型。四列分别为两张腕部和两张持杯底部视图，第一排是四张假真机原图全景，第二排是各原图局部放大，第三排是项目杯子从相同视角、光照的渲染在同一区域放大。'
            '请直接输出下一版的全部绝对参数。你自己决定改动以及大小，参考杯口、杯底、侧壁轮廓、高光、色偏。'
            '高度、口外径、底外径、壁厚、足环凹深均以毫米表示，底径小于口径；albedo_linear_rgb 是线性反射率 RGB，取值0到1；'
            'reflection_roughness 越低高光越集中，reflection_weight 是反光强度。subsurface_weight 表示透光散射。'
            '渲染器会按你给出的参数生成网格和塑料材质并回传。若有 wrist_rgb_rim_measurement，sensor 是只用两张腕部 RGB 边缘和拍摄标定拟合出的尺寸估计，coarse_render_check 是同一测量器的项目粗杯自检，可自行判断。若有 local_color_response，sensor_minus_current_rgb8 是照片减渲染的逐通道亮度残差；三个试探分别将项目 R、G、B 线性反照率单独提高0.15，记录渲染像素的变化。可据此从当前参数估计补偿量。观测色值含光照、相机色彩响应；不可直接将像素当线性材质色。'
            '提供的前景框、面积、IoU 来自 RGB 背景差分的近似，姿势和遮挡可能有小误差。应看图核对。请说明依据和不确定性。\n'
            +json.dumps({'current_asset':params,'measurements':stats,'local_color_response':read(run/'rgb-response.json') if (run/'rgb-response.json').exists() else None,'wrist_rgb_rim_measurement':read(run/'rim-measurement.json') if (run/'rim-measurement.json').exists() else None,'earlier_trials':previous},ensure_ascii=False))
    numeric={k:{'type':'number','minimum':lo,'maximum':hi} for k,(lo,hi) in BOUNDS.items()}
    numeric['albedo_linear_rgb']={'type':'array','items':{'type':'number','minimum':0,'maximum':1},'minItems':3,'maxItems':3}
    schema=obj({'parameters':obj(numeric),'geometry_evidence':{'type':'string'},'surface_evidence':{'type':'string'},'uncertainty':{'type':'string'}})
    shutil.copyfile(current/'input.png',dest/'submitted.png')
    write(dest/'request.json',{'model':model.model,'text':prompt,'image':'submitted.png','schema':schema})
    decision,response,_=model.structured_vision((dest/'submitted.png').read_bytes(),prompt,'update_asset',schema,max_tokens=1600)
    write(dest/'qwen-response.json',response);write(dest/'decision.json',decision)
    build(dest/'cup.usdc',decision['parameters']);write(dest/'params.json',decision['parameters'])
    print(decision,flush=True)
if __name__=='__main__':main()
