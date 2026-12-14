"""Blind lamp localization on original wrist frames, after a completed sky scan."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from activeppi.files import load, save, sheet
from activeppi.lighting.hemisphere_map import blobs_on_sphere, hemisphere_grid, project
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT

PROMPT = ('只看这一张腕部相机原图。找出能从图像外观辨认的发光灯具。不要预设一定有灯。'
          '普通受照墙面、光斑、窗户、天空、机械臂和反射不要算作灯具。'
          '若看到可辨认的灯，沿每块可见发光面的边缘按顺序给出多边形顶点，'
          '只圈可见部分。坐标按整张图片归一化到0到1000，原点左上，[x,y]。'
          '给出可见证据与安装部位，部位不清楚填unknown。没有可辨认灯具则返回空列表。')
coord = dict(type='integer', minimum=0, maximum=1000)
point = dict(type='array',items=coord,minItems=2,maxItems=2)
lamp_schema = dict(type='object',properties=dict(
    mount=dict(type='string',enum=['ceiling','wall','standing','other','unknown']),
    evidence=dict(type='string'),polygon=dict(type='array',items=point,minItems=3,maxItems=14)),
    required=['mount','evidence','polygon'],additionalProperties=False)
SCHEMA = dict(type='object',properties=dict(lamps=dict(type='array',items=lamp_schema)),
              required=['lamps'],additionalProperties=False)


def fit_outline(rgb, polygon):
    """Fit a local RGB edge around a model polygon. Preserve its interior seed."""
    h,w = rgb.shape[:2]
    pts = np.rint(np.array(polygon)*[(w-1)/1000,(h-1)/1000]).astype('int32')
    seed = np.zeros((h,w),np.uint8)
    cv2.fillPoly(seed,[pts],1)
    if seed.sum()<64 or seed.all():
        return seed
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31))
    exterior = cv2.dilate(seed,kernel)
    interior = cv2.erode(seed,kernel)
    if not interior.any() or exterior.all():
        return seed
    gc = np.where(exterior,cv2.GC_PR_BGD,cv2.GC_BGD).astype('uint8')
    gc[seed>0] = cv2.GC_PR_FGD
    gc[interior>0] = cv2.GC_FGD
    cv2.grabCut(rgb,gc,None,np.zeros((1,65),float),np.zeros((1,65),float),3,cv2.GC_INIT_WITH_MASK)
    return (gc%2).astype('uint8')


def draw_outline(rgb, mask):
    result = rgb.copy()
    contours,_ = cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(result,contours,-1,(255,125,16),2,cv2.LINE_AA)
    return Image.fromarray(result)


def review(run):
    survey_dir = run/'wrist-survey'
    survey,plan = load(survey_dir/'survey.json'),load(survey_dir/'scan-plan.json')
    if not survey['angular']['complete'] or survey['target']!='upper':
        raise ValueError('Expected a completed upper-hemisphere survey')
    out = survey_dir/'qwen-originals'
    out.mkdir(exist_ok=True)
    cam = plan['camera']
    model = GB10(ROOT/'config/gb10.toml')
    save(out/'request.json',dict(prompt=PROMPT,schema=SCHEMA,model=model.model))
    keys = list(survey['views'])
    def classify(key):
        path = out/(key+'.json')
        if not path.is_file():
            raw = run/'observations'/key/(cam+'.png')
            result,response,latency = model.structured_vision(raw.read_bytes(),PROMPT,'visible_lamps',SCHEMA,max_tokens=1600)
            if response['model']!=model.model:
                raise RuntimeError('Unexpected inference model')
            tmp = path.with_suffix('.tmp')
            save(tmp,dict(view=key,photo=str(raw.relative_to(run)),decision=result,response=response,wall_s=latency))
            tmp.replace(path)
        return load(path)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(classify,keys))
    rays=hemisphere_grid()
    votes=np.zeros(rays.shape[:2],np.uint16)
    counts=votes.copy()
    observations=[]
    K=np.array(plan['intrinsics_K'])
    for result in results:
        key=result['view']; folder=run/'observations'/key
        pose=np.array(load(folder/'sensors.json')['base_from_camera'][cam])
        u,v,valid=project(rays,pose[:3,:3],K,plan['roi_xyxy'])
        clear=cv2.imread(str(folder/'wrist-clear.png'),0)
        valid &= cv2.remap(clear,u,v,cv2.INTER_NEAREST)>0
        counts+=valid
        mask=np.zeros(clear.shape,np.uint8)
        rgb=np.asarray(Image.open(run/result['photo']).convert('RGB'))
        for lamp in result['decision']['lamps']:
            fitted=fit_outline(rgb,lamp['polygon'])
            projected=valid & (cv2.remap(fitted,u,v,cv2.INTER_NEAREST)>0)
            if projected.any():
                observations.append((key,lamp['mount'],projected))
            mask|=fitted
        if mask.any():
            draw_outline(rgb,mask).save(out/(key+'-outline.png'))
        votes+=valid & (cv2.remap(mask,u,v,cv2.INTER_NEAREST)>0)
    # Require at least two agreeing views and support in at least half the
    # observations of each direction. Preserve individual decisions separately.
    consensus=(votes>=2)&(2*votes>=counts)
    pano=np.asarray(Image.open(survey_dir/'upper-hemisphere.png').convert('RGB'))
    marked=draw_outline(pano,consensus)
    regions=[]
    for region in blobs_on_sphere(consensus):
        supports=[(key,mount,int((m&region).sum())) for key,mount,m in observations if (m&region).any()]
        if not supports:
            continue
        weighted=rays[region]*np.sqrt(np.maximum(0,1-rays[region,2]**2))[:,None]
        direction=weighted.sum(axis=0)
        direction/=np.linalg.norm(direction)
        az,el=np.rad2deg([np.arctan2(direction[1],direction[0]),np.arcsin(direction[2])])
        regions.append(dict(cells=int(region.sum()),bearing_deg=float(az),elevation_deg=float(el),
            views=sorted({k for k,_,_ in supports}),ceiling_views=sorted({k for k,m,_ in supports if m=='ceiling'}),
            example=max(supports,key=lambda item:item[2])[0]))
    regions.sort(key=lambda row:-row['cells'])
    marked.save(out/'lamp-panorama.png')
    Image.fromarray(consensus.astype('uint8')*255).save(out/'lamp-mask.png')
    positives=[row['view'] for row in results if row['decision']['lamps']]
    save(out/'result.json',dict(model=model.model,reviewed_frames=len(keys),positive_frames=positives,regions=regions))
    cards=[]
    for row in results:
        if not row['decision']['lamps']:
            continue
        key=row['view']
        raw='../../'+row['photo']
        reasons=' '.join(escape(lamp['evidence']) for lamp in row['decision']['lamps'])
        cards.append(f'<section><h2>{key}</h2><p>{reasons}</p><a href="{raw}">'
                     f'<img loading="lazy" src="{raw}" alt="腕部原图"></a> '
                     f'<img loading="lazy" src="{key}-outline.png" alt="同帧轮廓"></section>')
    (out/'gallery.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8">'
        '<title>腕部灯面观测</title><style>body{font:16px system-ui;max-width:1200px;margin:2em}'
        'img{width:47%;height:auto}header img{width:100%}</style><header><h1>腕部原图与灯面轮廓</h1>'
        '<img src="lamp-panorama.png" alt="多视角一致的灯面"><p>下方每组左边为原图，'
        '右边为 Qwen 圈选后按 RGB 边缘细化的轮廓。</p></header>'+''.join(cards)+'</html>',encoding='utf-8')
    if regions:
        key=regions[0]['example']
        sheet([[('腕部原图 '+key,run/'observations'/key/(cam+'.png')),('同帧灯面轮廓',out/(key+'-outline.png'))]],
              out/'example.jpg',540)
    print(f'{len(keys)} reviewed, {len(positives)} positive, {len(regions)} consensus regions',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    review(parser.parse_args().run.resolve())
