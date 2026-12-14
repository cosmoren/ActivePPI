"""Review a frozen RGB survey with local Qwen and publish its image evidence."""
import argparse
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from activeppi.files import load, report_font, save, sheet
from activeppi.lighting.wrist_light_survey import identify_sources
from activeppi.models.gb10 import GB10
from activeppi.paths import ROOT

NAMES = dict(lamp='灯具', window='明窗', sky='天空', reflection='反光', surface='受照表面', uncertain='未判明')
EMITTERS = {'lamp', 'window', 'sky'}


def review(run):
    out = run/'wrist-survey'
    survey = load(out/'survey.json')
    angles = survey['angular']
    if not angles['complete']:
        raise ValueError('Source review requires a completed sensor scan')
    sources = angles['sources']
    plan = load(out/'scan-plan.json')
    model = GB10(ROOT/'config/gb10.toml')
    tags = identify_sources(run,sources,model,camera=plan['camera'])
    x0,y0,x1,y1 = plan['roi_xyxy']
    labels = np.asarray(Image.open(out/'source-regions.png'))
    base = Image.open(out/('full-sphere.png' if survey['target']=='sphere' else 'upper-hemisphere.png')).convert('RGB')
    display = np.array(base)
    rows, cards, marks = [], [], []
    for src in sources:
        sid = src['id']
        tag = tags[sid]
        kind = tag['kind']
        mask = labels==src['mask_label']
        color = (255,142,36) if kind in EMITTERS else (67,215,239)
        contours,_ = cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(display,contours,-1,color,1)
        evidence = src['evidence']
        az,el = src['azimuth_deg'],src['elevation_deg']
        # Keep a marker inside the component even for a long or seam-crossing patch.
        y,x = np.nonzero(mask)
        height_per_degree = labels.shape[0]/(180 if survey['target']=='sphere' else 90)
        px,py = (az+180)*labels.shape[1]/360,(90-el)*height_per_degree
        dx = np.abs(x-px)
        idx = np.argmin(np.minimum(dx,labels.shape[1]-dx)**2+(y-py)**2)
        marks.append((int(x[idx]),int(y[idx]),sid,color,kind))
        row = dict(id=sid,mask_label=src['mask_label'],azimuth_deg=az,elevation_deg=el,
                   solid_angle_sr=src['solid_angle_sr'],kind=kind,evidence=tag['evidence'])
        body = ''
        if evidence:
            def margin(ref):
                u,v = ref['patch_uv']
                return min(u-x0,x1-u,v-y0,y1-v)
            # Pick among the photographs actually used for Qwen's appearance review.
            used = [evidence[i] for i in np.linspace(0,len(evidence)-1,min(len(evidence),3),dtype=int)]
            ref = max(used,key=margin)
            raw = run/'observations'/ref['view']/(plan['camera']+'.png')
            folder = out/'identifications'/sid
            with Image.open(raw) as im:
                marked = im.convert('RGB')
            u,v = ref['patch_uv']
            draw = ImageDraw.Draw(marked)
            draw.ellipse((u-8,v-8,u+8,v+8),outline=color,width=2)
            marked.save(folder/'marked.jpg',quality=94)
            row.update(photo=str(raw.relative_to(run)),patch_uv=ref['patch_uv'])
            body = (f'<a href="../{row["photo"]}"><img loading="lazy" src="../{row["photo"]}" alt="腕部原图"></a> '
                    f'<img loading="lazy" src="identifications/{sid}/marked.jpg" alt="同帧定位">')
        rows.append(row)
        cards.append(f'<section><h2>{sid} · {NAMES[kind]}</h2><p>方位 {az:.1f}°，仰角 {el:.1f}°。'
                     f'{escape(tag["evidence"])}</p>{body}</section>')
    marked = Image.fromarray(display)
    draw = ImageDraw.Draw(marked)
    for x,y,sid,color,kind in marks:
        if kind in EMITTERS or len(sources)<=12:
            draw.text((min(x+4,marked.width-25),max(0,y-16)),sid.split('-')[-1],
                      font=report_font(14),fill=color,stroke_width=2,stroke_fill='black')
    marked.save(out/'source-outlines.png')
    counts = Counter(row['kind'] for row in rows)
    save(out/'source-review.json',dict(model=model.model,counts=dict(counts),sources=rows))
    pictured = [r for r in rows if 'photo' in r]
    examples = ([r for r in pictured if r['kind'] in EMITTERS] or pictured)[:6]
    if examples:
        tiles = [(r['id']+' · '+NAMES[r['kind']], run/r['photo']) for r in examples]
        sheet([tiles[i:i+2] for i in range(0,len(tiles),2)],out/'wrist-examples.jpg',420)
    html = ('<!doctype html><html lang="zh"><meta charset="utf-8"><title>腕部光源观测</title>'
            '<style>body{font:16px system-ui;margin:2em;max-width:1100px}img{max-width:48%;height:auto}'
            'header img{max-width:100%}section{border-top:1px solid #aaa}h2{font-size:1.15em}</style>'
            '<header><h1>环境亮区与腕部原图</h1><img src="source-outlines.png">'
            '<p>橙色表示 Qwen 从照片辨认出的灯具、明窗或天空，蓝色表示其他候选。'
            '每组左图是可打开的腕部原图，右图标出同一帧中的证据位置。</p></header>')
    (out/'source-gallery.html').write_text(html+''.join(cards)+'</html>',encoding='utf-8')
    print(dict(counts), flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    review(parser.parse_args().run.resolve())
