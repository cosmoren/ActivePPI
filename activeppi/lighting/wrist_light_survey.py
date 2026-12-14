"""Fixed light-field scan and optional downstream Qwen source identification."""
import argparse
from pathlib import Path

import numpy as np

from activeppi.files import load, save, sheet
from activeppi.lighting.robot_sky import IncompleteHemisphere, PATTERN, survey


def identify_sources(run, sources, model, *, camera='camera2'):
    """Screen visible candidates using recorded RGB after scanning has finished."""
    from PIL import Image, ImageDraw
    tags={}
    for src in sources:
        folder=run/'wrist-survey'/'identifications'/src['id']
        folder.mkdir(parents=True,exist_ok=True)
        verdict=folder/'identification.json'
        if verdict.exists():
            tags[src['id']]=load(verdict)
            continue
        evidence=src['evidence']
        if not evidence:
            tags[src['id']]={'kind':'uncertain','evidence':'无可用原图'}
            continue
        # Show a contextual image and a detail from up to three projections
        # of the same patch, sampled across scan order.
        rows=[]
        for idx in np.linspace(0,len(evidence)-1,min(3,len(evidence)),dtype=int):
            ref=evidence[idx];key=ref['view']
            with Image.open(run/'observations'/key/(camera+'.png')) as im:
                frame=im.convert('RGB')
            x,y=map(round,ref['patch_uv'])
            width,height=min(160,frame.width),min(120,frame.height)
            left=int(np.clip(x-width//2,0,frame.width-width))
            top=int(np.clip(y-height//2,0,frame.height-height))
            detail=folder/(key+'-crop.png')
            crop=frame.crop((left,top,left+width,top+height))
            dx,dy=x-left,y-top
            ImageDraw.Draw(crop).ellipse((dx-7,dy-7,dx+7,dy+7),outline='orange',width=1)
            crop.save(detail)
            ImageDraw.Draw(frame).rectangle((left,top,left+width-1,top+height-1),outline='orange',width=2)
            context=folder/(key+'-context.png')
            frame.save(context)
            rows.append([(key+' 腕部原图',context),('框内放大',detail)])
        sheet(rows,folder/'input.jpg',420)
        prompt=('这些是同一方向亮区的腕部RGB与局部放大。判断放大图橙圈中心的区域，忽略圈外其他物体。仅依据外观判断可见类型：'
                'lamp=可辨认灯具，window=明亮窗户，sky=可辨认的开口天空，reflection=反光，'
                'surface=普遍受照表面，uncertain=依据不足。单色蓝背景、亮度或饱和本身不足以确认光源。'
                '给出简短可核对的可见证据。')
        schema=dict(type='object',properties=dict(kind=dict(type='string',enum=['lamp','window','sky','reflection','surface','uncertain']),
                    evidence=dict(type='string')),required=['kind','evidence'],additionalProperties=False)
        decision,response,latency=model.structured_vision((folder/'input.jpg').read_bytes(),prompt,'source_appearance',schema,max_tokens=1600)
        save(folder/'inference.json',dict(prompt=prompt,response=response,wall_s=latency))
        save(verdict,decision)
        tags[src['id']]=decision
    return tags


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    survey(parser.parse_args().run.resolve())
