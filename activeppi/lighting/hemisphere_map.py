"""Stitch an upper-hemisphere environment map from calibrated wrist RGB exposures."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from activeppi.files import report_font
from scipy import ndimage

WIDTH, HEIGHT = 1024, 256
LUMA = np.array([.2126,.7152,.0722],dtype=np.float32)


def hemisphere_grid(full=False):
    az=np.radians((np.arange(WIDTH)+.5)*360/WIDTH-180)
    el=np.radians(90-(np.arange(HEIGHT*(2 if full else 1))+.5)*90/HEIGHT)
    x=np.cos(el)[:,None]*np.cos(az)
    y=np.cos(el)[:,None]*np.sin(az)
    return np.stack([x,y,np.broadcast_to(np.sin(el)[:,None],x.shape)],axis=-1).astype('float32')


def linear_rgb(rgb):
    v=np.asarray(rgb,dtype=np.float32)/255
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)


def display_rgb(linear):
    v=np.clip(linear,0,1)
    return np.rint(255*np.where(v<=.0031308,12.92*v,1.055*v**(1/2.4)-.055)).astype('uint8')


def project(directions, rotation, K, roi):
    cam=directions@rotation
    z=np.maximum(cam[...,2],.00001)
    u=((K[0,0]*cam[...,0]+K[0,1]*cam[...,1])/z+K[0,2]).astype('float32')
    v=((K[1,0]*cam[...,0]+K[1,1]*cam[...,1])/z+K[1,2]).astype('float32')
    x0,y0,x1,y1=roi
    valid=(cam[...,2]>0)&(u>=x0)&(u<=x1)&(v>=y0)&(v<=y1)
    return u,v,valid


def gap_directions(covered,attempt, *, full=False, radius_deg=9):
    # A cap around each new aim lies inside the clear ROI, regardless of roll.
    rays=hemisphere_grid(full)[~covered]
    positions=[]
    while len(rays):
        ray=rays[len(rays)//2]
        az=math.degrees(math.atan2(ray[1],ray[0]))
        el=math.degrees(math.asin(np.clip(ray[2],-1,1)))
        offset=(0,3,-3,5,-5)[attempt]
        positions.append((az+offset,min(90,max(-90 if full else 0,el+offset))))
        rays=rays[(rays@ray)<math.cos(math.radians(radius_deg))]
    if len(positions)>12:
        return [positions[i] for i in np.linspace(0,len(positions)-1,12,dtype=int)]
    return positions


def blobs_on_sphere(mask):
    labels,_=ndimage.label(mask,np.ones((3,3),bool))
    # Connect pixels adjacent across the longitude seam, including diagonals.
    parent=list(range(int(labels.max())+1))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for shift in (-1,0,1):
        for i,j in zip(labels[max(0,shift):len(labels)+min(0,shift),0],
                       labels[max(0,-shift):len(labels)-max(0,shift),-1]):
            if i and j:
                parent[root(i)]=root(j)
    labels=np.asarray([root(i) for i in parent])[labels]
    return (labels==i for i in np.unique(labels) if i)


def locate_sources(rgb, valid, rays, cameras, K, roi, frame_paths=None, region_map=None):
    """Report angular hypotheses. A bright patch alone cannot establish emission."""
    if not valid.any():
        return []
    y=rgb@LUMA
    # Estimate the typical background uniformly in solid angle, avoiding
    # the overrepresentation of the zenith in an equirectangular image.
    weights=np.sqrt(np.maximum(0,1-rays[...,2]**2))
    order=np.argsort(y[valid])
    cdf=np.cumsum(weights[valid][order],dtype='float64')
    background=float(y[valid][order[np.searchsorted(cdf,cdf[-1]*.5)]])
    # Local contrast also permits a light within a dim patch of a bright scene.
    blurred=ndimage.gaussian_filter(np.where(valid,y,0),10,mode=('nearest','wrap'))
    denom=ndimage.gaussian_filter(valid.astype('float32'),10,mode=('nearest','wrap'))
    local=blurred/np.maximum(denom,.0001)
    bright=valid&((y>max(background*1.5,background+.09))|
                  ((y>.40)&(y>local*1.6)&(y>local+.12)))
    sources=[]
    for mask in blobs_on_sphere(bright):
        w=weights[mask]
        area=float(w.sum()*(2*np.pi/WIDTH)*(np.pi/2/HEIGHT))
        if area<2e-5 or len(w)<4:
            continue
        direction=(rays[mask]*(w*y[mask])[:,None]).sum(axis=0)
        direction/=np.linalg.norm(direction)
        # Use a ray inside the bright patch for evidence when the weighted
        # centroid falls between lobes of a non-convex region.
        anchor=rays[mask][np.argmax(rays[mask]@direction)]
        az=float(np.degrees(np.arctan2(direction[1],direction[0])))
        el=float(np.degrees(np.arcsin(np.clip(direction[2],-1,1))))
        evidence=[]
        for name,(rotation,_,occluded) in cameras.items():
            u,v,inside=project(anchor,rotation,K,roi)
            if inside and (occluded is None or not occluded[round(float(v)),round(float(u))]):
                item=dict(view=name,patch_uv=[round(float(u),1),round(float(v),1)])
                if frame_paths is not None:
                    x,y_px=round(float(u)),round(float(v))
                    with Image.open(frame_paths[name]) as frame:
                        patch=np.asarray(frame.convert("RGB").crop((x-1,y_px-1,x+2,y_px+2)))
                    item['rgb8_peak']=patch.reshape(-1,3)[np.argmax(linear_rgb(patch).reshape(-1,3)@LUMA)].tolist()
                evidence.append(item)
        label=len(sources)+1
        if region_map is not None:
            region_map[mask]=label
        sources.append(dict(mask_label=label,direction_base=direction.tolist(),azimuth_deg=az,elevation_deg=el,
            solid_angle_sr=area,relative_linear_rgb=np.average(rgb[mask],axis=0,weights=w).tolist(),
            peak_relative_luminance=float(y[mask].max()),near_clipped_fraction=float(np.average(
            np.max(rgb[mask],axis=1)>.98,weights=w)),evidence=evidence,initial_intensity_gain=1.0))
    sources.sort(key=lambda s:-s['solid_angle_sr']*s['peak_relative_luminance'])
    for i,src in enumerate(sources,1):
        src['id']=f'source-{i:02}'
    return sources


def stitch(run, views, K, roi, *, camera="camera2", occlusion=None, full=False,
           center=None, origin_tolerance_m=None):
    from activeppi.files import load,save
    out=run/'wrist-survey'
    rays=hemisphere_grid(full)
    height,width=rays.shape[:2]
    border=rays[[HEIGHT-1,0,-1]].copy()
    border[0,:,2]=0
    border[1]=[0,0,1]
    border[2]=[0,0,-1] if full else [0,0,1]
    edges=np.zeros((3,width),bool)
    total=np.zeros_like(rays)
    weight=np.zeros((height,width),np.float32)
    counts=np.zeros((height,width),np.uint16)
    cameras={}
    rejected={}
    for name in views:
        f=run/'observations'/name
        sensors=load(f/'sensors.json')
        T=np.array(sensors['base_from_camera'][camera],dtype=np.float64)
        if (T.shape!=(4,4) or not np.isfinite(T).all() or
                not np.allclose(T[3],[0,0,0,1]) or
                not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4) or
                not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-4)):
            raise ValueError(f'Invalid measured camera pose for {name}')
        if center is not None and np.linalg.norm(T[:3,3]-center)>origin_tolerance_m:
            rejected[name]='measured camera origin outside tolerance'
            continue
        with Image.open(f/(camera+'.png')) as image:
            pixels=linear_rgb(image.convert('RGB'))
        x0,y0,x1,y1=roi
        if not (0<=x0<x1<pixels.shape[1] and 0<=y0<y1<pixels.shape[0]):
            raise ValueError(f'Calibrated ROI outside image for {name}')
        occluded=None if occlusion is None else occlusion(f,sensors,T)
        clear=np.zeros(pixels.shape[:2],np.uint8)
        clear[y0:y1+1,x0:x1+1]=255
        if occluded is not None:
            if occluded.shape != clear.shape:
                raise ValueError(f'Self mask and RGB dimensions differ for {name}')
            occluded=(occluded!=0).astype(np.uint8)
            clear[occluded>0]=0
        Image.fromarray(clear).save(f/'wrist-clear.png')
        cameras[name]=(T[:3,:3],T[:3,3],occluded)
        u,v,valid=project(rays,T[:3,:3],K,roi)
        bx,by,bvalid=project(border,T[:3,:3],K,roi)
        if occluded is not None:
            valid &= cv2.remap(occluded,u,v,cv2.INTER_NEAREST)==0
            bvalid &= cv2.remap(occluded,bx,by,cv2.INTER_NEAREST)==0
        edges|=bvalid
        samples=cv2.remap(pixels,u,v,cv2.INTER_LINEAR)
        x0,y0,x1,y1=roi
        margin=np.minimum.reduce([u-x0,x1-u,v-y0,y1-v])
        blend=np.where(valid,np.clip((margin+1)/28,.01,1),0)
        total+=samples*blend[...,None]
        weight+=blend
        counts+=valid
    valid=counts>0
    rgb=total/np.maximum(weight[...,None],1e-8)
    preview=display_rgb(rgb)
    rgba=np.dstack([preview,valid.astype('uint8')*255])
    Image.fromarray(rgba).save(out/('full-sphere.png' if full else 'upper-hemisphere.png'))
    Image.fromarray(np.minimum(counts,255).astype('uint8')).save(out/'view-count.png')
    lower=np.zeros_like(rgb)
    hdr=rgb if full else np.concatenate([rgb,lower])
    if not cv2.imwrite(str(out/'environment.hdr'),hdr[:,:,::-1]):
        raise IOError('Unable to write RGBE environment map')
    all_valid=valid if full else np.vstack([valid,np.zeros_like(valid)])
    Image.fromarray(all_valid.astype('uint8')*255).save(out/'environment-mask.png')
    # Preserve the full-sphere RGBA preview used by earlier lighting reports.
    Image.fromarray(rgba if full else np.vstack([rgba,np.zeros_like(rgba)])).save(run/'directional-rgb.png')
    paths={k:run/'observations'/k/(camera+'.png') for k in cameras}
    regions=np.zeros(valid.shape,np.uint16)
    sources=locate_sources(rgb,valid,rays,cameras,K,roi,paths,regions)
    Image.fromarray(regions).save(out/'source-regions.png')
    annotated=Image.fromarray(rgba)
    draw=ImageDraw.Draw(annotated)
    for src in sources:
        px=(src['azimuth_deg']+180)/360*WIDTH
        py=(90-src['elevation_deg'])/90*HEIGHT
        draw.ellipse((px-5,py-5,px+5,py+5),outline='orange',width=2)
        draw.text((min(px+8,WIDTH-70),max(2,py-8)),src['id'],fill='white',stroke_width=1,stroke_fill='black')
    margin,top=55,32
    chart=Image.new('RGB',(WIDTH+2*margin,height+top+48),'#20292d')
    chart.paste(annotated,(margin,top),annotated.getchannel('A'))
    d=ImageDraw.Draw(chart)
    font=report_font(15)
    d.text((margin,3),('腕部 RGB · 全天球' if full else '腕部 RGB · 顶半球'),font=font,fill='white')
    for az in range(-180,181,45):
        x=margin+(az+180)/360*(WIDTH-1)
        d.line((x,top+height,x,top+height+5),fill='white')
        d.text((x,top+height+6),f'{az}°',font=font,fill='white',anchor='mt')
    for el in range(-90 if full else 0,91,30):
        y0=top+(90-el)/90*(HEIGHT-1)
        d.text((margin-7,y0),f'{el}°',font=font,fill='white',anchor='rm')
    d.text((margin+WIDTH/2,top+height+28),'基座方位角',font=font,fill='white',anchor='mt')
    chart.save(out/'source-directions.png')
    origins=np.array([origin for _,origin,_ in cameras.values()])
    origin=np.median(origins,axis=0) if len(origins) else None
    solid_angle=np.sqrt(np.maximum(0,1-rays[...,2]**2))
    angular=dict(target='sphere' if full else 'upper', rejected_origins=rejected, nadir_observed=bool(edges[2].all()) if full else None, complete=bool(valid.all() and edges.all()),
        solid_angle_fraction=float(np.average(valid,weights=solid_angle)),
        horizon_samples_observed=int(edges[0].sum()),horizon_samples=WIDTH,zenith_observed=bool(edges[1].all()),
        resolution=[width,height],intrinsics_K=K.tolist(),roi_xyxy=list(roi),unobserved_cells=int((~valid).sum()),upper_unobserved_cells=int((~valid[:HEIGHT]).sum()),
        origin_base_m=origin.tolist() if origin is not None else None,
        max_origin_deviation_m=float(np.linalg.norm(origins-origin,axis=1).max()) if len(origins) else None,
        sources=sources,meaning='Azimuth from base +X toward +Y, elevation from horizon. '
        'RGBE is inverse-sRGB camera-relative data from single exposures. See mask for unobserved directions. '
        'Bright-region directions are apparent light-source candidates. Distance, emission and absolute radiance are unknown.')
    save(out/'source-directions.json',angular)
    valid[HEIGHT-1]&=edges[0]
    valid[0]&=edges[1]
    if full:
        valid[-1]&=edges[2]
    return angular,valid


def match_project_lights(stage_path, angular, names):
    """Associate directions only against the editable project USD, after the sensor scan."""
    from pxr import Gf, Usd, UsdGeom
    stage=Usd.Stage.Open(str(stage_path))
    cache=UsdGeom.XformCache()
    origin=np.asarray(angular['origin_base_m'])
    priors={}
    for name in names:
        prim=stage.GetPrimAtPath('/World/Workcell/Lighting/'+name)
        if not prim or prim.GetTypeName()=='DomeLight':
            continue
        matrix=cache.GetLocalToWorldTransform(prim)
        vector=(np.asarray(matrix.TransformDir(Gf.Vec3d(0,0,1))) if prim.GetTypeName()=='DistantLight'
                else np.asarray(matrix.ExtractTranslation())-origin)
        if np.linalg.norm(vector)>1e-6:
            priors[name]=vector/np.linalg.norm(vector)
    associations=[]
    for src in angular['sources']:
        tolerance=max(5.,math.degrees(math.sqrt(src['solid_angle_sr']/math.pi)))
        offsets={k:math.degrees(math.acos(np.clip(v@src['direction_base'],-1,1))) for k,v in priors.items()}
        plausible=[k for k in priors if offsets[k]<=tolerance]
        associations.append(dict(id=src['id'],direction_base=src['direction_base'],initial_intensity_gain=1.,
            nearest_project_candidates_deg={k:round(offsets[k],2) for k in plausible},
            project_light=plausible[0] if len(plausible)==1 else None,
            evidence_views=[v['view'] for v in src['evidence']]))
    # Avoid assigning two measured patches to the same project lamp as two
    # independent intensity parameters.
    assigned=[s['project_light'] for s in associations]
    for src in associations:
        if assigned.count(src['project_light'])>1:
            src['project_light']=None
    return associations
