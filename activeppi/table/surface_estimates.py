"""Reconstruct relative illumination and a metric tabletop patch solely from recorded sensors."""
import warnings
import cv2
import numpy as np
from PIL import Image
from activeppi.files import write_json

def plane_fit(contacts):
    pts=np.array([p['xyz'] for p in contacts])
    if len(pts)<3:return None
    X=np.c_[pts[:,:2],np.ones(len(pts))]
    if np.linalg.matrix_rank(X)<3 or np.linalg.svd(pts[:,:2]-pts[:,:2].mean(0),compute_uv=False)[1]<.012:return None
    coef=np.linalg.lstsq(X,pts[:,2],rcond=None)[0]
    return coef

def project_plane(uv,K,T,c):
    ray=T[:3,:3]@np.linalg.solve(K,[*uv,1])
    normal=np.array([-c[0],-c[1],1])
    den=normal@ray
    if abs(den)<.02:return None
    t=(c[2]-normal@T[:3,3])/den
    return (T[:3,3]+t*ray).tolist() if 0<t<3 else None

def edge_candidates(im):
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    raw=cv2.HoughLinesP(cv2.Canny(gray,36,100),1,np.pi/360,50,minLineLength=85,maxLineGap=18)
    lines=[]
    for x,y,X,Y in sorted((v[0] for v in raw if raw is not None),key=lambda v:-np.hypot(v[2]-v[0],v[3]-v[1])) if raw is not None else []:
        if min(np.hypot(X-x,Y-y),500)<85:continue
        if any(abs((y+Y-a[1]-a[3])/2)<9 and abs((x+X-a[0]-a[2])/2)<65 for a in lines):continue
        lines.append([int(x),int(y),int(X),int(Y)])
        if len(lines)==10:break
    return lines

def sky_bins(frame,K,out):
    im=np.asarray(Image.open(out/frame['file']))
    # Exclude the calibrated gripper/mount part of the image conservatively.
    y,x=np.mgrid[12:285:4,12:628:4]
    ray=np.stack([(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones_like(x)],-1)
    world=ray@np.array(frame['pose'])[:3,:3].T
    az=np.arctan2(world[:,:,1],world[:,:,0]);el=np.arctan2(world[:,:,2],np.linalg.norm(world[:,:,:2],axis=2))
    i=((az+np.pi)*144/(2*np.pi)).astype(int)%144
    j=np.clip(((np.pi/2-el)*72/np.pi).astype(int),0,71)
    return j.ravel(),i.ravel(),im[y,x].reshape(-1,3)

def lighting(out,frames,K,held=None):
    count=np.zeros((72,144),int)
    sums=np.zeros((72,144,3))
    for f in frames:
        j,i,col=sky_bins(f,K,out)
        np.add.at(count,(j,i),1);np.add.at(sums,(j,i),col)
    mask=count>0
    img=(sums/np.maximum(count,1)[:,:,None]).astype(np.uint8)
    Image.fromarray(np.dstack([img,mask.astype('uint8')*255])).save(out/'directional-rgb.png')
    weights=np.cos(np.deg2rad(90-(np.arange(72)+.5)*2.5))[:,None]*np.ones((1,144))
    result={'solid_angle_fraction':float(weights[mask].sum()/weights.sum()),'angular_bin_deg':2.5,
            'meaning':'Camera response RGB from visible directions, transparent=unobserved. Not HDR radiance.'}
    if mask.any():
        bright=(img@np.array([.2126,.7152,.0722]));peak=np.percentile(bright[mask],96)
        regions,labels,stats,_=cv2.connectedComponentsWithStats(((bright>=peak)&mask).astype('uint8'))
        sources=[]
        jj,ii=np.indices(mask.shape)
        for k in sorted(range(1,regions),key=lambda k:-stats[k,4])[:5]:
            use=labels==k
            if use.sum()<5:continue
            ar=np.deg2rad(-180+(ii[use]+.5)*2.5)
            sources.append({'azimuth_deg':round(float(np.rad2deg(np.arctan2(np.sin(ar).mean(),np.cos(ar).mean()))),1),
                           'elevation_deg':round(float(np.mean(90-(jj[use]+.5)*2.5)),1),
                           'rgb8':np.median(img[use],axis=0).tolist(),
                           'luma_relative_to_observed_median':round(float(np.median(bright[use])/max(1,np.median(bright[mask]))),3)})
        result['bright_region_candidates_not_emitter_count']=sources
    if held:
        j,i,colors=sky_bins(held,K,out);valid=mask[j,i]
        result['heldout']={'overlap':float(valid.mean()),'rgb_mae_8bit':float(np.abs(img[j[valid],i[valid]].astype(float)-colors[valid]).mean()) if valid.any() else None}
    return result

def material(out,frames,held,K,coef,contacts,roughness):
    from pxr import Gf,Sdf,Usd,UsdGeom,UsdShade
    pts=np.array([p['xyz'][:2] for p in contacts])
    hull=cv2.convexHull(pts.astype('float32')).reshape(-1,2)
    low=pts.min(0);high=pts.max(0);step=.001
    xs=np.arange(low[0],high[0]+step,step);ys=np.arange(high[1],low[1]-step,-step)
    x,y=np.meshgrid(xs,ys);z=coef[0]*x+coef[1]*y+coef[2]
    xyz=np.stack([x,y,z],axis=-1)
    support=np.zeros(x.shape,'uint8')
    pix=np.stack([(hull[:,0]-xs[0])/step,(ys[0]-hull[:,1])/step],-1).round().astype('int32')
    cv2.fillConvexPoly(support,pix,1)
    def warp(f):
        T=np.array(f['pose']);cam=(xyz-T[:3,3])@T[:3,:3]
        uvw=cam@K.T;uv=uvw[:,:,:2]/np.maximum(uvw[:,:,2:],.001)
        valid=(cam[:,:,2]>.03)&(uv[:,:,0]>7)&(uv[:,:,0]<632)&(uv[:,:,1]>8)&(uv[:,:,1]<290)&(support>0)
        im=np.array(Image.open(out/f['file']))
        sample=cv2.remap(im,uv.astype('float32'),None,cv2.INTER_LINEAR).astype('float32')
        sample[~valid]=np.nan
        return sample
    samples=np.array([warp(f) for f in frames]);count=np.isfinite(samples[:,:,:,0]).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(samples,axis=0)
    valid=count>0
    if not valid.any():raise ValueError('No surface image intersects contact-confirmed support')
    rgb=np.nan_to_num(med).astype('uint8')
    Image.fromarray(np.dstack([rgb,valid.astype('uint8')*255])).save(out/'surface-texture.png')
    result={'resolution_mm':1,'texel_00_xy_m':[xs[0],ys[0]],'support_hull_xy_m':hull.tolist(),
            'observed_median_srgb8':np.median(rgb[valid],axis=0).tolist(),'covered_area_m2':float(valid.sum()*step**2),
            'multi_view_area_m2':float((count>=2).sum()*step**2),'texture_meaning':'Observed color under current illumination. Unknown texels transparent.'}
    if held:
        tmp=warp(held);over=valid&np.isfinite(tmp[:,:,0])
        result['heldout']={'shared_area_m2':float(over.sum()*step**2),'rgb_mae_8bit':float(np.abs(tmp[over]-med[over]).mean()) if over.any() else None}
    stage=Usd.Stage.CreateNew(str(out/'surface.usda'));UsdGeom.SetStageMetersPerUnit(stage,1);UsdGeom.SetStageUpAxis(stage,'Z')
    mesh=UsdGeom.Mesh.Define(stage,'/MeasuredSupport');stage.SetDefaultPrim(mesh.GetPrim())
    mesh.CreatePointsAttr([Gf.Vec3f(float(a),float(b),float(coef@[a,b,1])) for a,b in hull])
    mesh.CreateFaceVertexCountsAttr([len(hull)]);mesh.CreateFaceVertexIndicesAttr(list(range(len(hull))))
    mesh.CreateSubdivisionSchemeAttr('none');mesh.CreateDoubleSidedAttr(True)
    st=UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,'vertex')
    st.Set([((float(a)-xs[0]+step/2)/(len(xs)*step),1-(ys[0]-float(b)+step/2)/(len(ys)*step)) for a,b in hull])
    mat=UsdShade.Material.Define(stage,'/MeasuredSupport/Material');surf=UsdShade.Shader.Define(stage,'/MeasuredSupport/Material/Surface')
    surf.CreateIdAttr('UsdPreviewSurface');surf.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(roughness)
    tex=UsdShade.Shader.Define(stage,'/MeasuredSupport/Material/Texture');tex.CreateIdAttr('UsdUVTexture');tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('./surface-texture.png'))
    tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB')
    uv=UsdShade.Shader.Define(stage,'/MeasuredSupport/Material/UV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st')
    tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
    surf.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(),'rgb')
    surf.CreateInput('opacity',Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(),'a')
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(),'surface');UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    return result
