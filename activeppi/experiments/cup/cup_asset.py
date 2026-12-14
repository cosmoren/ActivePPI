"""Author a standalone open, tapered project cup from millimetre and linear PBR parameters."""
import math
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
import numpy as np

BOUNDS = {'height_mm':(35,160),'rim_diameter_mm':(35,145),'base_diameter_mm':(20,120),
          'wall_mm':(.5,5),'foot_recess_mm':(.1,4),'reflection_roughness':(.03,1),
          'reflection_weight':(0,1),'subsurface_weight':(0,1)}
def build(path, p):
    for key,(a,b) in BOUNDS.items():
        if not a <= p[key] <= b:
            raise ValueError(f'{key} outside tool range')
    color = np.array(p['albedo_linear_rgb'],dtype=float)
    if color.shape != (3,) or not np.all((color >= 0) & (color <= 1)):
        raise ValueError('RGB requires three linear values in [0,1]')
    h,r,b,t,d = p['height_mm'],p['rim_diameter_mm']/2,p['base_diameter_mm']/2,p['wall_mm'],p['foot_recess_mm']
    if not b < r or b <= 2*t:
        raise ValueError('Tapered cup requires a smaller base and positive inside radius')
    # Section from the underside centre, over the lip, back down to the inside floor.
    profile = [(0,d),(.83*b,d),(.86*b,d*.9),(.89*b,.15),(.90*b,0),(.961*b,0),
               (.984*b,.3),(b,1.05),(b+.2,2.6),(r-.25,h-1.2),(r,h-.6*t),
               (r-.12*t,h-.17*t),(r-.5*t,h),(r-.85*t,h-.16*t),(r-t,h-.6*t),
               (b-t+.3,d+t+1),(b-t-.4,d+t+.28),(b-t-1.4,d+t),(0,d+t)]
    section=np.array(profile)
    edges=np.diff(section,axis=0)
    normals=np.column_stack([edges[:,1],-edges[:,0]])/np.linalg.norm(edges,axis=1)[:,None]
    normal=np.vstack([normals[0],normals[:-1]+normals[1:],normals[-1]])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    n=96
    pts=[]; ns=[]; rings=[]
    for (radius,z),(nr,nz) in zip(section,normal):
        ring=[]
        for j in range(n if radius else 1):
            a=2*math.pi*j/n
            ring.append(len(pts))
            pts.append([radius*math.cos(a)*.001,radius*math.sin(a)*.001,z*.001])
            ns.append([nr*math.cos(a),nr*math.sin(a),nz])
        rings.append(ring)
    faces=[]
    for lo,hi in zip(rings,rings[1:]):
        for j in range(n):
            k=(j+1)%n
            if len(lo)==1: faces.append([lo[0],hi[k],hi[j]])
            elif len(hi)==1: faces.append([lo[j],lo[k],hi[0]])
            else: faces.append([lo[j],lo[k],hi[k],hi[j]])
    s=Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(s,1); UsdGeom.SetStageUpAxis(s,UsdGeom.Tokens.z)
    s.SetDefaultPrim(UsdGeom.Xform.Define(s,'/Cup').GetPrim())
    m=UsdGeom.Mesh.Define(s,'/Cup/Body')
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.array(pts,dtype=np.float32)))
    m.CreateFaceVertexCountsAttr([len(f) for f in faces])
    m.CreateFaceVertexIndicesAttr([j for f in faces for j in f])
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(m.GetPointsAttr().Get()))
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.array(ns,dtype=np.float32)))
    m.SetNormalsInterpolation('vertex'); m.CreateSubdivisionSchemeAttr('none')
    mat=UsdShade.Material.Define(s,'/Cup/Plastic')
    types=Sdf.ValueTypeNames
    mdl=UsdShade.Shader.Define(s,'/Cup/Plastic/MDL')
    mdl.SetSourceAsset(Sdf.AssetPath('OmniSurface.mdl'),'mdl')
    mdl.SetSourceAssetSubIdentifier('OmniSurface','mdl')
    mdl.CreateInput('diffuse_reflection_color',types.Color3f).Set(Gf.Vec3f(*color))
    mdl.CreateInput('subsurface_transmission_color',types.Color3f).Set(Gf.Vec3f(*np.minimum(1,color*1.2)))
    for k,v in {'diffuse_reflection_weight':1,'diffuse_reflection_roughness':.4,'metalness':0,
                'specular_reflection_roughness':p['reflection_roughness'],'specular_reflection_weight':p['reflection_weight'],
                'subsurface_weight':p['subsurface_weight']}.items():
        mdl.CreateInput(k,types.Float).Set(v)
    for k in ['thin_walled','enable_diffuse_transmission']:mdl.CreateInput(k,types.Bool).Set(True)
    mat.CreateSurfaceOutput('mdl').ConnectToSource(mdl.CreateOutput('out',types.Token))
    preview=UsdShade.Shader.Define(s,'/Cup/Plastic/Preview')
    preview.CreateIdAttr('UsdPreviewSurface')
    preview.CreateInput('diffuseColor',types.Color3f).Set(Gf.Vec3f(*color))
    preview.CreateInput('roughness',types.Float).Set(p['reflection_roughness'])
    preview.CreateInput('metallic',types.Float).Set(0.)
    preview.CreateInput('useSpecularWorkflow',types.Int).Set(1)
    preview.CreateInput('specularColor',types.Color3f).Set(Gf.Vec3f(.04*p['reflection_weight']))
    mat.CreateSurfaceOutput().ConnectToSource(preview.CreateOutput('surface',types.Token))
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    s.GetRootLayer().Save()
