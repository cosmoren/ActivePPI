"""Rectangular workcell table geometry in robot-base metres."""
from pathlib import Path
import os
import numpy as np


def affine(source,target):
    """Map one ordered rectangle into another, preserving thickness along its normal."""
    def frame(corners):
        a,b,_,d=np.asarray(corners,float)
        u,v=b-a,d-a
        normal=np.cross(u,v);normal/=np.linalg.norm(normal)
        f=np.eye(4);f[:3,:3]=np.column_stack((u,v,normal));f[:3,3]=a
        return f
    return frame(target) @ np.linalg.inv(frame(source))


def apply_table_matrix(stage, matrix):
    from pxr import Gf,UsdGeom
    x=UsdGeom.Xform.Define(stage,'/World/Workcell/Table')
    x.MakeMatrixXform().Set(Gf.Matrix4d(*np.asarray(matrix,float).T.ravel().tolist()))


def project_layer(path, base, matrix):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths=[os.path.relpath(base,path.parent)]
    apply_table_matrix(stage,matrix)
    stage.SetDefaultPrim(stage.GetPrimAtPath('/World'));stage.GetRootLayer().Save()
