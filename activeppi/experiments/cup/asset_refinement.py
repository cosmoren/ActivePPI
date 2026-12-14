"""Fit an authored USD asset to RGB silhouettes without opening the running stage."""
from pathlib import Path
import os

import cv2
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.optimize import least_squares


def layered_scene(path, prior):
    if path.exists():
        raise FileExistsError(path)
    stage = Usd.Stage.CreateNew(str(path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(prior, path.parent)]
    stage.GetRootLayer().Save()
    return stage


def foreground(stage, name):
    prim = stage.GetPrimAtPath("/World/Workcell/Foreground/" + name)
    if not prim:
        raise ValueError(f"Missing foreground asset {name} in project USD")
    return prim


def apply_scale(stage, name, scale, op_name):
    xf = UsdGeom.Xformable(foreground(stage, name))
    attr_name = "xformOp:scale:" + op_name
    ops = xf.GetOrderedXformOps()
    if ops and ops[-1].GetOpName() == attr_name:
        op = ops[-1]
        scale = np.asarray(op.Get()) * scale
    else:
        op = xf.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, op_name)
    op.Set(Gf.Vec3d(*map(float, scale)))


def mesh(prior, name):
    stage = Usd.Stage.Open(str(prior))
    root = foreground(stage, name)
    cache = UsdGeom.XformCache()
    world = np.array(cache.GetLocalToWorldTransform(root)).T
    vertices, faces = [], []
    count = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        geom = UsdGeom.Mesh(prim)
        if geom.ComputePurpose() not in ("default", "render") or geom.ComputeVisibility() == "invisible":
            continue
        xyz = np.asarray(geom.GetPointsAttr().Get(), dtype=float)
        local = np.linalg.solve(world, np.array(cache.GetLocalToWorldTransform(prim)).T)
        vertices.append(xyz @ local[:3, :3].T + local[:3, 3])
        indices = np.array(geom.GetFaceVertexIndicesAttr().Get(), dtype=int) + count
        sizes = np.array(geom.GetFaceVertexCountsAttr().Get(), dtype=int)
        faces.extend(np.split(indices, sizes.cumsum()[:-1]))
        count += len(xyz)
    if not vertices:
        raise ValueError(f"No visible mesh for {name}")
    return np.concatenate(vertices), faces, world


def pixels(vertices, world, scales, view):
    pose, k = view["pose"], view["K"]
    xyz = (vertices * scales) @ world[:3, :3].T + world[:3, 3]
    camera = (xyz - pose[:3, 3]) @ pose[:3, :3]
    if np.min(camera[:, 2]) <= .001:
        raise ValueError("Asset projection crosses the camera plane")
    uvw = camera @ k.T
    return uvw[:, :2] / uvw[:, 2:3]


def silhouette_iou(vertices, faces, world, scales, view):
    uv = np.rint(pixels(vertices, world, scales, view)).astype(np.int32)
    predicted = np.zeros_like(view["mask"], dtype=np.uint8)
    for face in faces:
        cv2.fillPoly(predicted, [uv[face]], 1)
    mask = view["mask"].astype(bool)
    return float(np.count_nonzero(mask & (predicted > 0)) / np.count_nonzero(mask | (predicted > 0)))


def fit_size(prior, name, views, held_out):
    vertices, faces, world = mesh(prior, name)
    angles = np.arange(24) * np.pi / 12
    directions = np.vstack([np.cos(angles), np.sin(angles)])
    limits = []
    for view in views:
        points = cv2.findNonZero(view["mask"]).reshape(-1, 2)
        hull = cv2.convexHull(points).reshape(-1, 2)
        limits.append((hull @ directions).max(axis=0))

    def residual(params):
        scales = np.array([params[0], params[0], params[1]])
        errors = []
        for view, observed in zip(views, limits):
            projected = pixels(vertices, world, scales, view)
            errors.extend((projected @ directions).max(axis=0) - observed)
        return errors

    fit = least_squares(residual, [1., 1.], bounds=(.60, 1.60), loss="soft_l1", f_scale=2.)
    if not fit.success:
        raise ValueError("Silhouette scale fit did not converge")
    scales = np.array([fit.x[0], fit.x[0], fit.x[1]])
    def score(view):
        return {"frame": view["frame"], "before": silhouette_iou(vertices, faces, world, np.ones(3), view),
                "candidate": silhouette_iou(vertices, faces, world, scales, view)}
    train = [score(v) for v in views]
    valid = score(held_out)
    # The candidate is fixed before the held-out image is scored.
    accepted = (np.mean([v["candidate"] - v["before"] for v in train]) > .005
                and valid["candidate"] > valid["before"] + .005 and valid["candidate"] >= .70
                and not np.any(fit.active_mask))
    return {"asset": name, "prior": str(Path(prior).name), "scale_multiplier_xyz": scales.tolist(),
            "training_iou": train, "held_out_iou": valid, "accepted": bool(accepted)}
