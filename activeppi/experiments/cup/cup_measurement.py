"""Estimate the outer dimensions of an upright blue cup from captured RGB silhouettes."""
import cv2
import numpy as np


def cup_contour(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, (82, 95, 65), (110, 255, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if (min(x, y) < 3 or x + w > image.shape[1] - 3 or y + h > image.shape[0] - 3
                or min(w, h) < 15 or not .4 < w / h < 2.2 or area < .48 * w * h):
            continue
        return contour
    return None


def outer_size(views, center_xy, table_z):
    """Intersect filled silhouettes on a metric grid in robot-base coordinates."""
    masks = []
    for image, pose, intrinsics in views:
        contour = cup_contour(image)
        if contour is None:
            raise ValueError("Selected measurement view has no complete silhouette")
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 1, cv2.FILLED)
        masks.append((mask, pose, intrinsics))
    return size_from_masks(masks, center_xy, table_z)


def grounded_mask(image, bbox):
    """Use a model-selected ROI to seed image-based foreground segmentation."""
    x, y, w, h = bbox
    height, width = image.shape[:2]
    if min(w, h) < 8 or min(x, y, width - x - w, height - y - h) < 2:
        return None
    labels = np.zeros((height, width), np.uint8)
    bg, fg = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.grabCut(image, labels, (x, y, w, h), bg, fg, 4, cv2.GC_INIT_WITH_RECT)
    contours, _ = cv2.findContours((labels % 2).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    _, _, sw, sh = cv2.boundingRect(contour)
    if min(sw / w, sh / h) < .5 or cv2.contourArea(contour) < .12 * w * h:
        return None
    return cv2.drawContours(np.zeros_like(labels), [contour], -1, 1, cv2.FILLED)


def size_from_masks(views, center_xy, table_z):
    pitch = .002
    xs, ys = [v + np.arange(-.12, .121, pitch) for v in center_xy]
    zs = table_z + np.arange(0., .182, pitch)
    points = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)
    for mask, pose, intrinsics in views:
        camera = (points - pose[:3, 3]) @ pose[:3, :3]
        in_front = camera[:, 2] > 0
        camera = camera[in_front]
        points = points[in_front]
        pixels = camera @ np.asarray(intrinsics).T
        u, v = np.rint(pixels[:, :2] / pixels[:, 2:3]).astype(int).T
        visible = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
        points = points[visible][mask[v[visible], u[visible]] > 0]
        if not len(points):
            raise ValueError("Silhouettes do not have a common volume")
    lo, hi = points.min(axis=0), points.max(axis=0)
    if (lo[0] <= xs[0] or hi[0] >= xs[-1] or lo[1] <= ys[0] or hi[1] >= ys[-1]
            or hi[2] >= zs[-1] or lo[2] > table_z + .008):
        raise ValueError("Silhouette intersection clipped or inconsistent with a standing cup")
    return {"method": "RGB visual hull above calibrated table", "grid_pitch_m": pitch,
            "height_above_table_m": float(hi[2] - table_z),
            "outer_span_base_xy_m": (hi[:2] - lo[:2]).tolist()}
