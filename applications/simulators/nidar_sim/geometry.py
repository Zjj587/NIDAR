"""Historical simulator projection conventions in an explicit optical frame."""
import numpy as np
from .io import intrinsic, rigid

OPTICAL_FROM_USD = np.diag([1., -1., -1., 1.])
OPTICAL_FROM_UE = np.array([[0., 1., 0., 0.], [0., 0., -1., 0.],
                            [1., 0., 0., 0.], [0., 0., 0., 1.]])


def meters(value):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("meters_per_unit must be positive and finite")
    return value


def optical_from_pose(world_from_camera, convention, scale=1.):
    pose = rigid(world_from_camera).copy()
    pose[:3, 3] *= meters(scale)
    if convention not in ("usd", "ue"):
        raise ValueError("Choose usd or ue camera axes")
    axes = OPTICAL_FROM_USD if convention == "usd" else OPTICAL_FROM_UE
    return axes @ np.linalg.inv(pose)


def legacy_rpy_pose(translation, angles):
    translation = np.asarray(translation, dtype=float)
    angles = np.asarray(angles, dtype=float)
    if translation.shape != (3,) or angles.shape != (3,) or not np.isfinite(translation).all() or not np.isfinite(angles).all():
        raise ValueError("Expected three finite translation and roll/pitch/yaw values")
    r, p, q = np.deg2rad(angles)
    rx = [[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]]
    ry = [[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]]
    rz = [[np.cos(q), -np.sin(q), 0], [np.sin(q), np.cos(q), 0], [0, 0, 1]]
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(rz) @ ry @ rx
    pose[:3, 3] = translation
    return pose


def project(xyz, camera, sampling="floor", near=0.01):
    if sampling not in ("floor", "nearest"):
        raise ValueError("Unknown pixel sampling")
    pose, k = rigid(camera["optical_from_world"]), intrinsic(camera["intrinsic"])
    points = np.asarray(xyz) @ pose[:3, :3].T + pose[:3, 3]
    indices = np.flatnonzero(points[:, 2] > near)
    visible = points[indices]
    pixels = visible[:, :2] / visible[:, 2:3]
    pixels = pixels * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]
    if sampling == "nearest":
        pixels = np.rint(pixels)
    valid = (np.isfinite(pixels).all(axis=1) & (pixels[:, 0] >= 0) & (pixels[:, 0] < camera["width"])
             & (pixels[:, 1] >= 0) & (pixels[:, 1] < camera["height"]))
    return indices[valid], pixels[valid].astype(np.int64), visible[valid, 2]


def map_signal(xyz, cameras, images, strategy="closest", sampling="floor", near=0.01):
    if strategy not in ("closest", "mean", "max", "min") or len(images) != len(cameras):
        raise ValueError("Invalid merge strategy or camera/signal count")
    values = np.zeros(len(xyz), dtype=np.float64)
    counts = np.zeros(len(xyz), dtype=np.int32)
    best_depth = np.full(len(xyz), np.inf)
    for camera, image in zip(cameras, images):
        image = np.asarray(image)
        if image.shape != (camera["height"], camera["width"]) or not np.isfinite(image).all():
            raise ValueError("Expected a finite single-channel image at calibration resolution")
        ids, uv, depth = project(xyz, camera, sampling, near)
        samples = image[uv[:, 1], uv[:, 0]]
        if strategy == "mean":
            values[ids] += samples
        elif strategy == "closest":
            better = depth < best_depth[ids]
            values[ids[better]], best_depth[ids[better]] = samples[better], depth[better]
        else:
            choose = (samples > values[ids]) if strategy == "max" else (samples < values[ids])
            choose |= counts[ids] == 0
            values[ids[choose]] = samples[choose]
        counts[ids] += 1
    if strategy == "mean":
        values /= np.maximum(counts, 1)
    return values.astype(np.float32), counts
