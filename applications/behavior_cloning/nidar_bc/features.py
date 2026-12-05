"""Retained NIDAR BC routines. See SOURCE_PROVENANCE.json."""
from __future__ import annotations
import cv2
import numpy as np

def feature_bank(rgb, depth_m, nir, reflectance, reference_p90):
    """10 uint8 channels: RGB, depth, luma, NIR, R, normalized RGB."""
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    p90 = float(np.percentile(luma, 90))
    gain = float(np.clip(reference_p90 / max(p90, 1.0), 0.125, 8))
    normalized = np.clip(np.rint(rgb.astype(np.float32) * gain), 0, 255).astype(np.uint8)
    valid = depth_m > 1e-6
    depth = np.zeros(depth_m.shape, dtype=np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth_m[valid], [1, 99])
        if hi <= lo:
            hi = depth_m[valid].max()
        depth[valid] = ((1 - np.clip((depth_m - lo) / max(hi - lo, 1e-6), 0, 1))[valid] * 255).astype(np.uint8)
    def small(image):
        return cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    return np.concatenate([small(rgb).transpose(2, 0, 1), small(depth)[None], small(luma)[None],
        small(nir)[None], small(reflectance)[None], small(normalized).transpose(2, 0, 1)], axis=0)

def low_frequency(image, grid=8):
    low = cv2.resize(image, (grid, grid), interpolation=cv2.INTER_AREA)
    return cv2.resize(low, (128, 128), interpolation=cv2.INTER_LINEAR)


def select_inputs(bank, method, grid=8, fixed_mean=None):
    if bank.dtype != np.uint8 or bank.ndim != 4 or bank.shape[1:] != (10, 128, 128):
        raise ValueError("Expected frozen uint8 N,10,128,128 bank")
    result = np.zeros((len(bank), 6, 128, 128), dtype=np.float32)
    result[:, :3] = bank[:, 7:10].astype(np.float32) / 255
    result[:, 3] = bank[:, 3].astype(np.float32) / 255
    if method["nir"]:
        result[:, 4] = bank[:, 5].astype(np.float32) / 255
    elif method.get("extra") == "gray":
        for index, frame in enumerate(bank):
            result[index, 4] = cv2.cvtColor(frame[7:10].transpose(1, 2, 0), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    if method["aux"] == "trainmean_r":
        if fixed_mean is None or fixed_mean.shape != (grid, grid):
            raise ValueError("Fixed training-only mean R is required")
        if not np.isfinite(fixed_mean).all() or fixed_mean.min() < 0 or fixed_mean.max() > 1:
            raise ValueError("Invalid mean R")
        result[:, 5] = cv2.resize(fixed_mean.astype(np.float32), (128, 128), interpolation=cv2.INTER_LINEAR)
    elif method["aux"] != "zero":
        for index, frame in enumerate(bank):
            if method["aux"] == "luma":
                value = cv2.cvtColor(frame[7:10].transpose(1, 2, 0), cv2.COLOR_RGB2GRAY)
            else:
                value = frame[{"nir": 5, "r": 6}[method["aux"]]]
            result[index, 5] = low_frequency(value.astype(np.float32) / 255, grid)
    return result

METHODS = {
    "film_rgbd": {"nir": False, "aux": "zero"},
    "film_rgbd_gray": {"nir": False, "extra": "gray", "aux": "luma"},
    "film_nir": {"nir": True, "aux": "zero"},
    "film_r_residual": {"nir": True, "aux": "r"},
}

def inputs(bank, method):
    if method not in METHODS:
        raise ValueError("Unknown method: " + method)
    return select_inputs(bank, METHODS[method])
