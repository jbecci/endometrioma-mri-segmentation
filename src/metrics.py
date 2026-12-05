"""Segmentation metrics and the bootstrap confidence interval."""

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree


def dice(a, b):
    a = a.astype(bool)
    b = b.astype(bool)
    denom = a.sum() + b.sum()
    if denom == 0:
        return np.nan
    return 2.0 * np.logical_and(a, b).sum() / denom


def jaccard(a, b):
    a = a.astype(bool)
    b = b.astype(bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return np.nan
    return np.logical_and(a, b).sum() / union


def surface_points(mask, ref, world_fn):
    """World-space coordinates (mm) of the mask's boundary voxels."""
    mask = mask.astype(bool)
    if not mask.any():
        return np.zeros((0, 3))
    eroded = ndimage.binary_erosion(mask, ndimage.generate_binary_structure(3, 1),
                                    border_value=0)
    return world_fn(np.argwhere(mask & ~eroded), ref)


def surface_distances(a, b, ref, world_fn):
    """Symmetric surface distances in mm. Returns (hd95, msd, hd_max) or NaNs when either mask is empty."""
    pa = surface_points(a, ref, world_fn)
    pb = surface_points(b, ref, world_fn)
    if len(pa) == 0 or len(pb) == 0:
        return np.nan, np.nan, np.nan
    d_ab, _ = cKDTree(pb).query(pa, k=1)
    d_ba, _ = cKDTree(pa).query(pb, k=1)
    both = np.concatenate([d_ab, d_ba])
    return (float(np.percentile(both, 95)),
            float(both.mean()),
            float(both.max()))


def volumes_mm3(a, b, voxel_vol):
    va = float(a.astype(bool).sum() * voxel_vol)
    vb = float(b.astype(bool).sum() * voxel_vol)
    absdiff = abs(va - vb)
    reldiff = absdiff / ((va + vb) / 2) if (va + vb) > 0 else np.nan
    return va, vb, absdiff, reldiff


def bootstrap_ci(x, n=10000, seed=0):
    """Percentile bootstrap 95% CI on the mean."""
    x = np.asarray(pd.Series(x).dropna())
    if len(x) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))
