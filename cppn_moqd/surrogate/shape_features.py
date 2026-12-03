"""Eight scale-invariant shape features of a mask (volume, centroid, second moments, mass ratios, boundary density, Euler number). With the frozen PCA in space_ref.npz they give a descriptor-independent partition that the surrogate uses to spread its verification budget over the cells."""
from __future__ import annotations


import numpy as np


# ------------------------------------------------------------------ geometric descriptor (shared space)
def shape_features(m):
    """Mask (H, W) bool → 8 scale-invariant shape quantities: volume fraction, normalized row/column centroid and second moments, top/bottom and left/right mass ratios, boundary length density, Euler number."""
    from scipy import ndimage as ndi
    H, W = m.shape
    a = m.sum()
    if a == 0:
        return np.zeros(8, np.float64)
    ys, xs = np.nonzero(m)
    yc, xc = ys.mean() / (H - 1), xs.mean() / (W - 1)
    yv, xv = ys.std() / (H - 1), xs.std() / (W - 1)
    top = m[: H // 2].sum() / a
    left = m[:, : W // 2].sum() / a
    per = float(np.abs(np.diff(m.astype(np.int8), axis=0)).sum() + np.abs(np.diff(m.astype(np.int8), axis=1)).sum())
    ncc = ndi.label(m)[1]
    nh = ndi.label(~m)[1] - 1                      # background connected components minus the exterior = number of holes
    return np.array([a / m.size, yc, xc, yv, xv, top, left, per / m.size + 0.01 * (ncc - nh)], np.float64)
