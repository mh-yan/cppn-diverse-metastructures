"""Full-domain masks and descriptor fields (zero-centered signed distance, 51 x 101) from the packed half-domain masks."""
from __future__ import annotations


import numpy as np


HY, HXH = 101, 101
VAE_SHAPE = (51, 101)


# ----------------------------------------------------------------- data
def vae_fields(packed):
    """Fine half-domain masks → full-domain masks → VAE fields (zero-centered SDF with band width 0.5, 51×101), consistent with decoding.VolumeDecoder.vae_field."""
    from scipy import ndimage as ndi
    n = len(packed)
    out = np.empty((n, VAE_SHAPE[0] * VAE_SHAPE[1]), np.float32)
    rows = np.round(np.linspace(0, 100, VAE_SHAPE[0])).astype(int)
    cols = np.round(np.linspace(0, 200, VAE_SHAPE[1])).astype(int)
    masks = np.empty((n, 101, 201), bool)
    for i in range(n):
        h = np.unpackbits(packed[i], count=HY * HXH).reshape(HY, HXH).astype(bool)
        m = np.concatenate([h[:, ::-1][:, :-1], h], 1)
        masks[i] = m
        if m.any() and not m.all():
            sdf = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
        else:
            sdf = np.full(m.shape, 1.0 if not m.any() else -1.0) * 50.0
        f = np.clip(sdf * 0.01 / 0.5, -1.0, 1.0)
        out[i] = f[np.ix_(rows, cols)].ravel()
    return out, masks
