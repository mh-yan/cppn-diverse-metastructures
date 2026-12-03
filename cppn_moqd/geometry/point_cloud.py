"""Vectorized symmetric point clouds of the unit cell (p4mm and p4 symmetry), the inputs of the CPPN."""
import numpy as np

from cppn_moqd.geometry import utils


def sym4_pcd_fast(shapex, shapey):
    """D4 folding: the left half copies the right half, the bottom half copies the top half (mirrored by index), swap when y>=x in the first quadrant
    -> the representative of each point is (x[max(i,j)], y[min(i,j)]), with i/j the column/row index after mirroring."""
    l, w = 2 * shapex + 1, 2 * shapey + 1
    x = utils.normalize(np.linspace(0, 1, l), 0, 1)
    y = utils.normalize(np.linspace(0, 1, w), 0, 1)
    cols, rows = np.arange(l), np.arange(w)
    cr = np.where(cols < (l - 1) / 2, l - 1 - cols, cols)
    rt = np.where(rows < (w - 1) / 2, w - 1 - rows, rows)
    R, C = np.meshgrid(rt, cr, indexing="ij")
    hi, lo = np.maximum(C, R), np.minimum(C, R)
    return np.stack([x[hi], y[lo]], axis=-1).reshape(-1, 2)


def sym_rotate_fast(shapex, shapey):
    """C4 folding, a byte-exact replica of the scan-order semantics of the original implementation: in scan order, each point of the
    first quadrant (positive half-axes included) writes itself to the positions of its three rotated images; when a position is
    written several times the last write wins (this happens on the coordinate axes)."""
    l, w = 2 * shapex + 1, 2 * shapey + 1
    assert l == w, "sym_rotate requires a square grid"
    n = l
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    old = np.round(np.stack([X.ravel(), Y.ravel()], axis=1), decimals=4)
    rows, cols = np.divmod(np.arange(n * n), n)
    q1 = np.nonzero((old[:, 0] >= 0) & (old[:, 1] >= 0))[0]
    r, c = rows[q1], cols[q1]
    t1 = (n - 1 - c) * n + r            # (x,y) -> (y,-x)
    t2 = (n - 1 - r) * n + (n - 1 - c)  # (x,y) -> (-x,-y)
    t3 = c * n + (n - 1 - r)            # (x,y) -> (-y,x)
    src = np.concatenate([q1, q1, q1])
    tgt = np.concatenate([t1, t2, t3])
    order = np.argsort(src, kind="stable")
    src, tgt = src[order][::-1], tgt[order][::-1]
    ut, first = np.unique(tgt, return_index=True)
    new = old.copy()
    new[ut] = old[src[first]]
    return new
