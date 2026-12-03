"""Encoding and decoding of the thermoelastic example (THERMO_V2=1).

quad_features      CPPN inputs [u, v, u^2, v^2, u v]: a Gaussian hidden node then describes a thin curved bar
VolumeDecoder      volume-constrained decoding: bisection on the level t such that the 4-connected component that
                   touches the load strip has exactly the target volume fraction (THERMO_VF); other fragments are
                   removed, so every genotype gives a connected, loaded design of exact volume
material_mask      the decoded material mask
fix_output_activation  fixes the activation of the output node
"""
import os

import numpy as np
from scipy import ndimage as ndi

_ST4 = ndi.generate_binary_structure(2, 1)


# ------------------------------------------------------------------ 1. input encoding
def quad_features(pts):
    """pts: (P, 2) normalized coordinates (u=|x| in [0,1] after mirroring, v in [-1,1]) -> (P, 5)."""
    pts = np.asarray(pts, dtype=np.float64)
    u, v = pts[:, 0], pts[:, 1]
    return np.stack([u, v, u * u, v * v, u * v], axis=1)


# ------------------------------------------------------------------ 2. decoder
class VolumeDecoder:
    """Volume-constrained connected-component decoding.
    Steps: (1) the load pad (a 0.12x0.04 block at the middle of the bottom edge) is forced to material: the load needs material where it is applied, this is part of the problem definition;
           (2) bisect on the level t, take the 4-connected component of {field < t} that contains the load pad, find the smallest t at which its area first reaches >= Vf;
           (3) if the component "jumps" over Vf at t (merging with another large blob), trim the excess material in batches from high to low field value (the pixels the CPPN itself wants least)
               and take the load component again, until |area - Vf| <= tol. Result: connected, exact volume, load attached."""

    def __init__(self, grid_shape, Lx, vf, strip_half_frac=0.02, vf_tol=0.02, pad=(0.06, 0.04), trim=None):
        self.ny, self.nx = grid_shape
        self.trim = (os.environ.get("V2_TRIM", "0").strip() == "1") if trim is None else bool(trim)
        self.vf = float(vf)
        self.vf_tol = vf_tol
        self.Lx = Lx
        xs = np.linspace(0.0, Lx, self.nx)
        ys = np.linspace(0.0, Lx / 2.0, self.ny)  # Ly = Lx/2 (2x1 domain)
        self.load_cols = np.where(np.abs(xs - Lx / 2.0) <= strip_half_frac * Lx + 1e-12)[0]
        X, Y = np.meshgrid(xs, ys)
        self.pad = (np.abs(X - Lx / 2.0) <= pad[0] + 1e-12) & (Y <= pad[1] + 1e-12)

    def load_component(self, mask):
        lab, n = ndi.label(mask, structure=_ST4)
        ids = np.unique(lab[0, self.load_cols])  # row 0 = bottom edge y=0
        ids = ids[ids > 0]
        if len(ids) == 0:
            return np.zeros_like(mask)
        return np.isin(lab, ids)

    def decode(self, field):
        """field (ny, nx): material = field < t. Returns (mask, t, vf_achieved, ok)."""
        f = np.array(field, dtype=np.float64)
        if not np.all(np.isfinite(f)):
            return np.zeros(f.shape, bool), 0.0, 0.0, False
        lo, hi = float(f.min()), float(f.max())
        f[self.pad] = lo - 1.0  # load pad forced to material
        lo = lo - 1.0
        n_tot = f.size
        n_target = int(round(self.vf * n_tot))
        n_tol = int(round(self.vf_tol * n_tot))
        if hi - lo < 1e-12:
            return np.zeros(f.shape, bool), hi, 0.0, False
        hi0 = hi + 1e-9
        if self.load_component(f < hi0).sum() < n_target - n_tol:
            m = self.load_component(f < hi0)
            return m, hi0, float(m.mean()), False
        for _ in range(40):  # smallest t such that the load component area >= target
            t = 0.5 * (lo + hi0)
            if self.load_component(f < t).sum() < n_target:
                lo = t
            else:
                hi0 = t
        if self.trim:
            # optional: on overshoot, trim from far to near by (smoothed) geodesic distance to the exact target. Off by default: the shape must be exactly a CPPN level set.
            t = hi0
            mask = self.load_component(f < t)
            if mask.sum() > n_target:
                dist = self.geodesic(mask).astype(np.float64)
                dist[~mask] = 0.0
                num = ndi.gaussian_filter(dist, 2.0)
                den = ndi.gaussian_filter(mask.astype(np.float64), 2.0)
                dist = np.where(mask, num / np.maximum(den, 1e-9), 0.0)
                idx = np.flatnonzero(mask)
                order = np.lexsort((f.ravel()[idx], dist.ravel()[idx]))
                keep = np.zeros(n_tot, bool)
                keep[idx[order[:n_target]]] = True
                mask = keep.reshape(mask.shape)
        else:
            # no trimming: take "the largest level not exceeding Vf". Individuals whose material region jumps with t can only use less material (a loss, never a gain),
            # so evolution naturally avoids jumping fields; the shape is exactly a CPPN level set, with no artificial cuts.
            m_hi = self.load_component(f < hi0)
            if m_hi.sum() <= n_target + max(int(0.002 * n_tot), 8):  # continuous growth: hi and lo differ by only a few pixels
                t, mask = hi0, m_hi
            else:
                t = lo
                mask = self.load_component(f < lo)
        vf = float(mask.mean())
        ok = mask.sum() >= n_target - n_tol  # can only be slightly less (load component not large enough), never more
        return mask, t, vf, ok

    def geodesic(self, mask):
        """4-neighbor geodesic (BFS) distance inside mask from the load pad; unreachable = a large number."""
        dist = np.full(mask.shape, 10 ** 9, dtype=np.int64)
        frontier = self.pad & mask
        dist[frontier] = 0
        d = 0
        while frontier.any():
            d += 1
            nb = ndi.binary_dilation(frontier, structure=_ST4) & mask & (dist > d)
            dist[nb] = d
            frontier = nb
        return dist

    def levelset(self, field, t, mask):
        """Field for mmg: keeps the CPPN's own smooth level set f - t + 0.5 (material < 0.5); only pixels that were "trimmed/dropped but f<t"
        are mirrored about 0.5 (1 - f2), so the interface lies exactly midway between the centers of kept and flipped pixels and the volume does not grow.
        (A distance field of the mask was used before: the mask is made of pixel steps, its iso-lines undulate with the pixel period and the structure edges look rough.)"""
        f2 = np.asarray(field, dtype=np.float64) - t + 0.5
        f2 = f2.copy()
        f2[self.pad & mask] = np.minimum(f2[self.pad & mask], 0.5 - 1e-3)  # load pad forced to material
        flip = (~mask) & (f2 < 0.5)
        f2[flip] = 1.0 - f2[flip] + 1e-3
        return f2

    def vae_field(self, mask, shape, band=0.5, centered=True):
        """Field for the VAE/archive: the signed distance of the mask (positive outside, negative inside, physical units) mapped to [-1,1], material < 0.
        Measured (252 samples of front members and local mutants, 25 epochs): 0/1 mask or [0,1] narrow-band distance field -> the latent space collapses to 1 cell;
        raw CPPN field: 3 cells; zero-centered distance field with band width 0.5: 52 cells. Analysis scripts recognize this convention by output.min()<0."""
        ny, nx = mask.shape
        h = self.Lx / (nx - 1)
        if mask.any() and not mask.all():
            sdf = ndi.distance_transform_edt(~mask) - ndi.distance_transform_edt(mask)
        else:
            sdf = np.full(mask.shape, 1.0 if not mask.any() else -1.0) * band / h
        f = np.clip(sdf * h / band, -1.0, 1.0)
        if not centered:
            f = 0.5 + 0.5 * f
        rows = np.round(np.linspace(0, ny - 1, shape[0])).astype(int)
        cols = np.round(np.linspace(0, nx - 1, shape[1])).astype(int)
        return f[np.ix_(rows, cols)]


def material_mask(output):
    """Material mask of genome.output in the archive/front: material < 0 in the THERMO_V2 distance-field convention (range includes negatives), material < 0.5 in the older convention."""
    out = np.asarray(output)
    return out < (0.0 if out.min() < 0 else 0.5)


OUTPUT_ACT = "sigmoid"


def fix_output_activation(genome, gc, act=OUTPUT_ACT):
    """The output node is fixed to a monotonic activation (sigmoid): activation_default=gauss in the config is meant for hidden nodes ("bars"); if the output were
    gauss too, the field would be non-monotonic in pre, and "a bar raises pre" would no longer mean "becomes material". Fix it for the initial population and after every standard NEAT mutation."""
    for k in gc.output_keys:
        if k in genome.nodes:
            genome.nodes[k].activation = act
    return genome
