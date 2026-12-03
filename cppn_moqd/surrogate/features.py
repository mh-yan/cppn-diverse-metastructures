"""Raster helpers of the surrogate: half-domain masks (the decoded design is mirror symmetric), raster features,
feasibility gates, signed distance functions, the Standardizer of the targets and batched prediction.

Conventions: decode grid (101, 201) = (ny, nx) over the 2 x 1 domain (h = 0.01); row 0 is the bottom edge (heat sink
and load strip), the last row the top edge, column 0 the left and the last column the right clamped wall.
"""
from __future__ import annotations


import numpy as np

try:  # torch is only needed for the model, not for the geometry helpers
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # pragma: no cover
    torch = None
    nn = object

# ------------------------------------------------------------------ geometry constants
LX, LY = 2.0, 1.0
GRID = (101, 201)                     # (ny, nx) decode grid, must equal run.V2_GRID
H = LX / (GRID[1] - 1)                # 0.01
HY = LY / (GRID[0] - 1)               # 0.01
STRIP_HALF = 0.02 * LX                # 0.04
Q_TOTAL = 0.25 * LX                   # 0.5, the fixed total heat of thermoelastic.fem
MIN_WALL, MIN_TOP, MIN_STRIP = 0.1, 0.1, 0.5 * 2 * STRIP_HALF
HALF = GRID[1] // 2                   # 100 -> half domain = cols 100..200

FEATURE_NAMES = ("L_left", "L_top", "L_strip", "vf", "q_n",
                 "row_min", "row_top", "col_min", "col_mid", "n_row_pinch")
N_FEAT = len(FEATURE_NAMES)


# ------------------------------------------------------------------ raster geometry
def half_mask(mask):
    """(ny, nx) full mask -> (ny, nx - nx//2) right half.  Mirror symmetry is exact."""
    m = np.asarray(mask)
    return m[:, m.shape[1] // 2:]


def raster_features(mask):
    """Exact-from-raster boundary/geometry features of a FULL (ny, nx) mask.

    Everything the FEA feasibility gates look at can be read off the raster without
    meshing, which is why the surrogate is only ever asked about gate-passing designs.
    The raster contact lengths are pixel-quantised versions of the mmg mesh lengths
    (agreement measured in the offline prototype); q_n = Q / L_top is the *exact*
    normal heat flux that thermoelastic.fem applies, so it is handed to the network directly.
    """
    m = np.asarray(mask, dtype=bool)
    ny, nx = m.shape
    xs = np.linspace(0.0, LX, nx)
    strip = np.abs(xs - LX / 2.0) <= STRIP_HALF + 1e-12
    hy, hx = LY / (ny - 1), LX / (nx - 1)
    L_left = m[:, 0].sum() * hy
    L_right = m[:, -1].sum() * hy
    L_top = m[-1, :].sum() * hx
    L_strip = m[0, strip].sum() * hx
    rowfrac = m.mean(axis=1)
    colfrac = m.mean(axis=0)
    return dict(
        L_left=float(L_left), L_right=float(L_right), L_top=float(L_top),
        L_strip=float(L_strip), vf=float(m.mean()),
        q_n=float(Q_TOTAL / max(L_top, 1e-9)),
        row_min=float(rowfrac.min()), row_top=float(rowfrac[-1]),
        col_min=float(colfrac.min()), col_mid=float(colfrac[nx // 2]),
        n_row_pinch=float((rowfrac < 0.05).sum()),
    )


def gates_pass(feat, margin=0.0):
    """Raster proxy of the thermo_fit feasibility gates.

    `margin` shrinks the gate so that designs *near* the threshold are still sent to the
    real FEA (the raster length is quantised in steps of h = 0.01 = one gate-tenth).
    Use margin > 0 when you want the proxy to be conservative (never reject something the
    FEA would have accepted).
    """
    return (feat["L_left"] >= MIN_WALL - margin and feat["L_right"] >= MIN_WALL - margin
            and feat["L_top"] >= MIN_TOP - margin and feat["L_strip"] >= MIN_STRIP - margin)


def sdf_from_mask(mask, band=0.10):
    """Signed distance in physical units, clipped to +/- band and rescaled to [-1, 1].

    Material < 0 (same sign convention as `VolumeDecoder.vae_field`), but with a much
    narrower band: the archive/VAE field uses band = 0.5 (50 px) which saturates almost
    everywhere; band = 0.10 (10 px) resolves the strut thickness, which is what the
    stiffness / conductivity of a strut actually depends on.
    """
    from scipy import ndimage as ndi
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return np.ones(m.shape, np.float32)
    if m.all():
        return -np.ones(m.shape, np.float32)
    d = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
    return np.clip(d * H / band, -1.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ normalisation
class Standardizer:
    def __init__(self, mean=None, std=None):
        self.mean, self.std = mean, std

    def fit(self, x):
        x = np.asarray(x, np.float64)
        self.mean = x.mean(0)
        self.std = np.maximum(x.std(0), 1e-8)
        return self

    def __call__(self, x):
        return ((np.asarray(x, np.float64) - self.mean) / self.std).astype(np.float32)

    def inv(self, z):
        return np.asarray(z, np.float64) * self.std + self.mean

    def state(self):
        return dict(mean=np.asarray(self.mean).tolist(), std=np.asarray(self.std).tolist())

    @classmethod
    def from_state(cls, s):
        return cls(np.array(s["mean"]), np.array(s["std"]))


# ------------------------------------------------------------------ model
if torch is not None:

    class ResBlock(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
            self.b1 = nn.BatchNorm2d(c)
            self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
            self.b2 = nn.BatchNorm2d(c)

        def forward(self, x):
            h = F.relu(self.b1(self.c1(x)), inplace=True)
            h = self.b2(self.c2(h))
            return F.relu(x + h, inplace=True)

    class ThermoCNN(nn.Module):
        """Residual encoder -> (global + 2x2 spatial) pooling -> FC head per target.

        Same skeleton as the paper's Fig. 7 (residual blocks, global pooling, FC) but:
        * one trunk with two heads instead of two independent networks -- Cs and Ct share
          the same geometric features (load path / conduction path) and the training set
          is identical for both, so the trunk is trained on 2x the signal for the same
          FLOPs, and one forward pass gives both objectives;
        * pooling keeps a coarse 2x2 spatial map in addition to the global average: the
          boundary conditions are at *fixed places* (bottom-centre load strip, top edge
          flux, right wall clamp) so purely global pooling would throw away exactly the
          information that distinguishes "material near the wall" from "material in the
          middle";
        * `n_aux` exact scalar features (contact lengths, vf, q_n) are concatenated to the
          pooled vector: they are computed from the raster for free and they are what the
          BCs actually depend on.
        """

        def __init__(self, in_ch=4, n_aux=N_FEAT, widths=(24, 48, 96), blocks=(1, 1, 1),
                     n_out=2, head_hidden=96, dropout=0.0):
            super().__init__()
            w0, w1, w2 = widths
            self.stem = nn.Sequential(nn.Conv2d(in_ch, w0, 3, stride=2, padding=1, bias=False),
                                      nn.BatchNorm2d(w0), nn.ReLU(inplace=True))          # 51x51
            self.s1 = nn.Sequential(*[ResBlock(w0) for _ in range(blocks[0])])
            self.d1 = nn.Sequential(nn.Conv2d(w0, w1, 3, stride=2, padding=1, bias=False),
                                    nn.BatchNorm2d(w1), nn.ReLU(inplace=True))            # 26x26
            self.s2 = nn.Sequential(*[ResBlock(w1) for _ in range(blocks[1])])
            self.d2 = nn.Sequential(nn.Conv2d(w1, w2, 3, stride=2, padding=1, bias=False),
                                    nn.BatchNorm2d(w2), nn.ReLU(inplace=True))            # 13x13
            self.s3 = nn.Sequential(*[ResBlock(w2) for _ in range(blocks[2])])
            feat = w2 * 5 + n_aux                       # 1x1 + 2x2 maps + aux scalars
            self.n_out = n_out
            self.heads = nn.ModuleList([
                nn.Sequential(nn.Linear(feat, head_hidden), nn.ReLU(inplace=True),
                              nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                              nn.Linear(head_hidden, 1))
                for _ in range(n_out)])

        @staticmethod
        def _pool(h):
            """global average + 2x2 quadrant averages.

            Done by slicing rather than AdaptiveAvgPool2d(2): the trunk map is 13x13,
            which the MPS backend refuses to adaptively pool (non-divisible sizes), and
            slicing is exact and portable across cpu / mps / cuda.
            """
            H, W = h.shape[-2], h.shape[-1]
            a, b = H // 2, W // 2
            q = [h[..., :a, :b], h[..., :a, b:], h[..., a:, :b], h[..., a:, b:]]
            return torch.cat([h.mean((-2, -1))] + [p.mean((-2, -1)) for p in q], 1)

        def forward(self, x, aux):
            h = self.s3(self.d2(self.s2(self.d1(self.s1(self.stem(x))))))
            g = torch.cat([self._pool(h), aux], 1)
            return torch.cat([hd(g) for hd in self.heads], 1)

    class Ensemble(nn.Module):
        """K independent ThermoCNNs.  mean = prediction, std = epistemic uncertainty
        signal used to pick individuals for FEA validation (deep ensembles,
        Lakshminarayanan et al. 2017)."""

        def __init__(self, k=3, **kw):
            super().__init__()
            self.models = nn.ModuleList([ThermoCNN(**kw) for _ in range(k)])

        def forward(self, x, aux):
            return torch.stack([m(x, aux) for m in self.models], 0)   # (K, B, n_out)

        @torch.no_grad()
        def predict(self, x, aux):
            y = self(x, aux)
            return y.mean(0), y.std(0)


@torch.no_grad()
def predict(model, X, A, bs=512):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        out.append(model(X[i:i + bs], A[i:i + bs]))
    return torch.cat(out, 0).cpu().numpy()
