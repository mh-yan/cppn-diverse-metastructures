"""Structure measures used to train and to monitor the learned descriptor: material boundaries and distance transforms,
exact boundary chamfer distances, topology labels, and the population summary (trustworthiness, continuity, rank
correlations) logged with the archive.
"""
from __future__ import annotations

import numpy as np

N_CELLS = 400


# ------------------------------------------------------------------ exact chamfer
def boundary_and_edt(masks, border_value=1):
    """masks (n, H, W) bool -> B (n, H*W) float32 inner-boundary indicator, D (n, H*W) float32 distance (pixels) from
    every pixel to that design's boundary. border_value=1: material on the domain frame is NOT boundary (only real
    material/void interfaces count); designs without any interface fall back to the domain frame."""
    from scipy import ndimage as ndi
    n, H, W = masks.shape
    B = np.zeros((n, H * W), np.float32)
    D = np.zeros((n, H * W), np.float32)
    for i, m in enumerate(masks):
        m = np.asarray(m, bool)
        b = (m & ~ndi.binary_erosion(m, border_value=border_value)) if m.any() else np.zeros_like(m)
        if not b.any():
            b = np.zeros_like(m); b[0, :] = b[-1, :] = b[:, 0] = b[:, -1] = True
        B[i] = b.ravel()
        D[i] = ndi.distance_transform_edt(~b).ravel()
    return B, D


def chamfer_matrix(B, D, device="cpu", chunk=1024):
    import torch
    Bt = torch.from_numpy(B).to(device)
    Dt = torch.from_numpy(D).to(device)
    nb = Bt.sum(1, keepdim=True).clamp(min=1.0)
    n = len(B)
    M = torch.empty((n, n), dtype=torch.float32, device=device)
    for i in range(0, n, chunk):
        M[i:i + chunk] = (Bt[i:i + chunk] @ Dt.T) / nb[i:i + chunk]
    C = 0.5 * (M + M.T)
    C.fill_diagonal_(0.0)
    return C.cpu().numpy()


def ranks(Dm):
    """Dm (n, n) -> order (n, n-1) neighbours by increasing distance (self excluded by index), R (n, n) int32 1-based
    rank of j among i's others (R[i, i] = 0). Ties broken by index (stable)."""
    n = Dm.shape[0]
    X = np.array(Dm, np.float32, copy=True)
    np.fill_diagonal(X, np.inf)
    order = np.argsort(X, axis=1, kind="stable")[:, :n - 1]
    R = np.zeros((n, n), np.int32)
    np.put_along_axis(R, order, np.broadcast_to(np.arange(1, n, dtype=np.int32), (n, n - 1)).copy(), axis=1)
    return order, R


# ------------------------------------------------------------------ topology label (corrected)
def _runs(v, min_len=2):
    v = np.asarray(v, np.int8)
    d = np.diff(np.concatenate([[0], v, [0]]))
    return int(((np.flatnonzero(d == -1) - np.flatnonzero(d == 1)) >= min_len).sum())


def topology_label_v2(m, min_px=4):
    """Euler number (8-connected material components minus holes = 4-connected void components not touching the
    border; specks under min_px ignored) and material runs on 3 horizontal and 3 vertical section lines of the right
    half (the design is mirror-symmetric; the axis column is one of the vertical lines)."""
    from scipy import ndimage as ndi
    m = np.asarray(m, bool)
    lab, nc = ndi.label(m, structure=np.ones((3, 3), bool))
    ncc = int((np.bincount(lab.ravel(), minlength=nc + 1)[1:] >= min_px).sum()) if nc else 0
    vl, nv = ndi.label(~m)
    holes = 0
    if nv:
        sizes = np.bincount(vl.ravel(), minlength=nv + 1)
        border = set(np.unique(np.concatenate([vl[0], vl[-1], vl[:, 0], vl[:, -1]])).tolist())
        holes = sum(1 for k in range(1, nv + 1) if k not in border and sizes[k] >= min_px)
    H, W = m.shape
    half = m[:, W // 2:]
    hw = half.shape[1]
    hor = sum(_runs(half[int(f * (H - 1))]) for f in (0.25, 0.5, 0.75))
    ver = sum(_runs(half[:, int(round(f * (hw - 1)))]) for f in (0.0, 1.0 / 3.0, 2.0 / 3.0))
    return int(np.clip(ncc - holes + 3, 0, 6)) * 100 + int(np.clip(hor, 0, 9)) * 10 + int(np.clip(ver, 0, 9))


def merge_rare(labels, min_count=20):
    lab = np.asarray(labels).astype(int).copy()
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    lab = np.where(cnt[inv] < min_count, 1000 + lab // 100, lab)            # Euler bucket only, coded 1000..1006 (no collision)
    _, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    return np.where(cnt[inv] < min_count, -1, lab)                            # still rare: "other"


def _topo_lift(nbr, labels, k=10):
    n = len(labels)
    _, inv, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    c = cnt[inv]
    lift = (labels[nbr[:, :k]] == labels[:, None]).mean(1) - (c - 1) / (n - 1.0)
    lift[(c < k + 1) | (labels < 0)] = np.nan
    return lift


# ------------------------------------------------------------------ per-design scores
def per_design(Dz, Dc, Rc=None, oc=None, labels=None, cells=None, ks=(5, 10, 20), c_mean=None, cum_sorted=None):
    n = Dz.shape[0]
    if Rc is None:
        oc, Rc = ranks(Dc)
    oz, Rz = ranks(Dz)
    out = {}
    for k in ks:
        if n <= 3 * k + 1:
            continue
        norm = 2.0 / (k * (2 * n - 3 * k - 1))
        out[f"trust{k}"] = 1.0 - norm * np.clip(np.take_along_axis(Rc, oz[:, :k], 1) - k, 0, None).sum(1)
        out[f"cont{k}"] = 1.0 - norm * np.clip(np.take_along_axis(Rz, oc[:, :k], 1) - k, 0, None).sum(1)
    m1 = n - 1
    out["rho_row"] = 1.0 - 6.0 * ((Rz.astype(np.float64) - Rc) ** 2).sum(1) / (m1 * (m1 * m1 - 1.0))
    k = 10
    hit = (np.take_along_axis(Rc, oz[:, :k], 1) <= k).astype(np.float64)
    out["prec10"] = hit.mean(1)
    out["map10"] = (np.cumsum(hit, 1) / np.arange(1, k + 1) * hit).sum(1) / k
    if labels is not None:
        out["topo_lift"] = _topo_lift(oz, np.asarray(labels), 10)
    if cells is not None:
        cm = float(Dc[np.triu_indices(n, 1)].mean()) if c_mean is None else c_mean
        same = cells[:, None] == cells[None, :]
        np.fill_diagonal(same, False)
        ns = same.sum(1)
        ok = ns > 0
        r = np.full(n, np.nan)
        r[ok] = np.where(same, Dc, 0.0).sum(1)[ok] / ns[ok]
        out["coherence"] = r / cm
        cn = np.full(n, np.nan)
        if cum_sorted is not None:
            u = Dc.sum(1, dtype=np.float64) / (n - 1.0)
            kk = np.minimum(ns, cum_sorted.shape[1])
            o = np.full(n, np.nan)
            ii = np.flatnonzero(ok)
            o[ii] = cum_sorted[ii, kk[ii] - 1] / kk[ii]
            for i in np.flatnonzero(ok & (ns > cum_sorted.shape[1])):      # exact where the cap truncated the oracle
                o[i] = Dc[i, oc[i, :ns[i]]].astype(np.float64).mean()
            den = u - o
            good = ok & (den > 1e-9)
            cn[good] = (u[good] - r[good]) / den[good]
        out["coh_norm"] = cn
    return out


def _mean(v, idx=None):
    v = np.asarray(v, float) if idx is None else np.asarray(v, float)[idx]
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


class Population:
    """One evaluation population: masks -> exact chamfer, structural ranks, oracle cumulative sums, topology labels."""

    def __init__(self, masks, device="cpu", name="pop", n_cells=N_CELLS, border_value=1, kmax_oracle=1000,
                 exact_pairs_max=25_000_000):
        from scipy.stats import rankdata
        masks = np.asarray(masks, bool)
        self.name, self.n, self.n_cells = name, len(masks), n_cells
        B, D = boundary_and_edt(masks, border_value)
        self.C = chamfer_matrix(B, D, device=device)
        del B, D
        self.oc, self.Rc = ranks(self.C)
        K = max(1, min(self.n - 1, kmax_oracle))
        self.cum_sorted = np.cumsum(np.take_along_axis(self.C, self.oc[:, :K], 1).astype(np.float64), 1)
        self.labels = merge_rare(np.array([topology_label_v2(m) for m in masks]), 20)
        iu = np.triu_indices(self.n, 1)
        self.c_mean = float(self.C[iu].mean())
        self.k_cell = max(5, int(round(self.n / n_cells)))
        tl = _topo_lift(self.oc, self.labels, 10)
        self.topo_ceiling = float(np.nanmean(tl)) if np.isfinite(tl).any() else float("nan")
        self.topo_scored = float(np.isfinite(tl).mean())
        self.n_topo_classes = int(len(np.unique(self.labels)))
        self.exact_pairs = len(iu[0]) <= exact_pairs_max
        if self.exact_pairs:
            self._pa, self._pb = iu
            self._rc = rankdata(self.C[iu]).astype(np.float64)
            self._rc -= self._rc.mean()
        else:
            self._pa = self._pb = self._rc = None

    def info(self):
        return dict(n=self.n, k_cell=self.k_cell, topo_ceiling=self.topo_ceiling, topo_scored=self.topo_scored,
                    n_topo_classes=self.n_topo_classes, exact_pairs=bool(self.exact_pairs), c_mean=self.c_mean)

    def score(self, Z, cent=None, ks=(5, 10, 20), pairs=200000, seed=0):
        from scipy.spatial import cKDTree
        from scipy.spatial.distance import cdist
        from scipy.stats import rankdata, spearmanr
        Z = np.asarray(Z, np.float64)
        Dz = cdist(Z, Z)
        cells = cKDTree(cent).query(Z, k=1)[1] if cent is not None else None
        kset = tuple(sorted(set(ks) | {self.k_cell}))
        pdz = per_design(Dz, self.C, self.Rc, self.oc, self.labels, cells, kset, self.c_mean, self.cum_sorted)
        if f"trust{self.k_cell}" in pdz:
            pdz["trustkc"] = pdz[f"trust{self.k_cell}"]; pdz["contkc"] = pdz[f"cont{self.k_cell}"]
        if self.exact_pairs:
            rz = rankdata(Dz[self._pa, self._pb]); rz -= rz.mean()
            rho = float((rz * self._rc).sum() / np.sqrt((rz * rz).sum() * (self._rc * self._rc).sum()))
        else:
            rng = np.random.RandomState(seed)
            a = rng.randint(0, self.n, 2 * pairs); b = rng.randint(0, self.n, 2 * pairs)
            ok = a != b; a, b = a[ok][:pairs], b[ok][:pairs]
            rho = float(spearmanr(Dz[a, b], self.C[a, b]).correlation)
        glob = dict(rho_pairs=rho, z_std=[float(s) for s in Z.std(0)], k_cell=self.k_cell)
        if cells is not None:
            nc = len(cent)
            occ = int(len(np.unique(cells)))
            p = np.bincount(cells, minlength=nc) / float(self.n)
            p = p[p > 0]
            glob.update(cells=occ, occ_ratio=float(occ / (nc * (1.0 - np.exp(-self.n / nc)))),
                        cell_perplexity=float(np.exp(-(p * np.log(p)).sum()) / nc))
        return pdz, cells, glob


def summarize(pdz, cells=None, glob=None):
    s = {k: _mean(v) for k, v in pdz.items()}
    if glob:
        s.update(glob)
    return s
