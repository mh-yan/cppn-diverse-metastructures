"""Frozen per-axis rank warp of the 2-D behavior descriptor.

Each latent axis is mapped through its empirical distribution on the archive elites (piecewise linear between
quantile knots, linear tails), so that the codes fill the CVT cells evenly. Also the density weights that let
near-duplicate designs share their weight in the calibration.
"""
from __future__ import annotations

import numpy as np


def logit(z, eps=1e-6):
    """Inverse sigmoid of saved codes (offline: the saved latents are sigmoid outputs; ranks are unchanged)."""
    z = np.clip(np.asarray(z, np.float64), eps, 1.0 - eps)
    return np.log(z) - np.log1p(-z)


def _wquantile(u, q, w):
    """Weighted quantiles (midpoint convention, linear between points); w >= 0, not necessarily normalised."""
    u = np.asarray(u, np.float64); w = np.asarray(w, np.float64)
    o = np.argsort(u, kind="stable")
    us, ws = u[o], w[o]
    cw = np.cumsum(ws)
    mid = (cw - 0.5 * ws) / max(cw[-1], 1e-300)
    return np.interp(q, mid, us)


def fit(U, K=257, delta=0.005, tail=0.05, w=None):
    """w: optional per-design weights (e.g. half of the map's mass to the feasible elites)."""
    U = np.asarray(U, np.float64)
    if U.ndim != 2 or len(U) < 2:
        raise ValueError("fit needs an (n, d) array with n >= 2")
    q = np.linspace(0.0, 1.0, K)
    knots = np.stack([(np.quantile(U[:, k], q) if w is None else _wquantile(U[:, k], q, w)) for k in range(U.shape[1])], 0)
    for k in range(knots.shape[0]):            # strictly increasing (ties from duplicated or saturated codes)
        for j in range(1, K):
            if knots[k, j] <= knots[k, j - 1]:
                knots[k, j] = knots[k, j - 1] + 1e-9 * max(1.0, abs(knots[k, j - 1]))
    targets = delta + (1.0 - 2.0 * delta) * q
    m = max(1, int(round(tail * (K - 1))))
    lo = (targets[m] - targets[0]) / np.maximum(knots[:, m] - knots[:, 0], 1e-12)
    hi = (targets[-1] - targets[-1 - m]) / np.maximum(knots[:, -1] - knots[:, -1 - m], 1e-12)
    return dict(knots=knots, targets=targets, lo_slope=lo, hi_slope=hi, delta=float(delta))


def apply(W, U):
    U = np.asarray(U, np.float64)
    out = np.empty_like(U)
    kn, t = W["knots"], W["targets"]
    for k in range(U.shape[1]):
        u = U[:, k]
        v = np.interp(u, kn[k], t)
        lo = u < kn[k, 0]
        hi = u > kn[k, -1]
        v[lo] = t[0] + W["lo_slope"][k] * (u[lo] - kn[k, 0])
        v[hi] = t[-1] + W["hi_slope"][k] * (u[hi] - kn[k, -1])
        out[:, k] = np.clip(v, 0.0, 1.0)
    return out


# ---------------------------------------------------------------- 2-D triangular transport
def _fit_axis(u, K, delta, tail, w=None):
    q = np.linspace(0.0, 1.0, K)
    kn = np.quantile(np.asarray(u, np.float64), q) if w is None else _wquantile(u, q, w)
    for j in range(1, K):
        if kn[j] <= kn[j - 1]:
            kn[j] = kn[j - 1] + 1e-9 * max(1.0, abs(kn[j - 1]))
    t = delta + (1.0 - 2.0 * delta) * q
    m = max(1, int(round(tail * (K - 1))))
    lo = (t[m] - t[0]) / max(kn[m] - kn[0], 1e-12)
    hi = (t[-1] - t[-1 - m]) / max(kn[-1] - kn[-1 - m], 1e-12)
    return dict(knots=kn, targets=t, lo=float(lo), hi=float(hi))


def _apply_axis(w, u):
    u = np.asarray(u, np.float64)
    v = np.interp(u, w["knots"], w["targets"])
    lo = u < w["knots"][0]
    hi = u > w["knots"][-1]
    v[lo] = w["targets"][0] + w["lo"] * (u[lo] - w["knots"][0])
    v[hi] = w["targets"][-1] + w["hi"] * (u[hi] - w["knots"][-1])
    return np.clip(v, 0.0, 1.0)


def fit_kr(U, nb=None, K1=257, K2=65, delta=0.005, tail=0.05, w=None):
    """Knothe-Rosenblatt (triangular) transport of the elites' logits to the uniform law on [0,1]^2 (Rosenblatt 1952;
    Knothe 1957): axis 1 through its empirical CDF; axis 2 through the CDF of u2 CONDITIONAL on the axis-1 rank, fitted
    on nb equal-mass slices of axis 1 and blended linearly between the two nearest slice centres so the map is
    continuous in u1. On the fitted points the image is uniform in 2-D up to the slice blending, so the CVT cells
    receive the elites evenly (the per-axis rank warp only makes the marginals uniform: correlated axes still leave
    cells empty). Monotone in u2 within a slice; the axis-1 order is preserved exactly. New designs beyond the elites'
    range follow the linear tails and are clipped to [0, 1]."""
    U = np.asarray(U, np.float64)
    n = len(U)
    if U.ndim != 2 or U.shape[1] != 2 or n < 16:
        raise ValueError("fit_kr needs an (n, 2) array with n >= 16")
    if nb is None:
        nb = int(np.clip(n // 300, 2, 12))
    if w is not None:
        w = np.asarray(w, np.float64)
        if w.shape != (n,) or (w < 0).any() or w.sum() <= 0:
            raise ValueError("w must be (n,) non-negative with positive sum")
    w1 = _fit_axis(U[:, 0], K1, delta, tail, w)
    v1 = _apply_axis(w1, U[:, 0])
    order = np.argsort(v1, kind="stable")
    if w is None:
        slices = np.array_split(order, nb)
    else:                                                  # equal WEIGHTED mass per slice
        cw = np.cumsum(w[order]) / w.sum()
        slices = np.split(order, np.searchsorted(cw, np.linspace(0.0, 1.0, nb + 1)[1:-1]))
    centres, w2 = [], []
    for s in slices:
        if len(s) < 3:
            continue
        ws = None if w is None else w[s]
        centres.append(float(np.mean(v1[s]) if ws is None else np.average(v1[s], weights=ws)))
        w2.append(_fit_axis(U[s, 1], int(min(K2, max(3, len(s)))), delta, tail, ws))
    nb = len(w2)
    return dict(kind="kr", nb=int(nb), w1=w1, centres=np.array(centres, np.float64), w2=w2, delta=float(delta))


def apply_kr(W, U):
    U = np.asarray(U, np.float64)
    v1 = _apply_axis(W["w1"], U[:, 0])
    c, nb = W["centres"], int(W["nb"])
    j = np.clip(np.searchsorted(c, v1), 1, nb - 1)                    # c[j-1] <= v1 < c[j]
    lam = np.clip((v1 - c[j - 1]) / np.maximum(c[j] - c[j - 1], 1e-12), 0.0, 1.0)
    v2 = np.zeros_like(v1)
    for k in range(nb):
        mL, mR = (j - 1 == k), (j == k)
        idx = np.flatnonzero(mL | mR)
        if len(idx):
            vk = _apply_axis(W["w2"][k], U[idx, 1])
            wk = np.where(mL[idx], 1.0 - lam[idx], 0.0) + np.where(mR[idx], lam[idx], 0.0)
            v2[idx] += wk * vk
    return np.stack([v1, np.clip(v2, 0.0, 1.0)], 1)


def fit_pr(U, delta=0.005, w=None, **kw):
    """PCA rotation of the logits (an isometry: no neighbourhood cost) followed by the per-axis rank warp: removes the
    LINEAR dependence between the axes before the marginals are made uniform. Occupancy between 'rank' and 'kr'."""
    U = np.asarray(U, np.float64)
    mu = U.mean(0)
    C = np.cov((U - mu).T)
    vals, vecs = np.linalg.eigh(C)
    R = vecs[:, ::-1]                                      # columns: principal axes, largest variance first
    if np.linalg.det(R) < 0:
        R[:, 1] = -R[:, 1]
    W = fit((U - mu) @ R, delta=delta, w=w, **kw)
    W.update(kind="pr", mu=mu, R=R)
    return W


def fit_any(U, kind="rank", delta=0.005, w=None, **kw):
    """kind = 'rank' (per-axis rank warp), 'kr' / 'kr<nb>' (2-D triangular transport, nb slices) or 'pr'
    (PCA rotation + per-axis rank warp). w: optional per-design weights (mass of the map)."""
    kind = str(kind)
    if kind.startswith("kr"):
        nb = int(kind[2:]) if kind[2:].isdigit() else None
        W = fit_kr(U, nb=nb, delta=delta, w=w, **kw)
        W["kind"] = "kr"
        return W
    if kind == "pr":
        return fit_pr(U, delta=delta, w=w, **kw)
    W = fit(U, delta=delta, w=w, **kw)
    W["kind"] = "rank"
    return W


def apply_any(W, U):
    k = W.get("kind", "rank")
    if k == "kr":
        return apply_kr(W, U)
    if k == "pr":
        return apply(W, (np.asarray(U, np.float64) - W["mu"]) @ W["R"])
    return apply(W, U)


# ---------------------------------------------------------------- density-debiased mass
def density_weights(masks, r=0.15, chunk=1024):
    """Weight 1 / (number of designs within Jaccard distance r, self included) for every design: a kernel density
    estimate in phenotype space, so that a calibration fitted with these weights gives equal map mass to DISTINCT
    designs instead of to every member (near-duplicate clusters share cells and compete; isolated designs get their
    own cells). masks: (n, H, W) bool (the half masks the archive bins). O(n^2 H W) through matrix products."""
    M = np.asarray(masks, bool).reshape(len(masks), -1).astype(np.float32)
    n = len(M)
    area = M.sum(1)
    dens = np.zeros(n, np.int64)
    for i in range(0, n, chunk):
        inter = M[i:i + chunk] @ M.T                                   # (c, n) intersections
        union = area[i:i + chunk, None] + area[None, :] - inter
        d = 1.0 - inter / np.maximum(union, 1.0)
        dens[i:i + chunk] = (d < r).sum(1)
    return 1.0 / np.maximum(dens, 1)
