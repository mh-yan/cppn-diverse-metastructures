"""One network for the fitness surrogate and the behavior descriptor (SUR_BD=1, SUR_BD_MODE=uni).

Geometry stream G: input the signed distance function of the mask; output a 2-D code z in [0, 1]^2 (the behavior
descriptor) and a decoder. Trained only by descriptor losses: reconstruction and a neighbor-embedding loss on the
boundary chamfer distance between designs. No surrogate gradient reaches G.
Physics stream P: input the SDF, the CPPN field and the coarse finite element fields; output the residual
log10(full model) - log10(coarse model) of both objectives, with a scale head. Trained with G frozen.
A configuration name (SUR_UNI_CFG, e.g. uni_lvl_het_xs) lists the options as tokens, see parse_uni.
"""
from __future__ import annotations

import hashlib
import math
import os
import time

import numpy as np

from cppn_moqd.surrogate import features as S
from cppn_moqd.surrogate import cnn as A
from cppn_moqd.surrogate import descriptor_metrics as E2
from cppn_moqd.surrogate import descriptor_net as BM
import torch
import torch.nn as nn
import torch.nn.functional as F

HY = HXH = 101


# ----------------------------------------------------------------- config
def parse_uni(name):
    parts = name.split("_")
    if parts[0] != "uni":
        raise ValueError(f"config must start with 'uni': {name!r}")
    w = dict(geo=True, phys=True, fuse=False, rw=1.0, ne=0.0, pp=15.0, nb=0, zn=0.025, pool=8, het=False, di=False,
             lvl=False, fonly=False, ph=1.0, ep=160, bs=256, mode="scratch", wide=False, ema=0.0, dual=False,
             sn=0.0, tp=0.0, k=15, phi=False, sw=0.0, bnr=False, xs=False, sj=0.0)
    for t in parts[1:]:
        if t == "nog":
            w["geo"] = False
        elif t == "nop":
            w["phys"] = False
        elif t in ("fuse", "het", "di", "lvl", "fonly", "wide", "dual", "phi", "bnr", "xs"):
            w[t] = True
        elif t.startswith("sw"):
            w["sw"] = float(t[2:])
        elif t in ("warm", "anchor"):
            w["mode"] = t
        elif t.startswith("rw"):
            w["rw"] = float(t[2:])
        elif t.startswith("ne"):
            w["ne"] = float(t[2:])
        elif t.startswith("pp"):
            w["pp"] = float(t[2:])
        elif t.startswith("nb"):
            w["nb"] = int(t[2:])
        elif t.startswith("zn"):
            w["zn"] = float(t[2:])
        elif t.startswith("ph"):
            w["ph"] = float(t[2:])
        elif t.startswith("ema"):
            w["ema"] = float(t[3:])
        elif t.startswith("sn"):
            w["sn"] = float(t[2:])
        elif t.startswith("sj"):
            w["sj"] = float(t[2:])                    # soft-neighbour loss with JACCARD-nearest masks (the diversity metric's own notion of "same design")
        elif t.startswith("tp"):
            w["tp"] = float(t[2:])
        elif t[0] == "k" and t[1:].isdigit():
            w["k"] = int(t[1:])
        elif t.startswith("ep"):
            w["ep"] = int(t[2:])
        elif t.startswith("bs"):
            w["bs"] = int(t[2:])
        elif t[0] == "p" and t[1:].isdigit():
            w["pool"] = int(t[1:])
        elif t[0] == "x" and len(t) > 1:
            pass                                    # name-only marker (e.g. xm = trained with --extra-masks)
        else:
            raise ValueError(f"unrecognised token {t!r} in {name!r}")
    if w["fuse"] and not w["geo"]:
        raise ValueError("fuse needs the geometry stream")
    if w["lvl"] and w["fonly"]:
        raise ValueError("lvl and fonly are exclusive")
    if w["dual"] and not (w["lvl"] or w["fonly"]):
        raise ValueError("dual (both levels' fields as input) needs lvl or fonly")
    return w


# ----------------------------------------------------------------- data
def _sdf_stack(masks_half, band):
    return np.stack([S.sdf_from_mask(m, band) for m in masks_half]).astype(np.float32)[:, None]


def xs_degraded_batch(F, M):
    """The three saturation-aware level-set channels (token `xs`) from the STORED field F = clip(4 (f - t), -1, 1)
    (n, 101, 101; float16 in the store) and the half mask M (n, 101, 101; material = True): (0) material fraction of
    every right edge and (1) of every up edge as the body-fitted mesher interpolates it (crossing at
    |phi_m| / (|phi_m| + phi_v) from the material node; a void node of a dropped fragment is flipped as in
    VolumeDecoder.levelset), 1 on material-material edges, 0 on void-void edges, last column / row = the mask;
    (2) the logit field ln(F_max / (F_max - F)) / 5 clipped to [-1, 1] = (logit f - logit t) / 5 for the saturated
    sigmoid output. Offline stand-in for online.xs_exact (the float16 store floors part of the void-side
    boundary values: a lower bound of the online channels). Returns (n, 3, 101, 101) float16."""
    F = np.asarray(F, np.float32); M = np.asarray(M, bool)
    n = len(F)
    out = np.zeros((n, 3) + M.shape[1:], np.float32)
    for k, ax in enumerate((2, 1)):                                  # right edges (x), up edges (y)
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        ma, mb, pa, pb = M[tuple(a)], M[tuple(b)], F[tuple(a)], F[tuple(b)]
        cross = ma != mb
        pm = np.where(ma, pa, pb); pv = np.where(ma, pb, pa)
        am = np.abs(pm)
        av = np.where(pv >= 0.0, pv, np.abs(pv) + 4e-3)
        e = np.where(cross, am / (am + av + 1e-12), ma.astype(np.float32))
        full = np.zeros(M.shape, np.float32)
        full[tuple(a)] = e
        last = [slice(None)] * 3; last[ax] = slice(-1, None)
        full[tuple(last)] = M[tuple(last)]
        out[:, k] = full
    fmax = np.maximum(F.reshape(n, -1).max(1), 1e-9)[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.log(fmax / np.maximum(fmax - F, 1e-9)) / 5.0
    out[:, 2] = np.clip(np.nan_to_num(z, nan=1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    return out.astype(np.float16)


def ensure_xs(D):
    """Fill D['chans']['xs'] from the stored field and the mask-sign of the SDF when a dataset lacks the channels."""
    if D["chans"].get("xs") is None:
        t0 = time.time()
        D["chans"]["xs"] = xs_degraded_batch(D["chans"]["field"][:, 0], D["chans"]["sdf"][:, 0] < 0)
        print(f"    xs channels (degraded, from the stored field) for {D['n']} rows in {time.time() - t0:.0f}s", flush=True)
    return D


# ----------------------------------------------------------------- structural neighbourhoods (exact chamfer)
def chamfer_tensors(masks, device):
    """masks (n,101,201) -> boundary indicator Bt (n,HW) f16, boundary distance Dt (n,HW) f16, #boundary px nb (n,)."""
    B, Dd = E2.boundary_and_edt(masks, 1)
    Bt = torch.from_numpy(B).to(device=device, dtype=torch.float16)
    Dt = torch.from_numpy(Dd).to(device=device, dtype=torch.float16)
    nb = Bt.float().sum(1)
    return Bt, Dt, nb


def chamfer_batch(Bt, Dt, nb, idx):
    """exact symmetric chamfer (pixels) between the designs idx, same formula as descriptor_metrics.chamfer_matrix."""
    b = Bt[idx].float(); d = Dt[idx].float()
    M = (b @ d.t()) / nb[idx, None].clamp(min=1.0)
    C = 0.5 * (M + M.t())
    C.fill_diagonal_(0.0)
    return C


def knn_graph(Bt, Dt, nb, rows, k, chunk=1024):
    """k chamfer-nearest neighbours among `rows` (indices into Bt). Returns (idx (m,k) into rows, dist (m,k))."""
    r = torch.as_tensor(rows, device=Bt.device)
    m = len(r)
    Dr = Dt[r].float()
    M = torch.empty(m, m, device=Bt.device)
    for i in range(0, m, chunk):
        ri = r[i:i + chunk]
        M[i:i + chunk] = (Bt[ri].float() @ Dr.t()) / nb[ri, None].clamp(min=1.0)
    del Dr
    Mt = M.t().contiguous()
    M.add_(Mt); del Mt
    M.mul_(0.5)
    M.fill_diagonal_(float("inf"))
    d, j = M.topk(min(k, m - 1), dim=1, largest=False)
    del M
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return j.cpu().numpy(), d.cpu().numpy()


def jaccard_knn(masks, rows, k, device, chunk=512):
    """k Jaccard-nearest neighbours (right half masks) among `rows`. Returns idx (m,k) into rows and the similarities.
    Top-k per chunk (memory chunk x m, never m x m); half precision on the GPU, single precision on the CPU (the online
    geometry-stream daemon computes this graph over its ~26 k training rows every run)."""
    r = np.asarray(rows)
    dev = torch.device(device)
    dt = torch.float16 if dev.type == "cuda" else torch.float32
    A = torch.from_numpy(np.stack([np.asarray(masks[i])[:, 100:].reshape(-1) for i in r]).astype(np.uint8)).to(dev, dt)
    area = A.float().sum(1)
    m = len(r)
    kk = max(0, min(k, m - 1))
    j = torch.empty(m, kk, dtype=torch.long, device=dev)
    sim = torch.empty(m, kk, device=dev)
    for i in range(0, m, chunk):
        inter = (A[i:i + chunk] @ A.t()).float()
        S = inter / (area[i:i + chunk, None] + area[None, :] - inter).clamp(min=1.0)
        ar = torch.arange(S.shape[0], device=dev)
        S[ar, ar + i] = -1.0                                   # a design is not its own neighbour
        sim[i:i + chunk], j[i:i + chunk] = S.topk(kk, dim=1, largest=True)
        del inter, S
    del A
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return j.cpu().numpy(), sim.cpu().numpy()


def tsne_P(C, perplexity, iters=40):
    """symmetric t-SNE affinities from a (B,B) distance matrix; per-row precision by bisection to the perplexity."""
    B = C.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=C.device)
    d2 = C.float() ** 2
    d2 = d2 / d2.masked_fill(eye, float("nan")).nanmedian(dim=1, keepdim=True)[0].clamp(min=1e-6)
    target = math.log(max(perplexity, 1.01))
    beta = torch.ones(B, 1, device=C.device)
    lo = torch.zeros(B, 1, device=C.device); hi = torch.full((B, 1), float("inf"), device=C.device)
    P = None
    for _ in range(iters):
        Pu = torch.exp(-d2 * beta).masked_fill(eye, 0.0)
        P = Pu / Pu.sum(1, keepdim=True).clamp(min=1e-12)
        H = -(P * torch.log(P.clamp(min=1e-12))).sum(1, keepdim=True)
        too_wide = H > target                       # entropy too high -> narrower kernel (larger beta)
        lo = torch.where(too_wide, beta, lo); hi = torch.where(too_wide, hi, beta)
        beta = torch.where(torch.isinf(hi), lo * 2.0, 0.5 * (lo + hi))
        beta = torch.where(beta <= 0, torch.full_like(beta, 1e-3), beta)
    P = (P + P.t()) / (2.0 * B)
    return P


def tsne_loss(z, P, log_s):
    B = z.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    d2 = (torch.cdist(z, z) ** 2) * torch.exp(2.0 * log_s)
    Qu = (1.0 / (1.0 + d2)).masked_fill(eye, 0.0)
    Q = Qu / Qu.sum().clamp(min=1e-12)
    return (P * (torch.log(P.clamp(min=1e-12)) - torch.log(Q.clamp(min=1e-12)))).sum()


def compose_batch(rng, tr, knn_local, nb, bs):
    """G batch: random rows, or anchors + their nb chamfer neighbours (knn_local: (len(tr), k) indices into tr)."""
    if nb <= 0 or knn_local is None:
        return tr[rng.choice(len(tr), min(bs, len(tr)), replace=False)]
    na = max(1, bs // (nb + 1))
    a = rng.choice(len(tr), min(na, len(tr)), replace=False)
    rows = np.unique(np.concatenate([a] + [knn_local[a, j] for j in range(min(nb, knn_local.shape[1]))]))
    return tr[rows]


# ----------------------------------------------------------------- model
class Stream(nn.Module):
    """stem (stride 2) -> stages with stride-2 downs, the trunk of cnn.Net; returns all stage maps."""

    def __init__(self, in_ch, widths=(24, 48, 96), blocks=(1, 1, 1)):
        super().__init__()
        net = A.Net(in_ch, 0, arch="cnn", widths=widths, blocks=blocks, hyper=False, head_hidden=8, phys_head=False)
        self.stem, self.stages, self.downs = net.stem, net.stages, net.downs
        self.widths = tuple(widths)

    def forward(self, x, fuse=None, extra=None):
        h = self.stem(x)
        maps = []
        for i, st in enumerate(self.stages):
            h = st(h)
            if fuse is not None and extra is not None:
                h = fuse[i](torch.cat([h, extra[i]], 1))
            maps.append(h)
            if i + 1 < len(self.stages):
                h = self.downs[i](h)
        return maps


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(inplace=True), nn.Linear(h, o))


class NormalCDF(nn.Module):
    def forward(self, x):
        return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


class UniNet(nn.Module):
    def __init__(self, n_aux=4, d_field=51 * 101, widths=(24, 48, 96), blocks=(1, 1, 1), lat_pool=8, lat_hidden=256,
                 dec_h=512, geo=True, phys=True, fuse=False, het=False, di=False, lvl=False, zn=0.025, n_geo=2, n_phys=5,
                 p_widths=None, dual=False, phi=False, xs=False):
        super().__init__()
        self.widths = tuple(widths)
        pw = tuple(p_widths) if p_widths else tuple(widths)
        self.p_widths = pw
        self.zn = float(zn)
        self.lvl = bool(lvl)
        self.dual = bool(dual)
        if dual:
            n_phys += 3
        self.xs = bool(xs)                       # saturation-aware level-set channels (crossing fractions + logit field)
        if xs:
            n_phys += 3
        self.G = Stream(n_geo, widths, blocks) if geo else None
        if geo:
            self.lpool = nn.AdaptiveAvgPool2d(lat_pool)
            self.lat = nn.Sequential(nn.Linear(widths[-1] * lat_pool * lat_pool, lat_hidden), nn.ReLU(inplace=True),
                                     nn.Linear(lat_hidden, 2), nn.BatchNorm1d(2), NormalCDF() if phi else nn.Sigmoid())
            self.dec = nn.Sequential(nn.Linear(2, dec_h // 4), nn.ReLU(), nn.Linear(dec_h // 4, dec_h), nn.ReLU(),
                                     nn.Linear(dec_h, d_field))
            self.log_s = nn.Parameter(torch.tensor(math.log(10.0)))        # t-SNE kernel scale on [0,1]^2
            self.tp_head = None
        self.P = Stream(n_phys + (1 if lvl else 0), pw, blocks) if phys else None
        self.fuse = None
        if phys and fuse:
            self.fuse = nn.ModuleList([nn.Sequential(nn.Conv2d(wp + wg, wp, 1, bias=False), nn.BatchNorm2d(wp), nn.ReLU(inplace=True))
                                       for wp, wg in zip(pw, widths)])
        if phys:
            feat = pw[-1] * 5 + n_aux + (2 if lvl else 0)       # + level one-hot in the head input
            self.head = _mlp(feat, 96, 2)
            self.phys_head = _mlp(feat, 96, 2)
            self.het_head = _mlp(feat, 96, 2) if het else None
            self.di = nn.Conv2d(pw[0] + pw[-1], 2, 1) if di else None

    # -- geometry stream: maps, code, reconstruction
    def geo_forward(self, xg):
        maps = self.G(xg)
        z = self.lat(self.lpool(maps[-1]).flatten(1))
        zj = z + torch.randn_like(z) * self.zn if (self.training and self.zn > 0) else z
        return maps, z, self.dec(zj)

    @torch.no_grad()
    def encode(self, xg16, bs=512):
        self.eval()
        out = []
        for i in range(0, len(xg16), bs):
            out.append(self.geo_forward(xg16[i:i + bs].float())[1])
        return torch.cat(out).cpu().numpy()

    # -- physics stream: residual, physics-head, Laplace scale
    def phys_forward(self, xp, aux, gmaps=None, wmaps=None):
        maps = self.P(xp, self.fuse, None if gmaps is None else [m.detach() for m in gmaps])
        g = torch.cat([A._pool(maps[-1]), aux], 1)
        self._g = g
        out = self.head(g)
        ph = self.phys_head(g)
        # scale head on DETACHED features: the point prediction is bit-identical with and without it
        b = F.softplus(self.het_head(g.detach())) + 1e-3 if self.het_head is not None else None
        if self.di is not None and wmaps is not None:
            ctx = F.interpolate(maps[-1], size=maps[0].shape[-2:], mode="bilinear", align_corners=False)
            r = self.di(torch.cat([maps[0], ctx], 1))                    # (B,2,51,51) per-pixel residual
            out = out + (r * wmaps).sum((-2, -1))                        # physics-weighted integral
        return out, ph, b


# ----------------------------------------------------------------- tensors on the device
class Tensors:
    def __init__(self, D, device, need_chamfer, extra=None):
        dev = torch.device(device)
        f16 = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev, torch.float16)     # noqa: E731
        c = D["chans"]
        self.sdf, self.sdf50, self.field = f16(c["sdf"]), f16(c["sdf50"]), f16(c["field"])
        self.ch = f16(c["nat2"])
        self.chf = f16(c["natf"]) if c.get("natf") is not None else None
        self.xs = f16(c["xs"]) if c.get("xs") is not None else None
        self.Fv = torch.from_numpy(D["Fv"]).to(dev)
        self.fine_ok = torch.from_numpy(D["fine_ok"]).to(dev)
        self.n0 = D["n"]; self.dev = dev
        masks = D["masks"]
        self.n_extra = 0
        if extra is not None:                          # unlabelled designs for the geometry stream only (rows >= n0)
            self.sdf = torch.cat([self.sdf, f16(extra["sdf"])]); self.sdf50 = torch.cat([self.sdf50, f16(extra["sdf50"])])
            self.Fv = torch.cat([self.Fv, torch.from_numpy(extra["Fv"]).to(dev)])
            masks = np.concatenate([masks, extra["masks"]])
            self.n_extra = len(extra["Fv"])
        self.n = self.n0 + self.n_extra
        self.masks = masks                               # (n, 101, 201) bool: half-mask Jaccard neighbours (token sj)
        self.Bt = self.Dt = self.nb = None
        if need_chamfer:
            t0 = time.time()
            self.Bt, self.Dt, self.nb = chamfer_tensors(masks, dev)
            print(f"    chamfer tensors for {self.n} designs in {time.time() - t0:.0f}s", flush=True)

    def xg_all(self):
        return torch.cat([self.sdf, self.sdf50], 1)

    def xg(self, idx):
        return torch.cat([self.sdf[idx], self.sdf50[idx]], 1).float()

    def xp(self, rows, lv, lvl_channel, dual=False, xs=False):
        ch = self.ch[rows]
        if self.chf is not None and bool((lv > 0).any()):
            ch = torch.where(lv[:, None, None, None] > 0, self.chf[rows], ch)
        up = F.interpolate(ch.float(), size=(HY, HXH), mode="bilinear", align_corners=False)
        parts = [self.sdf[rows].float(), self.field[rows].float(), up]
        if dual:                                       # the other level's fields: coarse fields for fine samples, zero otherwise
            other = torch.where(lv[:, None, None, None] > 0, self.ch[rows], torch.zeros_like(ch))
            parts.append(F.interpolate(other.float(), size=(HY, HXH), mode="bilinear", align_corners=False))
        if xs:
            if self.xs is None:
                raise ValueError("config asks for the xs channels but the dataset has none (ensure_xs)")
            parts.append(self.xs[rows].float())
        if lvl_channel:
            parts.append((lv.float() * 2.0 - 1.0)[:, None, None, None].expand(-1, 1, HY, HXH))
        x = torch.cat(parts, 1)
        # physics weights for the dense head: compliance density (channel 1, log10/3) and temperature (channel 0)
        wc = torch.pow(10.0, 3.0 * ch[:, 1].float()); wt = ch[:, 0].float().clamp(min=0.0)
        w = torch.stack([wc / wc.sum((-2, -1), keepdim=True).clamp(min=1e-12),
                         wt / wt.sum((-2, -1), keepdim=True).clamp(min=1e-12)], 1)
        return x, w


# ----------------------------------------------------------------- training
def _sd(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_geo(model, T, D, sp, w, seed, a, anchor=None, init_state=None):
    """phase 1: geometry stream by descriptor losses only. anchor = (mask over rows, Z_old (n,2), weight)."""
    dev = T.dev
    tr, va = np.asarray(sp["train"]), np.asarray(sp["val"])
    if T.n_extra > 0:
        tr = np.concatenate([tr, T.n0 + np.arange(T.n_extra)])
    rng = np.random.RandomState(seed)
    g = torch.Generator(device="cpu").manual_seed(seed)
    knn_local = None
    if (w["ne"] > 0 and w["nb"] > 0) or w["sn"] > 0:
        cache = os.path.join(a.out, f"knn_{hashlib.blake2b(np.ascontiguousarray(tr).tobytes(), digest_size=8).hexdigest()}.npz")
        if os.path.exists(cache):
            knn_local = np.load(cache)["idx"]
        else:
            t0 = time.time()
            knn_local, _ = knn_graph(T.Bt, T.Dt, T.nb, tr, max(w["nb"], w["k"], 15))
            np.savez(cache, idx=knn_local)
            print(f"    chamfer kNN graph on {len(tr)} training rows in {time.time() - t0:.0f}s", flush=True)
    labels = None
    if w["tp"] > 0:                                   # topology labels of the training designs (rare classes -> ignore)
        lab_all = E2.merge_rare(np.array([E2.topology_label_v2(m) for m in D["masks"]]), 20)
        lab_all = np.concatenate([lab_all, np.full(T.n_extra, -1)])
        lab_tr = lab_all[tr]
        classes = np.unique(lab_tr[lab_tr >= 0])
        remap = {c: i for i, c in enumerate(classes)}
        lab_all = np.array([remap.get(v, -1) for v in lab_all])
        labels = torch.from_numpy(lab_all).to(dev)
        if model.tp_head is None:
            model.tp_head = nn.Sequential(nn.Linear(2, 64), nn.ReLU(inplace=True), nn.Linear(64, len(classes))).to(dev)
        print(f"    topology head: {len(classes)} classes on {int((lab_tr >= 0).sum())} labelled training designs", flush=True)
    nbr = None
    if w["sn"] > 0:                                    # global row -> its k chamfer neighbours (global rows), training rows only
        kk = min(w["k"], knn_local.shape[1])
        nbr = torch.full((T.n, kk), -1, dtype=torch.long, device=dev)
        nbr[torch.as_tensor(tr, device=dev)] = torch.as_tensor(tr[knn_local[:, :kk]], device=dev)
    nbr_j = None
    if w["sj"] > 0:                                    # global row -> its k JACCARD-nearest masks (training rows incl. extra masks)
        use_cache = bool(getattr(a, "jknn_cache", True))   # online (daemon): the rows change every run, no cache files
        cache = os.path.join(a.out, f"jknn_{hashlib.blake2b(np.ascontiguousarray(tr).tobytes(), digest_size=8).hexdigest()}.npz")
        if use_cache and os.path.exists(cache):
            jk = np.load(cache)["idx"]
        else:
            t0 = time.time()
            jk, _ = jaccard_knn(T.masks, tr, max(w["k"], 15), dev)
            if use_cache:
                np.savez(cache, idx=jk)
            print(f"    Jaccard kNN graph on {len(tr)} training rows in {time.time() - t0:.0f}s", flush=True)
        kk = min(w["k"], jk.shape[1])
        nbr_j = torch.full((T.n, kk), -1, dtype=torch.long, device=dev)
        nbr_j[torch.as_tensor(tr, device=dev)] = torch.as_tensor(tr[jk[:, :kk]], device=dev)
    params = list(model.G.parameters()) + list(model.lat.parameters()) + list(model.dec.parameters()) + [model.log_s]
    if model.tp_head is not None:
        params += list(model.tp_head.parameters())
    if init_state is not None:
        model.load_state_dict(init_state, strict=False)
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    bs = w["bs"]
    steps = max(w["ep"] * max(1, len(tr) // bs), 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.25)
    anc_m = anc_z = None
    if anchor is not None:
        anc_m = torch.from_numpy(np.asarray(anchor[0], bool)).to(dev)
        anc_z = torch.from_numpy(np.asarray(anchor[1], np.float32)).to(dev)
    va_batches = [va[i:i + bs] for i in range(0, len(va), bs) if len(va[i:i + bs]) >= 8]

    def loss_of(idx, z, rec, with_anchor=True):
        idx_t = torch.as_tensor(idx, device=dev)
        loss = z.new_zeros(())
        if w["rw"] > 0:
            loss = loss + w["rw"] * F.mse_loss(rec, T.Fv[idx_t])
        if w["ne"] > 0:
            with torch.no_grad():
                P = tsne_P(chamfer_batch(T.Bt, T.Dt, T.nb, idx_t), w["pp"])
            loss = loss + w["ne"] * tsne_loss(z, P, model.log_s)
        if w["sn"] > 0 and nbr is not None:
            B = len(idx_t)
            eye = torch.eye(B, dtype=torch.bool, device=dev)
            q = (1.0 / (1.0 + (torch.cdist(z, z) ** 2) * torch.exp(2.0 * model.log_s))).masked_fill(eye, 0.0)
            isn = (nbr[idx_t][:, :, None] == idx_t[None, None, :]).any(1)   # (B,B): j is among i's k chamfer neighbours
            has = isn.any(1)
            if has.any():
                num = (q * isn.float()).sum(1); den = q.sum(1).clamp(min=1e-12)
                loss = loss + w["sn"] * (-(torch.log((num / den).clamp(min=1e-12))[has])).mean()
        if w["sj"] > 0 and nbr_j is not None:
            B = len(idx_t)
            eye = torch.eye(B, dtype=torch.bool, device=dev)
            q = (1.0 / (1.0 + (torch.cdist(z, z) ** 2) * torch.exp(2.0 * model.log_s))).masked_fill(eye, 0.0)
            isn = (nbr_j[idx_t][:, :, None] == idx_t[None, None, :]).any(1)
            has = isn.any(1)
            if has.any():
                num = (q * isn.float()).sum(1); den = q.sum(1).clamp(min=1e-12)
                loss = loss + w["sj"] * (-(torch.log((num / den).clamp(min=1e-12))[has])).mean()
        if w["sw"] > 0 and z.shape[0] >= 8:
            l_sw, _ = BM.latent_losses(z, None, None, model.log_s, dict(sw=w["sw"]))
            loss = loss + l_sw
        if w["tp"] > 0 and labels is not None:
            lb = labels[idx_t]
            if (lb >= 0).any():
                loss = loss + w["tp"] * F.cross_entropy(model.tp_head(z), lb, ignore_index=-1)
        if with_anchor and anc_m is not None:
            m = anc_m[idx_t]
            if m.any():
                loss = loss + anchor[2] * (((z - anc_z[idx_t]) ** 2).sum(1) * m).sum() / m.sum()
        return loss

    best, best_state, bad, ep1 = np.inf, None, 0, 0
    for ep in range(w["ep"]):
        ep1 = ep + 1
        model.train()
        nsteps = max(1, len(tr) // bs)
        for _ in range(nsteps):
            idx = compose_batch(rng, tr, knn_local, w["nb"], bs)
            if len(idx) < 8:
                continue
            opt.zero_grad(set_to_none=True)
            _, z, rec = model.geo_forward(T.xg(torch.as_tensor(idx, device=dev)))
            loss = loss_of(idx, z, rec)
            loss.backward(); opt.step()
            try:
                sched.step()
            except ValueError:
                pass
        model.eval()
        with torch.no_grad():
            vm = 0.0; cnt = 0
            for idx in va_batches:
                _, z, rec = model.geo_forward(T.xg(torch.as_tensor(idx, device=dev)))
                vm += float(loss_of(idx, z, rec, with_anchor=False)) * len(idx); cnt += len(idx)
            vm /= max(cnt, 1)
        if vm < best - 1e-5:
            best, bad, best_state = vm, 0, _sd(model)
        else:
            bad += 1
            if bad >= 25 and ep >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(epochs_geo=ep1, val_geo=float(best), scale=float(torch.exp(model.log_s.detach())))


def phys_samples(D, rows, w):
    """(row, level) samples for the physics stream: coarse rows [+ fine rows when lvl] or fine rows only (fonly)."""
    rows = np.asarray(rows)
    fine = rows[D["fine_ok"][rows]]
    if w["fonly"]:
        return np.stack([fine, np.ones(len(fine), int)], 1)
    s = [np.stack([rows, np.zeros(len(rows), int)], 1)]
    if w["lvl"] and len(fine):
        s.append(np.stack([fine, np.ones(len(fine), int)], 1))
    return np.concatenate(s)


def train_phys(model, T, D, sp, w, seed, a, init_state=None):
    """phase 2: physics stream with G frozen. L1 on the standardised residual (Laplace NLL with het) + physics head."""
    dev = T.dev
    tr_s, va_s = phys_samples(D, sp["train"], w), phys_samples(D, sp["val"], w)
    if len(tr_s) < 16 or len(va_s) < 8:
        raise ValueError(f"physics samples: train {len(tr_s)} val {len(va_s)}")
    Y, Yb, Yf = D["Y"], D["Yb"], D["Yf"]
    tgt_c = Y - Yb
    tgt_f = np.where(np.isfinite(Yf), Y - Yf, 0.0)
    ptgt = Yf - Yb                                          # physics head: h=0.01 pixel - h=0.02 pixel
    pok = np.isfinite(ptgt).all(1)
    aux_c, aux_f = D["aux"]["nat2"], D["aux"].get("natf", D["aux"]["nat2"])
    tr_rows, tr_lv = tr_s[:, 0], tr_s[:, 1]
    A_tr = np.where(tr_lv[:, None] > 0, aux_f[tr_rows], aux_c[tr_rows])
    T_tr = np.where(tr_lv[:, None] > 0, tgt_f[tr_rows], tgt_c[tr_rows])
    xstd = S.Standardizer().fit(A_tr)
    ystd = S.Standardizer().fit(tgt_c[tr_rows[tr_lv == 0]]) if (tr_lv == 0).any() else S.Standardizer().fit(T_tr)
    ystd_f = S.Standardizer().fit(tgt_f[tr_rows[tr_lv == 1]]) if (tr_lv == 1).sum() >= 16 else ystd   # per level
    pstd = S.Standardizer().fit(ptgt[sp["train"]][pok[sp["train"]]]) if pok[sp["train"]].sum() >= 16 else ystd
    f32 = lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(dev)    # noqa: E731
    Ac, Af = f32(xstd(aux_c)), f32(xstd(aux_f))
    if model.lvl:                                            # level one-hot appended to the scalars
        Ac = torch.cat([Ac, torch.tensor([[1.0, 0.0]], device=dev).expand(len(Ac), -1)], 1)
        Af = torch.cat([Af, torch.tensor([[0.0, 1.0]], device=dev).expand(len(Af), -1)], 1)
    Tc, Tf = f32(ystd(tgt_c)), f32(ystd_f(tgt_f))
    Pn = f32(np.nan_to_num(pstd(np.where(pok[:, None], ptgt, 0.0))))
    pm = f32(pok.astype(np.float32))
    if init_state is not None:
        model.load_state_dict(init_state)
    params = list(model.P.parameters()) + list(model.head.parameters()) + list(model.phys_head.parameters())
    if model.fuse is not None:
        params += list(model.fuse.parameters())
    if model.het_head is not None:
        params += list(model.het_head.parameters())
    if model.di is not None:
        params += list(model.di.parameters())
    opt = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)
    bs = w["bs"]
    steps = max(w["ep"] * max(1, len(tr_s) // bs), 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=0.25)
    g = torch.Generator(device="cpu").manual_seed(seed)
    tr_t = torch.from_numpy(tr_s).to(dev); va_t = torch.from_numpy(va_s).to(dev)

    def fwd(samp, train):
        rows, lv = samp[:, 0], samp[:, 1]
        x, wm = T.xp(rows, lv, model.lvl, model.dual, getattr(model, "xs", False))
        gm = None
        if model.fuse is not None:
            with torch.no_grad():
                gm = model.G(T.xg(rows))
        aux = torch.where(lv[:, None] > 0, Af[rows], Ac[rows])
        tg = torch.where(lv[:, None] > 0, Tf[rows], Tc[rows])
        out, ph, b = model.phys_forward(x, aux, gm, wm if model.di is not None else None)
        return out, ph, b, tg, rows, lv

    def loss_of(out, ph, b, tg, rows, lv):
        l = (out - tg).abs().mean()
        if b is not None:                                    # Laplace NLL on the detached error: calibrates b only
            l = l + ((out.detach() - tg).abs() / b + torch.log(b)).mean()
        if w["ph"] > 0:
            mp = pm[rows] * (lv == 0).float()
            l = l + w["ph"] * ((ph - Pn[rows]).abs().mean(1) * mp).sum() / mp.sum().clamp(min=1.0)
        return l

    best, best_state, bad, ep1 = np.inf, None, 0, 0
    if model.G is not None:
        model.G.eval()
    pkeys = [k for k in model.state_dict() if k.split(".")[0] in ("P", "fuse", "head", "phys_head", "het_head", "di")]
    ema = ({k: v.detach().clone().float() for k, v in model.state_dict().items() if k in pkeys and v.dtype.is_floating_point}
           if w["ema"] > 0 else None)
    for ep in range(w["ep"]):
        ep1 = ep + 1
        model.train()
        if model.G is not None:                      # the geometry stream is frozen here: its BatchNorm must not drift
            model.G.eval(); model.lat.eval()
        if model.G is not None:
            model.G.eval(); model.lat.eval()          # frozen: keep its BatchNorm statistics
        perm = tr_t[torch.randperm(len(tr_t), generator=g).to(dev)]
        for i in range(0, len(perm), bs):
            samp = perm[i:i + bs]
            if len(samp) < 8:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_of(*fwd(samp, True))
            loss.backward(); opt.step()
            try:
                sched.step()
            except ValueError:
                pass
            if ema is not None:
                with torch.no_grad():
                    sd = model.state_dict()
                    for k in ema:
                        ema[k].mul_(w["ema"]).add_(sd[k].float(), alpha=1.0 - w["ema"])
        raw_state = None
        if ema is not None:                            # validate (and keep) the averaged weights
            raw_state = _sd(model)
            sd = model.state_dict()
            for k in ema:
                sd[k].copy_(ema[k].to(sd[k].dtype))
        model.eval()
        with torch.no_grad():
            err = 0.0; cnt = 0
            for i in range(0, len(va_t), 512):
                samp = va_t[i:i + 512]
                out, ph, b, tg, rows, lv = fwd(samp, False)
                err += float((out - tg).abs().sum()); cnt += len(samp) * 2
            vm = err / max(cnt, 1)
        cand_state = _sd(model)
        if raw_state is not None:
            model.load_state_dict(raw_state)
        if vm < best - 1e-4:
            best, bad, best_state = vm, 0, cand_state
        else:
            bad += 1
            if bad >= 25 and ep >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if w["bnr"]:                                             # one exact pass: BatchNorm statistics of P on its training rows
        bns = [m for n_, m in model.named_modules() if isinstance(m, nn.BatchNorm2d) and n_.split(".")[0] in ("P", "fuse")]
        for m in bns:
            m.reset_running_stats(); m.momentum = None; m.train()
        with torch.no_grad():
            for i in range(0, len(tr_t), 512):
                fwd(tr_t[i:i + 512], False)
        for m in bns:
            m.momentum = 0.1; m.eval()
        model.eval()
    return dict(epochs_phys=ep1, val_phys=float(best), xstd=xstd, ystd=ystd, ystd_f=ystd_f, Ac=Ac, Af=Af,
                n_phys_train=int(len(tr_s)))


@torch.no_grad()
def predict_phys(model, T, st, rows, lv, bs=256, feats=False):
    dev = T.dev
    rows = torch.as_tensor(np.asarray(rows), device=dev); lv = torch.as_tensor(np.asarray(lv), device=dev)
    outs, bs_, fs = [], [], []
    for i in range(0, len(rows), bs):
        r, l = rows[i:i + bs], lv[i:i + bs]
        x, wm = T.xp(r, l, model.lvl, model.dual, getattr(model, "xs", False))
        gm = model.G(T.xg(r)) if model.fuse is not None else None
        aux = torch.where(l[:, None] > 0, st["Af"][r], st["Ac"][r])
        out, ph, b = model.phys_forward(x, aux, gm, wm if model.di is not None else None)
        outs.append(out); bs_.append(b if b is not None else torch.zeros_like(out))
        if feats:
            fs.append(model._g.detach())
    z = torch.cat(outs).cpu().numpy()
    if feats:
        return z, torch.cat(bs_).cpu().numpy(), torch.cat(fs)
    return z, torch.cat(bs_).cpu().numpy()


def recalibrate_bn(model, T, rows, stream="G", bs=512):
    """one exact pass (momentum None) over `rows` to set the BatchNorm running statistics of one stream. Short warm
    retrains leave the running variance of the pre-sigmoid BatchNorm1d stale (initialised at 1), which compresses the
    codes at inference (z_std 0.06 in the online smoke); the exact pass makes the snapshot a fixed, well-scaled map."""
    tops = ("G", "lat", "dec") if stream == "G" else ("P", "fuse", "head", "phys_head", "het_head", "di")
    bns = [m for n_, m in model.named_modules() if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)) and n_.split(".")[0] in tops]
    if not bns:
        return 0
    for m in bns:
        m.reset_running_stats(); m.momentum = None; m.train()
    rows = torch.as_tensor(np.asarray(rows), device=T.dev)
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            r = rows[i:i + bs]
            if len(r) < 2:
                continue
            if stream == "G":
                model.geo_forward(T.xg(r))
    for m in bns:
        m.momentum = 0.1; m.eval()
    model.eval()
    return len(bns)
