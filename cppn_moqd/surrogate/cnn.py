"""Building blocks of the residual CNN of the surrogate (residual, squeeze-and-excitation and ConvNeXt blocks) and its training loop."""
from __future__ import annotations


import numpy as np


# ----------------------------------------------------------------- model
import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f1 = nn.Linear(c, max(c // r, 4)); self.f2 = nn.Linear(max(c // r, 4), c)

    def forward(self, x):
        s = x.mean((-2, -1))
        s = torch.sigmoid(self.f2(F.relu(self.f1(s))))
        return x * s[:, :, None, None]


class ResBlock(nn.Module):
    def __init__(self, c, se=False):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False); self.b2 = nn.BatchNorm2d(c)
        self.se = SE(c) if se else nn.Identity()

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)), inplace=True)
        h = self.se(self.b2(self.c2(h)))
        return F.relu(x + h, inplace=True)


class ConvNeXtBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 7, padding=3, groups=c)
        self.norm = nn.GroupNorm(1, c)
        self.p1 = nn.Conv2d(c, 4 * c, 1); self.p2 = nn.Conv2d(4 * c, c, 1)
        self.gamma = nn.Parameter(1e-2 * torch.ones(c, 1, 1))

    def forward(self, x):
        h = self.p2(F.gelu(self.p1(self.norm(self.dw(x)))))
        return x + self.gamma * h


def _down(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


def _pool(h):
    """Global mean + 2×2 quadrant means (the boundary conditions sit at fixed positions; pure global pooling would lose 'where the material is')."""
    H, W = h.shape[-2], h.shape[-1]
    a, b = H // 2, W // 2
    q = [h[..., :a, :b], h[..., :a, b:], h[..., a:, :b], h[..., a:, b:]]
    return torch.cat([h.mean((-2, -1))] + [p.mean((-2, -1)) for p in q], 1)


class Net(nn.Module):
    """stem (stride 2) → 3-4 stages (several blocks per stage, stride-2 downsampling between stages) → pooling (+hyper: global mean of each stage) → main head (2) + physics head (2)."""

    def __init__(self, in_ch, n_aux, arch="cnn", widths=(16, 32, 64), blocks=(0, 1, 1), hyper=False,
                 head_hidden=96, phys_head=False, dropout=0.0):
        super().__init__()
        se = arch == "se"
        mk = (lambda c: ConvNeXtBlock(c)) if arch == "convnext" else (lambda c: ResBlock(c, se))
        self.stem = _down(in_ch, widths[0])
        stages, downs = [], []
        for i, w in enumerate(widths):
            stages.append(nn.Sequential(*[mk(w) for _ in range(blocks[i])]))
            if i + 1 < len(widths):
                downs.append(_down(w, widths[i + 1]))
        self.stages, self.downs = nn.ModuleList(stages), nn.ModuleList(downs)
        self.hyper = hyper
        feat = widths[-1] * 5 + (sum(widths[:-1]) if hyper else 0) + n_aux

        def head():
            return nn.Sequential(nn.Linear(feat, head_hidden), nn.ReLU(inplace=True),
                                 nn.Dropout(dropout) if dropout > 0 else nn.Identity(), nn.Linear(head_hidden, 2))
        self.head = head()
        self.phys = head() if phys_head else None

    def features(self, x, aux):
        h = self.stem(x)
        extra = []
        for i, st in enumerate(self.stages):
            h = st(h)
            if i + 1 < len(self.stages):
                if self.hyper:
                    extra.append(h.mean((-2, -1)))
                h = self.downs[i](h)
        return torch.cat([_pool(h)] + extra + [aux], 1)

    def forward(self, x, aux):
        g = self.features(x, aux)
        return self.head(g), (self.phys(g) if self.phys is not None else None)


def _fit(model, Xt, At, Tt, tmask, tr, va, cfg, epochs, patience, main_is_phys, physw, Pt, pm, verbose):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n = len(tr); bs = cfg["bs"]
    steps = max(epochs * max(1, n // bs), 8)          # ≥ 8: OneCycleLR has a zero pct denominator when total_steps < 4 (tiny smoke tests)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.25)
    best, best_state, bad, hist = np.inf, None, 0, []
    g = torch.Generator(device="cpu").manual_seed(int(cfg.get("_seed", 0)))
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(n, generator=g).to(tr.device)]
        tot, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            out, phys = model(Xt[idx], At[idx])
            if main_is_phys:
                m = pm[idx]
                loss = ((phys - Pt[idx]).abs().mean(1) * m).sum() / m.sum().clamp(min=1)
            else:
                m = tmask[idx]
                loss = ((out - Tt[idx]).abs().mean(1) * m).sum() / m.sum().clamp(min=1)
                if physw > 0 and phys is not None:
                    mp = pm[idx]
                    loss = loss + physw * ((phys - Pt[idx]).abs().mean(1) * mp).sum() / mp.sum().clamp(min=1)
            loss.backward(); opt.step()
            try:
                sched.step()
            except ValueError:
                pass
            tot += float(loss.detach()); nb += 1
        vm = _val(model, Xt, At, Pt if main_is_phys else Tt, va, main_is_phys)
        hist.append((ep, tot / max(nb, 1), *vm.tolist()))
        s = float(vm.mean())
        if s < best - 1e-4:
            best, bad = s, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and ep >= 10:
                break
        if verbose and ep % 20 == 0:
            print(f"    ep {ep:3d} train {tot / max(nb, 1):.4f} val {vm}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def _val(model, Xt, At, Tt, idx, use_phys):
    model.eval()
    err = torch.zeros(2, device=Xt.device); cnt = 0
    for i in range(0, len(idx), 512):
        b = idx[i:i + 512]
        out, phys = model(Xt[b], At[b])
        p = phys if use_phys else out
        err += (p - Tt[b]).abs().sum(0); cnt += len(b)
    return (err / max(cnt, 1)).cpu().numpy()
