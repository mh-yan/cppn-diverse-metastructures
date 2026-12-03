"""Descriptor network parts shared with shared_net.py: the convolutional decoder, the metric descriptor network, the hard Jaccard distance and the latent losses."""
from __future__ import annotations


import numpy as np

from cppn_moqd.surrogate import cnn as A
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- models
def _to_groupnorm(mod, groups=8):
    """Replace every BatchNorm2d in the module with GroupNorm (falls back to a single LayerNorm-like group when there are too few channels)."""
    for name, m in list(mod.named_children()):
        if isinstance(m, nn.BatchNorm2d):
            c = m.num_features
            setattr(mod, name, nn.GroupNorm(min(groups, c) if c % min(groups, c) == 0 else 1, c))
        else:
            _to_groupnorm(m, groups)


class ConvDecoder(nn.Module):
    """2D code → small feature map → three upsampling convolutions → target field (flattened). A fully connected decoder has to learn a set of global basis functions from scratch;
    a convolutional decoder brings translation and locality priors, reconstructs more accurately through the same 2D bottleneck, and so forces the code to be more informative."""

    def __init__(self, out_hw=(51, 101), ch=64, latent=2):
        super().__init__()
        self.out_hw, self.ch = out_hw, ch
        self.fc = nn.Linear(latent, ch * 4 * 7)
        def up(ci, co):
            return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                 nn.Conv2d(ci, co, 3, padding=1), nn.ReLU(inplace=True))
        self.body = nn.Sequential(up(ch, ch), up(ch, ch // 2), up(ch // 2, ch // 4))
        self.out = nn.Conv2d(ch // 4, 1, 3, padding=1)

    def forward(self, z):
        h = self.fc(z).view(-1, self.ch, 4, 7)
        h = self.body(h)
        h = F.interpolate(h, size=self.out_hw, mode="bilinear", align_corners=False)
        return self.out(h).flatten(1)


class MetricBDNet(nn.Module):
    def __init__(self, in_ch, n_aux, d_field, widths=(24, 48, 96), blocks=(1, 1, 1), lat_pool=4, lat_hidden=256,
                 detach=False, recon=False, learn_scale=True, scale0=2.0, multiscale=False,
                 skip=False, field_in=0, gn=False, stage=2, cred=0, hw=13, fork=False, convdec=False,
                 dec_h=512, out_hw=(51, 101), vae=False, cond=False, pools=None, pre_bn=False,
                 fork_depth=1, fork_rev=False):
        super().__init__()
        self.net = A.Net(in_ch, n_aux, arch="cnn", widths=widths, blocks=blocks, hyper=False, head_hidden=96, phys_head=True)
        if gn:                                   # BatchNorm batch statistics get polluted by "mixed labeled/unlabeled batches + random channel zeroing"
            _to_groupnorm(self.net)
        self.lpool = nn.AdaptiveAvgPool2d(lat_pool)
        self.lpools = nn.ModuleList([nn.AdaptiveAvgPool2d(q) for q in pools]) if pools else None
        self.multiscale = multiscale
        self.skip = skip
        self.stage = int(stage)
        if pools:
            self.multiscale = multiscale = True
        base = sum(widths) if multiscale else widths[min(self.stage, len(widths) - 1)]
        # average pooling erases "where the members are"; with cred>0 a 1x1 convolution reduces the channels instead and keeps the full feature map resolution
        self.cred = int(cred)
        if pools:
            feat = sum(c * q * q for c, q in zip(widths, pools))
            self.creduce = None
        elif self.cred > 0:
            self.creduce = nn.Conv2d(base, self.cred, 1)
            feat = self.cred * hw * hw
        else:
            self.creduce = None
            feat = base * lat_pool * lat_pool
        if skip:                                 # geometry skip: the input SDF and implicit field are pooled and fed straight to the branch
            feat += 2 * lat_pool * lat_pool
        self.fork = bool(fork)
        self.fork_rev = bool(fork_rev)
        self.fork_depth = int(fork_depth) if self.fork else 0
        if self.fork:                            # share only the first stages; the last k stages (with the downsamplings between them) get a private copy
            import copy as _copy
            S_ = len(self.net.stages)
            if not self.fork_rev and not self.multiscale:
                # the stage the branch reads must be in the private path (otherwise the fork is pointless and the feature dimensions do not match)
                self.fork_depth = max(self.fork_depth, S_ - min(self.stage, S_ - 1))
            k_ = max(1, min(self.fork_depth, S_))
            self.fork_depth = k_
            b_ = S_ - k_
            self.priv_stages = nn.ModuleList([_copy.deepcopy(self.net.stages[j]) for j in range(b_, S_)])
            self.priv_downs = nn.ModuleList([_copy.deepcopy(self.net.downs[j]) for j in range(b_, S_ - 1)])
        self.field_emb = nn.Linear(d_field, field_in) if field_in > 0 else None
        if field_in > 0:
            feat += field_in
        self.vae = bool(vae)
        _head = [nn.Linear(feat, lat_hidden), nn.ReLU(inplace=True), nn.Linear(lat_hidden, 4 if self.vae else 2)]
        if pre_bn and not self.vae:             # normalize before the sigmoid: batch mean 0, variance 1, so the sigmoid does not saturate
            _head.append(nn.BatchNorm1d(2))
        _head.append(nn.Identity() if self.vae else nn.Sigmoid())
        self.lat = nn.Sequential(*_head)
        # conditional decoder: the decoder receives both the 2D code and the performance (from the coarse solution), so the 2D code only has to encode "structure the performance does not explain".
        self.cond = bool(cond)
        din = 2 + (2 if self.cond else 0)
        if not recon:
            self.dec = None
        elif convdec:
            self.dec = ConvDecoder(out_hw=out_hw, ch=64, latent=din)
        else:
            self.dec = nn.Sequential(nn.Linear(din, dec_h // 4), nn.ReLU(), nn.Linear(dec_h // 4, dec_h), nn.ReLU(),
                                     nn.Linear(dec_h, d_field))
        self.log_scale = nn.Parameter(torch.full((), float(np.log(scale0))), requires_grad=learn_scale)
        self.detach = detach

    def trunk(self, x):
        """Feature maps: the list of all stages with multiscale, otherwise the stage given by self.stage (0 = the high-resolution stage after the stem).
        With fork=True the last stage is computed twice: the surrogate uses the shared copy, the descriptor its own (self._lat_map)."""
        h = self.net.stem(x)
        maps = []
        self._lat_map = None
        self._sur_map = None
        S_ = len(self.net.stages)
        b_ = S_ - self.fork_depth if self.fork else S_
        hb = None
        for i, st in enumerate(self.net.stages):
            if self.fork and i == b_:
                hb = h                           # fork point: features before entering stage b_
            h = st(h)
            maps.append(h)
            if i + 1 < S_:
                h = self.net.downs[i](h)
        self._maps = maps
        self._priv_maps = []
        if self.fork:
            hp = hb
            for j, st in enumerate(self.priv_stages):
                hp = st(hp)
                self._priv_maps.append(hp)
                if j < len(self.priv_downs):
                    hp = self.priv_downs[j](hp)
            if self.fork_rev:
                self._sur_map = hp               # reversed: the surrogate reads the private path, the descriptor the shared last stage
            else:
                self._lat_map = hp               # forward: the descriptor reads the private path, the surrogate the shared last stage
        if self.multiscale:
            return maps
        if self.stage >= len(maps) - 1:
            return maps[-1]
        return maps                              # branch reads a shallow stage: return all, _final still gives the surrogate head the last stage

    def pooled(self, h, x=None, fv=None):
        if self.lpools is not None and isinstance(h, list):
            p = torch.cat([self.lpools[i](m).flatten(1) for i, m in enumerate(h)], 1)
            parts = [p]
            if self.skip and x is not None:
                parts.append(self.lpool(x[:, :2]).flatten(1))
            if self.field_emb is not None and fv is not None:
                parts.append(self.field_emb(fv))
            return torch.cat(parts, 1) if len(parts) > 1 else p
        if self.creduce is not None:
            m = torch.cat(h, 1) if isinstance(h, list) else h
            p = self.creduce(m).flatten(1)
        else:
            p = torch.cat([self.lpool(m).flatten(1) for m in h], 1) if isinstance(h, list) else self.lpool(h).flatten(1)
        parts = [p]
        if self.skip and x is not None:          # low-resolution skip connection of the raw geometry (SDF + implicit field)
            parts.append(self.lpool(x[:, :2]).flatten(1))
        if self.field_emb is not None and fv is not None:
            parts.append(self.field_emb(fv))
        return torch.cat(parts, 1) if len(parts) > 1 else p

    def _final(self, h):
        if getattr(self, "_sur_map", None) is not None:
            return self._sur_map
        return h[-1] if isinstance(h, list) else h

    def _for_latent(self, h):
        """Features the branch reads: all stages (multiscale) or the stage given by self.stage; with a forward fork, the stages from the fork point on are replaced by the matching private-path stages."""
        maps = getattr(self, "_maps", None)
        if maps is None:                         # compatibility: old rule when trunk() has not recorded the maps
            if isinstance(h, list) and not self.multiscale:
                return h[min(self.stage, len(h) - 1)]
            return h
        S_ = len(maps)
        if self.fork and not self.fork_rev and self._priv_maps:
            b_ = S_ - len(self._priv_maps)
            full = [maps[i] if i < b_ else self._priv_maps[i - b_] for i in range(S_)]
        else:
            full = maps
        if self.multiscale:
            return full
        return full[min(self.stage, S_ - 1)]

    def latent(self, x, bs=256, fv=None):
        """Behavior descriptor only (no scalar inputs): x (n, C, H, W) → (n, 2)."""
        import torch
        self.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(x), bs):
                xb = x[i:i + bs]
                out.append(self._squash(self._head(self.pooled(self._for_latent(self.trunk(xb)), xb,
                                                   None if fv is None else fv[i:i + bs])))[0])
        return torch.cat(out)

    def _head(self, f):
        """Latent head: stores the pre-sigmoid activation self._pre (for the moment constraint), returns the code after the sigmoid ((mu, logvar) in the variational case)."""
        if self.vae:
            q = self.lat(f)
            self._pre = q[:, :2]
            return q
        pre = self.lat[:-1](f)
        self._pre = pre
        return self.lat[-1](pre)

    def _squash(self, q):
        """Variational: q = (mu, logvar) → sample, then sigmoid; otherwise q is already in [0,1]^2. Returns (z, kl)."""
        if not self.vae:
            return q, None
        mu, lv = q[:, :2], q[:, 2:].clamp(-8, 8)
        u = mu + torch.randn_like(mu) * torch.exp(0.5 * lv) if self.training else mu
        kl = 0.5 * (mu ** 2 + lv.exp() - 1.0 - lv).sum(1).mean()
        return torch.sigmoid(u), kl

    def forward(self, x, aux, fv=None, yb=None):
        h = self.trunk(x)
        g = torch.cat([A._pool(self._final(h)), aux], 1)
        out = self.net.head(g)
        phys = self.net.phys(g) if self.net.phys is not None else None
        hl = self._for_latent(h)
        hd = ([m.detach() for m in hl] if isinstance(hl, list) else hl.detach()) if self.detach else hl
        z, self._kl = self._squash(self._head(self.pooled(hd, x, fv)))
        zj = z + torch.randn_like(z) * self.zn if (self.training and getattr(self, "zn", 0.0) > 0) else z
        din = torch.cat([zj, yb], 1) if (self.cond and yb is not None) else zj
        rec = self.dec(din) if self.dec is not None else None
        return out, phys, z, rec

    def bd_parameters(self):
        ps = list(self.lat.parameters()) + [self.log_scale]
        if getattr(self, "fork", False) and not getattr(self, "fork_rev", False):
            ps += list(self.priv_stages.parameters()) + list(self.priv_downs.parameters())
        if self.dec is not None:
            ps += list(self.dec.parameters())
        if self.field_emb is not None:
            ps += list(self.field_emb.parameters())
        return ps


# ----------------------------------------------------------------- losses
def hard_jaccard(mf):
    """mf (B, P) 0/1 float → (B, B) Jaccard distance."""
    inter = mf @ mf.t()
    area = mf.sum(1)
    return 1.0 - inter / (area[:, None] + area[None, :] - inter).clamp(min=1.0)


def latent_losses(z, dJ, yb, log_scale, w):
    """z (B,2) ∈ [0,1]^2; dJ (B,B) structural distance; yb (B,2) coarse-solution log10 C; w weight dict → (loss, per-term values)."""
    B = z.shape[0]
    loss = z.new_zeros(())
    parts = {}
    iu = torch.triu_indices(B, B, offset=1, device=z.device)
    if w.get("metric", 0) > 0:
        dz = torch.cdist(z, z) * torch.exp(log_scale)
        d = dJ[iu[0], iu[1]]
        e = (dz[iu[0], iu[1]] - d) ** 2
        wt = 1.0 / (d + w.get("eps", 0.1)) if w.get("sammon") else torch.ones_like(e)
        if w.get("near"):                                   # weight ×5 for the pairs of each sample with its 5 Jaccard nearest neighbors (consistency within a cell)
            k = min(5, B - 1)
            nn_idx = dJ.topk(k + 1, largest=False)[1][:, 1:]
            near = torch.zeros(B, B, dtype=torch.bool, device=z.device)
            near[torch.arange(B, device=z.device)[:, None], nn_idx] = True
            near = near | near.t()
            wt = wt * (1.0 + 4.0 * near[iu[0], iu[1]].float())
        l = (wt * e).sum() / wt.sum()
        loss = loss + w["metric"] * l; parts["metric"] = float(l.detach())
    if w.get("decor", 0) > 0:
        zc = z - z.mean(0, keepdim=True); yc = yb - yb.mean(0, keepdim=True)
        num = zc.t() @ yc
        den = torch.sqrt((zc ** 2).sum(0))[:, None] * torch.sqrt((yc ** 2).sum(0))[None, :] + 1e-6
        l = ((num / den) ** 2).sum()
        loss = loss + w["decor"] * l; parts["decor"] = float(l.detach())
    if w.get("uni", 0) > 0:
        mu = z.mean(0); sd = z.std(0); zc = z - mu
        cr = (zc[:, 0] * zc[:, 1]).mean() / (sd[0] * sd[1] + 1e-6)
        rep = torch.exp(-(torch.cdist(z, z) ** 2) / (2 * 0.05 ** 2)).mean()
        l = ((mu - 0.5) ** 2).sum() + ((sd - 0.2887) ** 2).sum() + cr ** 2 + rep
        loss = loss + w["uni"] * l; parts["uni"] = float(l.detach())
    if w.get("sw", 0) > 0:
        th = torch.randn(32, 2, device=z.device); th = th / th.norm(dim=1, keepdim=True)
        pz = (z @ th.t()).sort(0)[0]
        pu = (torch.rand(B, 2, device=z.device) @ th.t()).sort(0)[0]
        l = ((pz - pu) ** 2).mean()
        loss = loss + w["sw"] * l; parts["sw"] = float(l.detach())
    return loss, parts


def parse_config(name):
    """'<prefix>_<letters>[_token...]' → prefix, weight/option dict w, mode ('scratch'|'warm'|'anchor'), learn_scale.
    letters: m metric / s Sammon(ε=0.1) / S Sammon(ε=0.02) / n near pairs weighted ×5 / p pooled soft Jaccard / d decorrelation 0.03 / u moment matching / w sliced Wasserstein 2 /
    r weak reconstruction 0.1.  token: warm|anchor (stability mode), p<int> pooling size, h<int> branch hidden layer, b<int> batch size, ms multiscale features,
    dw<float> decorrelation weight, ww<float> SW weight, a<float> anchor weight."""
    parts = name.split("_")
    prefix, tag = parts[0], (parts[1] if len(parts) > 1 else "")
    mode = "scratch"
    w = dict(metric=1.0 if any(c in tag for c in "msS") else 0.0, sammon=("s" in tag or "S" in tag), eps=0.02 if "S" in tag else 0.1,
             near="n" in tag, decor=0.03 if "d" in tag else 0.0, uni=0.1 if "u" in tag else 0.0, sw=2.0 if "w" in tag else 0.0,
             recon=0.1 if "r" in tag else 0.0, pooled="p" in tag, pool=4, hidden=256, bs=256, ms=False, anchor=None,
             skip="k" in tag, field_in=0, gn="g" in tag, lat_lr=0.0, stage=2, warm_ep=0, cred=0,
             bal_es="e" in tag, fork=("F" in tag or "R" in tag), fork_rev="R" in tag, fork_depth=1, gbal="G" in tag, convdec="c" in tag, dec_h=512, bce="B" in tag,
             vae="V" in tag, kl=0.01, cond="C" in tag, pools=None, s50="s50" in name, ema=0.0, nr=False,
             pr=0.0, pre_bn=False, nf=False, geo2=False, zn=0.0,
             zdrop=0.25 if "z" in tag else 0.0)   # z: randomly zero the coarse-solution channels in training, so the descriptor still works without physical fields (infeasible designs)
    for t in parts[2:]:
        if t == "nf":                            # trunk does not read the CPPN implicit field (its magnitude/steepness is a genome property, not geometry; the autoencoder never sees it)
            w["nf"] = True
        elif t == "g2":
            w["geo2"] = True                    # ablation: masks only (sdf10 + sdf50), no implicit field and no coarse-solution physics channels
        elif t.startswith("zn") and t[2:].replace(".", "").isdigit():
            w["zn"] = float(t[2:])              # Gaussian noise on the decoder input in training (smoother 2D map)
        elif t.startswith("fk") and t[2:].isdigit():
            w["fork_depth"] = int(t[2:])         # number of private stages (counted back from the last stage)
            w["fork"] = True
        elif t.startswith("pr") and t[2:].replace(".", "").replace("e-", "").isdigit():
            w["pr"] = float(t[2:])              # pull the pre-sigmoid activation toward N(0, 1.8^2): never saturates, roughly uniform after the sigmoid
        elif t == "bnz":
            w["pre_bn"] = True                  # BatchNorm1d before the sigmoid
        elif t.startswith("ema"):                 # exponential moving average of the weights (evaluation and descriptor extraction use the averaged weights)
            w["ema"] = float(t[3:])
        elif t == "nr":                         # reconstruct at the CNN's own native resolution/modality (SDF with bandwidth 0.5 on the 101x101 half domain)
            w["nr"] = True
        elif t.startswith("msp"):                 # per-stage pooling: fine in shallow stages (localization), coarse in deep ones (semantics)
            w["ms"] = True
            w["pools"] = tuple(int(v) for v in t[3:].split("-"))
        elif t == "s50":                        # extra input channel: SDF with bandwidth 0.5 (the scale the autoencoder reads)
            pass
        elif t in ("warm", "anchor"):
            mode = t
        elif t == "ms":
            w["ms"] = True
        elif t.startswith("kl"):
            w["kl"] = float(t[2:])              # KL weight of the variational bottleneck
        elif t.startswith("dh"):
            w["dec_h"] = int(t[2:])             # decoder width: with the 2D code fixed, a stronger decoder makes fuller use of the code
        elif t.startswith("cr"):
            w["cred"] = int(t[2:])              # keep the resolution, reduce only the channels (1x1 convolution), then flatten, instead of 4x4 average pooling
        elif t.startswith("fi"):
            w["field_in"] = int(t[2:])          # the descriptor branch also sees a linear embedding of the VAE field (its dimension)
        elif t.startswith("ll"):
            w["lat_lr"] = float(t[2:])          # separate learning rate for the branch
        elif t.startswith("st"):
            w["stage"] = int(t[2:])             # feature map stage the branch reads from (0=after the stem, 2=last stage)
        elif t.startswith("we"):
            w["warm_ep"] = int(t[2:])           # train only the descriptor for some epochs first, then train jointly
        elif t.startswith("rw"):
            w["recon"] = float(t[2:])
        elif t.startswith("zd"):
            w["zdrop"] = float(t[2:])
        elif t.startswith("dw"):
            w["decor"] = float(t[2:])
        elif t.startswith("ww"):
            w["sw"] = float(t[2:])
        elif t[0] == "p" and t[1:].isdigit():
            w["pool"] = int(t[1:])
        elif t[0] == "h" and t[1:].isdigit():
            w["hidden"] = int(t[1:])
        elif t[0] == "b" and t[1:].isdigit():
            w["bs"] = int(t[1:])
        elif t[0] == "a" and t[1:].replace(".", "").isdigit():
            w["anchor"] = float(t[1:])
        else:
            raise ValueError(f"unrecognised configuration token {t!r} in {name!r}")
    return prefix, w, mode, ("u" in tag or "w" in tag)
