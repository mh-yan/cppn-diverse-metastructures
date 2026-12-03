"""Online multi-fidelity surrogate and learned behavior descriptor of the thermoelastic example (SUR=1).

Evaluator: a coarse pixel finite element solution in the workers (pixel_fem.py; training-free, exact physics on a
coarser grid) corrected by a residual CNN in the main process (log10 of the finite element value minus log10 of the
coarse value). Every generation (run.py, f_fitness):
  1. workers   CPPN -> decoding -> raster feasibility gates -> coarse solution, field channels, SDF
  2. main      batched CNN prediction -> surrogate objectives of every offspring
  3. main      a fixed budget of offspring (SUR_VAL_FIXED) is verified with the full model (mmg2d + FEniCS): the
               candidates of the global front, one per archive cell, the most uncertain ones and a random audit
  4. main      the verified designs join the training set; every SUR_RETRAIN generations a child process
               (python -m cppn_moqd.surrogate.online retrain ...) retrains the network in the background,
               and the new model is adopted only if it beats the current one on recent verified designs
  5. end       archive members that still carry surrogate values are evaluated with the full model before saving
With SUR_BD=1 the same network (shared_net.py) also gives the 2-D behavior descriptor of the archive.
Files in the working directory: sur_log.txt (one line per generation), sur_pairs.txt (coarse / predicted / true values
of the verified designs), surrogate.pt and bd_snapshot.pt (current models), sur_state.pkl.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import subprocess
import sys
import time
from collections import deque

import numpy as np

# the retraining child process runs as  python -m cppn_moqd.surrogate.online retrain ...  from here
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cppn_moqd.surrogate import features as S
from cppn_moqd.surrogate import pixel_fem as PF
from cppn_moqd.cppn.forward import fast_activate_batch

STRIDE = 2                                        # 101×201 → 51×101 nodes, h = 0.02
CH = 51                                           # coarse-solution field channels: right half domain resampled to 51×51
HY, HXH = S.GRID[0], S.GRID[1] - S.HALF           # half-domain input 101×101
PACKED_LEN = (HY * HXH + 7) // 8                  # 1276 B
N_AUX = 4                                         # log10 Cs_c, log10 Ct_c, log10 Tmax_c, q_n
INFEAS = 99999
VAE_DIM = 51 * 101                                # reconstruction target: the same field as the archive autoencoder (full-domain SDF with bandwidth 0.5, 51x101)


def default_model_cfg():
    """Residual network configuration (a JSON string in the SUR_MODEL environment variable overrides it). Default = the
    winner of the architecture search: a widened 3-stage residual CNN + a physics auxiliary head (auxiliary target =
    difference between the h=0.01 pixel FEM and the h=0.02 coarse solution, available for free on designs refined at L1.5).
    SUR_BD=1 SUR_BD_MODE=uni: unified network (shared_net.UniNet): geometry stream = descriptor (reads only the mask SDF,
    trained only by the descriptor losses, trained first and then frozen), physics stream = residual surrogate (optional
    level conditioning: one stream serves both levels h=0.02 and h=0.01, replacing the fine residual network). Tag syntax:
    see SUR_UNI_CFG."""
    cfg = dict(kind="arch", arch="cnn", widths=(24, 48, 96), blocks=(1, 1, 1), hyper=False, head_hidden=96,
               physw=1.0, field=True, in_ch=5, n_aux=N_AUX, lr=2e-3, wd=1e-4, bs=256)   # field: implicit field f−t as the 2nd channel
    if os.environ.get("SUR_BD", "0") == "1" and os.environ.get("SUR_BD_MODE", "cnn") == "uni":
        from cppn_moqd.surrogate.shared_net import parse_uni as _pu
        _name = os.environ.get("SUR_UNI_CFG", "uni_lvl")
        _w = _pu(_name)
        _bad = [k for k, on in (("ne", _w["ne"] > 0), ("sn", _w["sn"] > 0), ("tp", _w["tp"] > 0), ("nog", not _w["geo"]),
                                ("nop", not _w["phys"]), ("fonly", _w["fonly"])) if on]
        if _bad:                                 # neighborhood losses need the chamfer kNN graph of all designs (too costly online on CPU); both streams must be present
            raise ValueError(f"SUR_UNI_CFG={_name}: options {_bad} are not available online")
        cfg.update(kind="uni", uni=_name, d_field=VAE_DIM, lvl=bool(_w["lvl"]))
    elif os.environ.get("SUR_BD", "0") == "1" and os.environ.get("SUR_BD_MODE", "cnn") == "cnn":
        # trunk + BD branch trained jointly. All structural options (fork/pooling/reconstruction/decoder/variational...) are parsed from the SUR_BD_LOSS tag,
        # with the same parse_config as the offline study (descriptor_net), so a configuration verified offline runs identically online.
        from cppn_moqd.surrogate.descriptor_net import parse_config as _pc
        _tag = os.environ.get("SUR_BD_LOSS", "sdwz_dw0.01")
        _, _w, _, _ = _pc("cnn_" + _tag)
        _bad = [k for k, on in (("s50", _w["s50"]), ("nr", _w["nr"]), ("fi", _w["field_in"] > 0), ("G", _w["gbal"]),
                                ("we", _w["warm_ep"] > 0), ("ll", _w["lat_lr"] > 0), ("ema", _w["ema"] > 0),
                                ("nf", _w["nf"]), ("g2", _w.get("geo2", False)), ("C", _w["cond"])) if on]
        if _bad:                                 # options verified offline but not yet wired online: ignoring them silently would run a model other than the one verified offline
            raise ValueError(f"SUR_BD_LOSS={_tag}: options {_bad} are not implemented in the online path")
        cfg.update(kind="joint", lat_pool=_w["pool"], lat_hidden=_w["hidden"], fork=_w["fork"], pools=_w["pools"],
                   recon=_w["recon"] > 0, convdec=_w["convdec"], dec_h=_w["dec_h"], vae=_w["vae"], cond=_w["cond"],
                   cred=_w["cred"], stage=_w["stage"], skip=_w["skip"], gn=_w["gn"], multiscale=_w["ms"],
                   pre_bn=_w["pre_bn"], fork_depth=_w["fork_depth"], fork_rev=_w["fork_rev"], zn=_w["zn"])
    if os.environ.get("SUR_MODEL"):
        cfg.update(json.loads(os.environ["SUR_MODEL"]))
    cfg["widths"] = tuple(cfg["widths"]); cfg["blocks"] = tuple(cfg["blocks"])
    return cfg


def make_model(cfg):
    if cfg.get("kind", "arch") == "uni":
        from cppn_moqd.surrogate.shared_net import UniNet, parse_uni
        w = parse_uni(cfg["uni"])
        return UniNet(n_aux=cfg["n_aux"], d_field=cfg.get("d_field", VAE_DIM), lat_pool=w["pool"], xs=w["xs"], geo=w["geo"],
                      phys=w["phys"], fuse=w["fuse"], het=w["het"], di=w["di"], lvl=w["lvl"], zn=w["zn"],
                      p_widths=(32, 64, 128) if w["wide"] else None, dual=w["dual"], phi=w["phi"])
    if cfg.get("kind", "arch") == "joint":
        from cppn_moqd.surrogate.descriptor_net import MetricBDNet
        pools = cfg.get("pools")
        pools = tuple(pools) if pools else None
        hw = {0: 51, 1: 26, 2: 13}.get(int(cfg.get("stage", 2)), 13)
        m = MetricBDNet(cfg["in_ch"], cfg["n_aux"], VAE_DIM, widths=cfg["widths"], blocks=cfg["blocks"],
                           lat_pool=cfg.get("lat_pool", 4), lat_hidden=cfg.get("lat_hidden", 256), detach=False,
                           recon=bool(cfg.get("recon", False)), learn_scale=True, multiscale=bool(cfg.get("multiscale", False)),
                           skip=bool(cfg.get("skip", False)), gn=bool(cfg.get("gn", False)), stage=int(cfg.get("stage", 2)),
                           cred=int(cfg.get("cred", 0)), hw=hw, fork=bool(cfg.get("fork", False)),
                           convdec=bool(cfg.get("convdec", False)), dec_h=int(cfg.get("dec_h", 512)),
                           vae=bool(cfg.get("vae", False)), cond=bool(cfg.get("cond", False)), pools=pools,
                           pre_bn=bool(cfg.get("pre_bn", False)), fork_depth=int(cfg.get("fork_depth", 1)),
                           fork_rev=bool(cfg.get("fork_rev", False)))
        m.zn = float(cfg.get("zn", 0.0) or 0.0)    # decoder input jitter (tag zn): active only in training mode, same as the offline train_metric
        return m
    if cfg.get("kind", "arch") == "arch":
        from cppn_moqd.surrogate.cnn import Net
        return Net(cfg["in_ch"], cfg["n_aux"], arch=cfg["arch"], widths=cfg["widths"], blocks=cfg["blocks"],
                   hyper=cfg["hyper"], head_hidden=cfg["head_hidden"], phys_head=cfg["physw"] > 0)
    return S.ThermoCNN(in_ch=cfg["in_ch"], n_aux=cfg["n_aux"], widths=cfg["widths"], blocks=cfg["blocks"], n_out=2)


def model_main_out(model, X, A):
    out = model(X, A)
    return out[0] if isinstance(out, tuple) else out


def predict_main(model, X, A, bs=128):
    import torch
    model.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            outs.append(model_main_out(model, X[i:i + bs], A[i:i + bs]))
    return torch.cat(outs, 0).cpu().numpy()


def _env_int(k, d):
    return int(os.environ.get(k, d))


def _env_float(k, d):
    return float(os.environ.get(k, d))


# ------------------------------------------------------------------ behavior descriptor branch (SUR_BD=1)
# BD = last-stage feature map of the surrogate residual network trunk (4×4 adaptive average pooling) → MLP → 2-D sigmoid. The branch takes no scalars (coarse log10 C is a performance quantity).
# Objectives (descriptor_net.latent_losses, no FEA labels needed): metric fidelity (latent distance × learnable scale ≈ fine-mask Jaccard distance, Sammon weights)
# + sliced Wasserstein uniform coverage of U[0,1]^2 + decorrelation from coarse log10 Cs/Ct.  Training set = verified window + ring buffer of unlabeled offspring.
# Snapshots: between two archive reassignments offspring are placed by the same frozen (trunk, branch); every retrained branch is anchored to the current snapshot (‖z − z_snap‖²),
# at reassignment the newest snapshot is installed and all elites are recomputed (the periodic retraining event of moqd, which currently retrains the AE).
G_KEYS = ("G", "lat", "dec", "log_s", "tp_head")        # the geometry stream's parameter groups


def ehvi_mc(pred, scale, FL, rng, n_samples=32, ref=None):
    """Monte-Carlo expected hypervolume improvement (2 objectives, minimisation, log10 units) of every candidate against
    the front FL (k, 2) under independent Laplace predictive errors of per-design scale `scale` (n, 2). The exclusive
    area a sample adds to the front's dominated region is integrated exactly over the front's staircase; the
    reference point is the maximum of front and candidates plus 10 % of the range (a fixed nadir per generation).
    Returns (n,) EHVI in (log10)^2 units (Emmerich et al. 2011 / Yang et al. 2019 give closed forms; the sampler is
    adequate here: 32 draws x 500 candidates x 100 front points per generation)."""
    pred = np.asarray(pred, np.float64); scale = np.asarray(scale, np.float64)
    n = len(pred)
    if n == 0:
        return np.zeros(0)
    FL = np.zeros((0, 2)) if FL is None or len(FL) == 0 else np.asarray(FL, np.float64)
    if ref is None:
        base = np.concatenate([FL, pred]) if len(FL) else pred
        ref = base.max(0) + 0.1 * np.maximum(base.max(0) - base.min(0), 0.1)
    if len(FL):
        F = FL[np.argsort(FL[:, 0], kind="stable")]
        starts = np.concatenate([[-np.inf], F[:, 0]])
        heights = np.concatenate([[ref[1]], np.minimum.accumulate(np.minimum(F[:, 1], ref[1]))])
        ends = np.minimum(np.concatenate([F[:, 0], [ref[0]]]), ref[0])
    else:
        starts, heights, ends = np.array([-np.inf]), np.array([ref[1]]), np.array([ref[0]])
    u = rng.uniform(-0.5, 0.5, size=(n, n_samples, 2))
    y = pred[:, None, :] - scale[:, None, :] * np.sign(u) * np.log1p(-2.0 * np.abs(u))      # Laplace samples
    lo = np.maximum(starts[None, None, :], y[..., 0][..., None])
    length = np.clip(ends[None, None, :] - lo, 0.0, None)
    gain = np.clip(heights[None, None, :] - y[..., 1][..., None], 0.0, None)
    return (length * gain).sum(-1).mean(1)


def bd_cfg():
    return dict(on=os.environ.get("SUR_BD", "0") == "1", tag=os.environ.get("SUR_BD_LOSS", "sdwz_dw0.01"),
                mode=os.environ.get("SUR_BD_MODE", "cnn"),          # cnn: trunk and BD branch trained jointly; det: frozen trunk + branch; uni: unified network
                anchor=_env_float("SUR_BD_ANCHOR", 3.0), epochs=_env_int("SUR_BD_EPOCHS", 60),
                pool=_env_int("SUR_BD_POOL", 4), hidden=_env_int("SUR_BD_HIDDEN", 256),
                unlab=_env_int("SUR_BD_UNLAB", 100), unlab_cap=_env_int("SUR_BD_UNLAB_CAP", 6000),
                # uni: mask reservoir (every successfully decoded offspring, including gate-infeasible ones: three quarters of the archive members are infeasible, and the descriptor must have seen them)
                reservoir=os.environ.get("SUR_BD_RESERVOIR", "1") == "1", reservoir_cap=_env_int("SUR_BD_RESERVOIR_CAP", 100000),
                epochs_g_warm=_env_int("SUR_UNI_EPOCHS_G_WARM", 6), epochs_g_cold=_env_int("SUR_UNI_EPOCHS_G_COLD", 40),
                # uni: separate schedule for the geometry stream: trained only every g_every retrainings (kept bitwise in the other rounds), at least g_steps steps each time (epochs converted from the row count);
                # with g_min_steps > 0 snapshot readiness is judged by "cumulative training steps", and spreading is left to the calibration at adoption (bd_calibrate_uni)
                g_every=_env_int("SUR_UNI_G_EVERY", 1), g_steps=_env_int("SUR_UNI_G_STEPS", 0),
                g_min_steps=_env_int("SUR_UNI_G_MIN_STEPS", 0), g_steps_cold=_env_int("SUR_UNI_G_STEPS_COLD", 1500))


_BDHEAD = []


def bd_head_cls():
    if not _BDHEAD:
        import torch
        import torch.nn as nn

        class BDHead(nn.Module):
            def __init__(self, feat, hidden, scale0=2.0):
                super().__init__()
                self.mlp = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2), nn.Sigmoid())
                self.log_scale = nn.Parameter(torch.full((), float(np.log(scale0))))

            def forward(self, hp):
                return self.mlp(hp)
        _BDHEAD.append(BDHead)
    return _BDHEAD[0]


def trunk_pooled(net, X, pool=4, bs=256):
    """Last-stage feature map of the Net trunk (stem → stages/downs) → pool×pool adaptive average pooling → (n, C·pool²) float32."""
    import torch
    import torch.nn.functional as F
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            h = net.stem(X[i:i + bs])
            for j, st in enumerate(net.stages):
                h = st(h)
                if j + 1 < len(net.stages):
                    h = net.downs[j](h)
            out.append(F.adaptive_avg_pool2d(h, pool).flatten(1))
    return torch.cat(out).numpy()


def train_bd_head(Hp, mhalf, yb, gen_arr, tag, epochs, anchor_z=None, anchor_w=0.0, warm_state=None, seed=0, threads=16,
                  hidden=256):
    """Train the BD branch on the pooled features Hp (n, F) of the frozen trunk. mhalf (n, 10201) uint8 half-domain masks
    (Jaccard target), yb (n, 2) coarse log10 C (decorrelation), anchor_z (n, 2) BD of the current snapshot (anchoring).
    Validation set = newest 10 % (early stopping). Returns (head, hist, best_val)."""
    import torch
    from cppn_moqd.surrogate.descriptor_net import hard_jaccard, latent_losses, parse_config
    torch.set_num_threads(threads); torch.manual_seed(seed)
    _, w, _, _ = parse_config("det_" + tag)
    n = len(Hp)
    va, tr = _split_recent(gen_arr, np.arange(n))
    Ht, Mt, Yt = torch.from_numpy(Hp), torch.from_numpy(mhalf), torch.from_numpy(yb.astype(np.float32))
    At = None if anchor_z is None else torch.from_numpy(anchor_z.astype(np.float32))
    head = bd_head_cls()(Hp.shape[1], hidden)
    if warm_state is not None:
        try:
            head.load_state_dict(warm_state)
        except Exception:
            pass
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    bs = 256

    def loss_of(idx, z):
        dJ = hard_jaccard(Mt[idx].float()) if w["metric"] > 0 else None
        l, _ = latent_losses(z, dJ, Yt[idx], head.log_scale, w)
        if At is not None and anchor_w > 0:
            l = l + anchor_w * ((z - At[idx]) ** 2).sum(1).mean()
        return l

    rng = np.random.RandomState(seed)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        head.train()
        perm = tr[rng.permutation(len(tr))]
        for b in range(0, len(perm), bs):
            idx = torch.from_numpy(perm[b:b + bs])
            if len(idx) < 8:
                continue
            opt.zero_grad(set_to_none=True)
            l = loss_of(idx, head(Ht[idx])); l.backward(); opt.step()
        head.eval()
        with torch.no_grad():
            vs = []
            for b in range(0, len(va), bs):
                idx = torch.from_numpy(va[b:b + bs])
                if len(idx) >= 8:
                    vs.append(float(loss_of(idx, head(Ht[idx]))))
            vl = float(np.mean(vs)) if vs else np.inf
        hist.append(vl)
        if vl < best - 1e-5:
            best, bad, best_state = vl, 0, {k: v.detach().clone() for k, v in head.state_dict().items()}
        else:
            bad += 1
            if bad >= 10 and ep >= 10:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    return head, hist, best


def _train_one_joint(cfg, X, A, tgt, tmask, tr, va, warm_state, epochs, patience, lr, seed, threads, phys, mhalf, yb,
                     anchor_z, tag, anchor_w, anchor_mask=None, recon_target=None):
    """Joint training of trunk + residual head + physics head + BD branch (SUR_BD_MODE=cnn). Rows = verified window ∪
    unlabeled buffer; rows with tmask=1 have true values (residual/physics losses), the latent losses (metric/uniformity/
    decorrelation, anchoring) use all rows. Early-stopping criterion = mean MAE on labeled validation rows + latent loss on
    validation rows.
    Returns (model, xstd, ystd, hist, pv (residual predictions on labeled validation rows), warm, va_lab, lat_val)."""
    import torch
    import torch.nn.functional as F
    from cppn_moqd.surrogate.descriptor_net import hard_jaccard, latent_losses, parse_config
    torch.set_num_threads(threads)
    _, w, _, _ = parse_config("cnn_" + tag)
    zdrop = float(w.get("zdrop", 0.0))
    w_rec = float(w.get("recon", 0.0))
    use_bce = bool(w.get("bce", False))
    lab = tmask > 0
    xstd = S.Standardizer().fit(A[tr][lab[tr]]); ystd = S.Standardizer().fit(tgt[tr][lab[tr]])
    An = xstd(A).astype(np.float32); Tn = np.nan_to_num(ystd(np.where(lab[:, None], tgt, 0.0))).astype(np.float32)
    T_ = lambda arr: torch.from_numpy(np.ascontiguousarray(arr))   # noqa: E731
    model = make_model(cfg)
    warm = warm_state is not None
    if warm:
        try:
            model.load_state_dict(warm_state)
        except Exception as e:
            print(f"[retrain] joint warm start failed ({e}); cold start", flush=True)
            warm = False
    torch.manual_seed(seed)
    if phys is not None:
        Pn, pm = phys; physw = cfg["physw"]
    else:
        Pn, pm, physw = np.zeros_like(Tn), np.zeros(len(Tn), np.float32), 0.0
    Xt, At, Tt, Pt = T_(X), T_(An), T_(Tn), T_(Pn)
    tm, pmt = T_(tmask.astype(np.float32)), T_(pm.astype(np.float32))
    Mt, Yt = T_(mhalf), T_(yb.astype(np.float32))
    Zt = None if anchor_z is None else T_(anchor_z.astype(np.float32))
    Rt = None if (recon_target is None or w_rec <= 0) else T_(np.asarray(recon_target, np.float32))
    am = None if anchor_mask is None else T_(anchor_mask.astype(np.float32))
    if Zt is not None and am is None:
        am = torch.ones(len(X))
    tr_t, va_t = torch.from_numpy(np.asarray(tr)), torch.from_numpy(np.asarray(va))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg["wd"])
    n, bs = len(tr), cfg["bs"]
    steps = max(epochs * max(1, n // bs), 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.25)
    g = torch.Generator(device="cpu").manual_seed(seed)

    def lat_of(idx, z, with_anchor=True, rec=None):
        dJ = hard_jaccard(Mt[idx].float()) if w["metric"] > 0 else None
        l, _ = latent_losses(z, dJ, Yt[idx], model.log_scale, w)
        if rec is not None and Rt is not None:     # reconstruction: the offline study showed this is the key to a 2-D code that is faithful to the structure
            tgt_r = Rt[idx]
            l = l + w_rec * (F.binary_cross_entropy_with_logits(rec, (tgt_r < 0).float()) if use_bce
                             else F.mse_loss(rec, tgt_r))
        if getattr(model, "_kl", None) is not None and w.get("kl", 0) > 0:
            l = l + w["kl"] * model._kl
        if w.get("pr", 0) > 0 and getattr(model, "_pre", None) is not None and model._pre.shape[0] >= 8:
            pre = model._pre                   # moment constraint on the pre-sigmoid activation: with small online samples the latent head drifts into saturation (measured mean -43)
            l = l + w["pr"] * ((pre.mean(0) ** 2) + (pre.std(0) - 1.8) ** 2).sum()
        if with_anchor and Zt is not None and anchor_w > 0:
            m = am[idx]                            # anchor only designs the snapshot has seen, not new offspring (otherwise new designs are pinned to the old map)
            if m.any():
                l = l + anchor_w * (((z - Zt[idx]) ** 2).sum(1) * m).sum() / m.sum()
        return l

    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(n, generator=g)]
        tot, nb = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 8:
                continue
            opt.zero_grad(set_to_none=True)
            xb = Xt[idx]
            m = tm[idx]
            if zdrop > 0:                          # randomly zero the coarse-solution channels: this is the input path of infeasible designs at inference
                dr = torch.rand(len(idx)) < zdrop
                if dr.any():
                    xb = xb.clone(); xb[dr, -3:] = 0.0
                    m = m * (~dr).float()          # these rows are excluded from the residual/physics losses (their physics inputs were erased)
            out, ph, z, rec = model(xb, At[idx])
            loss = ((out - Tt[idx]).abs().mean(1) * m).sum() / m.sum().clamp(min=1)
            if physw > 0 and ph is not None:
                mp = pmt[idx] * (m > 0).float()
                loss = loss + physw * ((ph - Pt[idx]).abs().mean(1) * mp).sum() / mp.sum().clamp(min=1)
            loss = loss + lat_of(idx, z, rec=rec)
            loss.backward(); opt.step()
            try:
                sched.step()
            except ValueError:
                pass
            tot += float(loss.detach()); nb += 1
        model.eval()
        with torch.no_grad():
            err = torch.zeros(2); cnt = 0; lsum = 0.0; lfree = 0.0; lcnt = 0
            for i in range(0, len(va_t), 512):
                b = va_t[i:i + 512]
                out, ph, z, rec = model(Xt[b], At[b])
                m = tm[b]
                err += ((out - Tt[b]).abs() * m[:, None]).sum(0); cnt += int(m.sum())
                if len(b) >= 8:
                    lsum += float(lat_of(b, z, rec=rec)) * len(b)
                    lfree += float(lat_of(b, z, with_anchor=False, rec=rec)) * len(b); lcnt += len(b)
            vm = (err / max(cnt, 1)).numpy(); lv = lsum / max(lcnt, 1); lv_free = lfree / max(lcnt, 1)
        hist.append((ep, tot / max(nb, 1), float(vm[0]), float(vm[1]), lv, lv_free))
        sc = float(vm.mean()) + lv_free        # the early-stopping criterion excludes the anchoring penalty: after a snapshot swap it starts at 0 and only grows, which would push warm retraining back to the old model
        if sc < best - 1e-4:
            best, bad = sc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience and ep >= 10:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    va_lab = np.asarray(va)[lab[np.asarray(va)]]
    if len(va_lab) == 0:                          # the newest validation rows may all happen to be unlabeled designs
        va_lab = np.asarray(tr)[lab[np.asarray(tr)]][-64:]
        print(f"[retrain] joint: validation split had no labelled row; scored on {len(va_lab)} recent training rows",
              flush=True)
    pv = ystd.inv(predict_main(model, Xt[torch.from_numpy(va_lab)], At[torch.from_numpy(va_lab)]))
    return model, xstd, ystd, hist, pv, warm, va_lab, lv_free


# ------------------------------------------------------------------ worker side: implicit resolution levels
# L1  native decoding of the same CPPN on the h=0.02 grid (51×101) (volume bisection + connected components) + pixel FEM, not a subsampled fine mask:
#     on 6326 offline designs MAE log Cs 0.0168 vs 0.0254 subsampled, RMSE 0.050 vs 0.211 (thin bars are no longer cut by subsampling).
#     if native decoding fails (≈5 %), fall back to 2×2 subsampling of the fine mask.
# L1' native decoding of the same CPPN on the h=0.04 grid (26×51) + pixel FEM (≈30 ms): disagreement with L1 = a free uncertainty signal.
# L1.5 designs with disagreement > SUR_REFINE_DIS (0.1 dex) or a failed L1/L1' (≈25 %) are refined to h=0.01 pixel FEM (natfine):
#     RMSE Cs 0.178 → 0.041, MAE 0.024 → 0.015, ≈0.2 s extra per design on average. SUR_REFINE=0 disables it.
LEVELS = {"2": (51, 101), "4": (26, 51)}
_GRIDS = {}


def cppn_grid_inputs(ny, nx, Lx=2.0, Ly=1.0, mirror=True):
    """CPPN inputs on an arbitrary (ny, nx) grid (rows = y, row 0 is the bottom edge), same convention as run.thermo_cppn_pcd + quad_features."""
    from cppn_moqd.thermoelastic.decoding import quad_features
    X, Y = np.meshgrid(np.linspace(0.0, Lx, nx), np.linspace(0.0, Ly, ny))
    inp = np.stack([X.ravel() / Lx * 2.0 - 1.0, Y.ravel() / Ly * 2.0 - 1.0], axis=1)
    if mirror:
        inp[:, 0] = np.abs(inp[:, 0])
    return quad_features(inp)


def _level(grid, vf=None):
    """Per-worker cache: CPPN input points, decoder and symmetric half-domain pixel FEM of the grid (full/half-domain results agree to 1e-11, at about 2/5 of the time)."""
    if grid not in _GRIDS:
        from cppn_moqd.thermoelastic.decoding import VolumeDecoder
        vf = float(os.environ.get("THERMO_VF", 0.3)) if vf is None else vf
        _GRIDS[grid] = dict(pcd=cppn_grid_inputs(*grid), dec=VolumeDecoder(grid, S.LX, vf),
                            fem=PF.PixelFEM(grid[0], grid[1] // 2 + 1, half=True))
    return _GRIDS[grid]


def _solve(fem, mask, fields=False):
    """Pixel FEM (symmetric half domain: takes the full-domain mask and uses the right half including the symmetry column);
    the gate is relaxed by one pixel (the raster gate was already checked at fine resolution, the coarse solution does not
    reject a second time). Failure → None."""
    mask = np.asarray(mask, bool)
    if fem.half and mask.shape[1] != fem.nx:
        mask = mask[:, mask.shape[1] // 2:]
    try:
        r = fem.solve(np.ascontiguousarray(mask), return_fields=fields,
                      min_wall=0.1 - fem.h, min_top=0.1 - fem.h, min_strip=0.5 - fem.h / 0.08)
    except Exception:
        return None
    if not r.get("solved") or not (np.isfinite(r["Cs"]) and np.isfinite(r["Ct"]) and r["Cs"] > 0 and r["Ct"] > 0):
        return None
    return r


def _coarse_dict(r, level, t, half=True):
    """Pixel FEM result → input channels of the residual model (normalized T / log compliance density / density, right half
    domain 51×51) and scalars. Fields of the half-domain solver are already the right half (including the symmetry column)
    and are only resampled; full-domain fields are cut to the right half first. Channel definitions match the offline dataset:
    cdens of the half-domain solve is per-element value × element count / Cs_raw; element count and Cs_raw are both
    half-domain quantities, so the ratio equals the full-domain one."""
    T = r["T"] / max(r["T_max"], 1e-30)
    ne = r["cdens"].size
    cs_half = r["Cs_raw"] / (2.0 if half else 1.0)
    cd = np.log10(np.maximum(r["cdens"] * ne / max(cs_half, 1e-30), 1e-6))
    ch = np.stack([_half51(T, half), np.clip(_half51(cd, half), -4.0, 2.0) / 3.0, _half51(r["rho"], half)]).astype(np.float16)
    return dict(cs=float(r["Cs"]), ct=float(r["Ct"]), q_n=float(r["q_n"]), tmax=float(r["T_max"]),
                vf=float(r["vf"]), ch=ch, level=level, t=t)


def _half51(a, already_half=False):
    """Resample the right half domain to 51×51 (must be identical in training and inference)."""
    h = a if already_half else a[:, a.shape[1] // 2:]
    if h.shape != (CH, CH):
        yi = np.clip((np.arange(CH) * (h.shape[0] / CH)).astype(int), 0, h.shape[0] - 1)
        xi = np.clip((np.arange(CH) * (h.shape[1] / CH)).astype(int), 0, h.shape[1] - 1)
        h = h[np.ix_(yi, xi)]
    return np.ascontiguousarray(h, np.float32)


def xs_exact(raw, t, mask):
    """EXACT saturation-aware level-set channels of the physics stream (token `xs`), computed in the worker from the
    float64 CPPN field: (0) material fraction of every right edge and (1) of every up edge of the fine grid as the
    body-fitted mesher interpolates it (crossing at |phi_m| / (|phi_m| + phi_v) from the material node, phi = f - t;
    a void node inside a dropped fragment (phi_v < 0) is flipped as VolumeDecoder.levelset does: |phi_v| + 1e-3),
    1 on material-material edges, 0 on void-void edges, last column / row = the mask; (2) the logit field
    (logit f - logit t) / 5 clipped to [-1, 1]: the output node's pre-sigmoid activation relative to the threshold
    in units of neat's gain (the stored field clip(4 (f - t)) is 1e-7..1e-5 on the sigmoid's plateau and hides this).
    raw, mask: (101, 201) full grid; t: the decoder's level. Returns (3, 101, 101) float32 of the right half."""
    raw = np.asarray(raw, np.float64); m = np.asarray(mask, bool)
    c0 = raw.shape[1] // 2
    ph, mh = (raw - float(t))[:, c0:], m[:, c0:]
    out = np.zeros((3,) + mh.shape, np.float32)
    for k, ax in enumerate((1, 0)):                                  # right edges (x), up edges (y)
        a = [slice(None)] * 2; b = [slice(None)] * 2
        a[ax] = slice(0, -1); b[ax] = slice(1, None)
        ma, mb, pa, pb = mh[tuple(a)], mh[tuple(b)], ph[tuple(a)], ph[tuple(b)]
        cross = ma != mb
        pm = np.where(ma, pa, pb); pv = np.where(ma, pb, pa)
        am = np.abs(pm)
        av = np.where(pv >= 0.0, pv, np.abs(pv) + 1e-3)
        e = np.where(cross, am / (am + av + 1e-300), ma.astype(np.float64))
        full = np.zeros(mh.shape, np.float64)
        full[tuple(a)] = e
        last = [slice(None)] * 2; last[ax] = slice(-1, None)
        full[tuple(last)] = mh[tuple(last)]
        out[k] = full
    tt = min(float(t), 1.0 - 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        rh = np.clip(raw[:, c0:], 0.0, 1.0)
        z = (-np.log1p(-rh) + np.log1p(-tt)) / 5.0
    out[2] = np.clip(np.nan_to_num(z, nan=1.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    return out


def cheap_payload(mask, net=None, field=None, lite=False, bd_only=False, xs=None):
    """worker: fine mask (101, 201) + CPPN network → everything the surrogate needs (implicit resolution levels, see above).
    lite=True: stop at L1 (for BD recomputation).
    gate=False: infeasible by the raster feasibility gate (same criterion as thermo_fit, 0 misses on 6866 offline designs),
    nothing more is computed.
    coarse=None: all levels failed (left to the true FEA). coarse['level'] ∈ {nat2, sub2, fine}: level the values come from;
    coarse['dis']: log10 disagreement between L1 and L1' (maximum); coarse['refined']: whether the h=0.01 refinement was done."""
    mask = np.asarray(mask, bool)
    feat = S.raster_features(mask)
    hm = S.half_mask(mask)
    out = dict(gate=bool(S.gates_pass(feat, 0.0)), feat=feat, packed=np.packbits(hm),
               xs=None if xs is None else np.asarray(xs, np.float16),          # exact level-set channel (xs_exact), physics stream (tag xs)
               sdf=S.sdf_from_mask(hm, 0.10).astype(np.float16), coarse=None,
               sdf50=S.sdf_from_mask(hm, 0.5).astype(np.float16),        # 2nd channel of the unified network geometry stream (bandwidth 0.5)
               field=None if field is None else np.asarray(field, np.float16)[:, field.shape[1] // 2:])   # implicit field (f−t)×4, right half
    if bd_only:                       # decoding failed: the structure is unusable, but the SDF/field are kept for the descriptor so that failed individuals do not all crowd into one cell
        out["gate"] = False
        return out
    if not out["gate"]:
        return out
    t0 = time.perf_counter()
    lv2 = _level(LEVELS["2"])
    # L1: native h=0.02 decoding (when net is given), falling back to fine-mask subsampling on failure
    c = None
    if net is not None:
        raw = np.nan_to_num(fast_activate_batch(net, lv2["pcd"])).reshape(LEVELS["2"])
        m2, t2, vf2, ok2 = lv2["dec"].decode(raw)
        if ok2:
            r = _solve(lv2["fem"], m2, fields=True)
            if r is not None:
                c = _coarse_dict(r, "nat2", time.perf_counter() - t0)
    if c is None:
        r = _solve(lv2["fem"], mask[::STRIDE, ::STRIDE], fields=True)
        if r is not None:
            c = _coarse_dict(r, "sub2", time.perf_counter() - t0)
    if c is None:
        return out
    if lite:
        c["dis"], c["refined"], c["t"] = np.inf, False, time.perf_counter() - t0
        out["coarse"] = c
        return out
    # L1': native h=0.04 decoding → multi-resolution disagreement
    dis = np.inf
    if net is not None:
        lv4 = _level(LEVELS["4"])
        raw4 = np.nan_to_num(fast_activate_batch(net, lv4["pcd"])).reshape(LEVELS["4"])
        m4, t4, vf4, ok4 = lv4["dec"].decode(raw4)
        r4 = _solve(lv4["fem"], m4) if ok4 else None
        if r4 is not None:
            dis = float(max(abs(np.log10(r4["Cs"]) - np.log10(c["cs"])), abs(np.log10(r4["Ct"]) - np.log10(c["ct"]))))
            c["cs4"], c["ct4"] = float(r4["Cs"]), float(r4["Ct"])
    c["dis"] = dis
    c["refined"] = False
    # L1.5: inconsistent / failed designs are refined to h=0.01 pixel FEM (values taken directly at fine resolution, not through the residual model)
    if os.environ.get("SUR_REFINE", "1") == "1" and (c["level"] != "nat2" or dis > float(os.environ.get("SUR_REFINE_DIS", 0.1))):
        lvf = _level(mask.shape)
        rf = _solve(lvf["fem"], mask, fields=True)
        if rf is not None:
            cf = _coarse_dict(rf, "fine", 0.0)          # h=0.01 field channels + scalars: inputs of the fine residual model
            c["cs_fine"], c["ct_fine"] = cf["cs"], cf["ct"]
            c["fine"] = dict(cs=cf["cs"], ct=cf["ct"], q_n=cf["q_n"], tmax=cf["tmax"], vf=cf["vf"], ch=cf["ch"])
            c["refined"] = True
    c["t"] = time.perf_counter() - t0
    out["coarse"] = c
    return out


def aux_of(c):
    return np.array([np.log10(max(c["cs"], 1e-30)), np.log10(max(c["ct"], 1e-30)),
                     np.log10(max(c["tmax"], 1e-30)), c["q_n"]], np.float32)


# ------------------------------------------------------------------ training set (on-disk ring window)
class Store:
    """Packed half-domain masks + coarse-solution channels (memmap) + aux / y (true log10) / yc (coarse log10) / gen (in memory, saved with meta)."""

    def __init__(self, prefix, cap):
        self.prefix, self.cap = prefix, int(cap)
        self.n = 0                                  # cumulative number of writes (ring: valid entries = min(n, cap))
        self.hashes = set()
        self.index = {}                             # mask hash → entry index (memoization: designs with identical masks reuse the FEA values)
        self.aux = np.zeros((self.cap, N_AUX), np.float32)
        self.y = np.zeros((self.cap, 2), np.float64)
        self.yc = np.zeros((self.cap, 2), np.float64)
        self.yf = np.full((self.cap, 2), np.nan)     # h=0.01 pixel FEM values (only designs refined at L1.5), target of the physics auxiliary head
        self.auxf = np.full((self.cap, N_AUX), np.nan, np.float32)   # scalars of the h=0.01 solution (aux of the fine residual model)
        self.gen = np.zeros(self.cap, np.int32)
        mode = "r+" if os.path.exists(prefix + "_packed.npy") else "w+"
        self.packed = np.lib.format.open_memmap(prefix + "_packed.npy", mode=mode, dtype=np.uint8,
                                                shape=(self.cap, PACKED_LEN))
        self.ch = np.lib.format.open_memmap(prefix + "_ch.npy", mode=mode, dtype=np.float16,
                                            shape=(self.cap, 3, CH, CH))
        fmode = "r+" if os.path.exists(prefix + "_field.npy") else "w+"
        self.field = np.lib.format.open_memmap(prefix + "_field.npy", mode=fmode, dtype=np.float16,
                                               shape=(self.cap, HY, HXH))
        cmode = "r+" if os.path.exists(prefix + "_chf.npy") else "w+"
        self.chf = np.lib.format.open_memmap(prefix + "_chf.npy", mode=cmode, dtype=np.float16,
                                             shape=(self.cap, 3, CH, CH))   # h=0.01 field channels (refined designs only)
        xmode = "r+" if os.path.exists(prefix + "_xs.npy") else "w+"
        self.xs = np.lib.format.open_memmap(prefix + "_xs.npy", mode=xmode, dtype=np.float16,
                                            shape=(self.cap, 3, HY, HXH))   # crossing fractions x2 + logit field (xs_exact)

    def lookup(self, packed):
        """Verified design with an identical mask → true (Cs, Ct); None if there is none."""
        i = self.index.get(packed.tobytes())
        return None if i is None else (float(10.0 ** self.y[i, 0]), float(10.0 ** self.y[i, 1]))

    def count(self):
        return min(self.n, self.cap)

    def add(self, payload, cs, ct, gen):
        c = payload.get("coarse")
        if c is None or cs >= INFEAS or ct >= INFEAS or cs <= 0 or ct <= 0:
            return False
        h = payload["packed"].tobytes()
        if h in self.hashes:
            return False
        self.hashes.add(h)
        i = self.n % self.cap
        if self.n >= self.cap:                      # the overwritten old entry leaves the deduplication set
            old = self.packed[i].tobytes()
            self.hashes.discard(old); self.index.pop(old, None)
        self.index[h] = i
        self.packed[i] = payload["packed"]
        self.ch[i] = c["ch"]
        if payload.get("field") is not None:
            self.field[i] = payload["field"]
        if payload.get("xs") is not None:
            self.xs[i] = payload["xs"]
        self.aux[i] = aux_of(c)
        self.y[i] = (np.log10(cs), np.log10(ct))
        self.yc[i] = (np.log10(c["cs"]), np.log10(c["ct"]))
        self.yf[i] = (np.log10(c["cs_fine"]), np.log10(c["ct_fine"])) if c.get("refined") else (np.nan, np.nan)
        if c.get("refined") and c.get("fine") is not None:
            self.chf[i] = c["fine"]["ch"]; self.auxf[i] = aux_of(c["fine"])
        else:
            self.auxf[i] = np.nan
        self.gen[i] = gen
        self.n += 1
        return True

    def flush(self):
        self.packed.flush(); self.ch.flush(); self.field.flush(); self.chf.flush(); self.xs.flush()

    def meta_path(self):
        return self.prefix + "_meta.npz"

    def save_meta(self):
        self.flush()
        tmp = self.meta_path() + ".tmp.npz"
        np.savez(tmp, n=self.n, cap=self.cap, aux=self.aux, y=self.y, yc=self.yc, yf=self.yf, auxf=self.auxf, gen=self.gen)
        os.replace(tmp, self.meta_path())

    def load_meta(self):
        d = np.load(self.meta_path())
        self.n = int(d["n"])
        self.aux[:], self.y[:], self.yc[:], self.gen[:] = d["aux"], d["y"], d["yc"], d["gen"]
        if "yf" in d.files:
            self.yf[:] = d["yf"]
        if "auxf" in d.files:
            self.auxf[:] = d["auxf"]
        self.hashes = {self.packed[i].tobytes() for i in range(self.count())}
        self.index = {self.packed[i].tobytes(): i for i in range(self.count())}


class MaskStore:
    """Mask reservoir (SUR_BD_MODE=uni): packed half-domain mask + generation of every successfully decoded offspring, ring buffer, deduplicated by mask. Used only to train the geometry stream (descriptor)."""

    def __init__(self, prefix, cap):
        self.prefix, self.cap = prefix, int(cap)
        self.n = 0
        self.hashes = set()
        self.gen = np.zeros(self.cap, np.int32)
        mode = "r+" if os.path.exists(prefix + "_packed.npy") else "w+"
        self.packed = np.lib.format.open_memmap(prefix + "_packed.npy", mode=mode, dtype=np.uint8, shape=(self.cap, PACKED_LEN))

    def add(self, packed, gen):
        h = np.asarray(packed, np.uint8).tobytes()
        if h in self.hashes:
            return False
        i = self.n % self.cap
        if self.n >= self.cap:
            self.hashes.discard(self.packed[i].tobytes())
        self.hashes.add(h)
        self.packed[i] = packed
        self.gen[i] = gen
        self.n += 1
        return True

    def count(self):
        return min(self.n, self.cap)

    def meta_path(self):
        return self.prefix + "_meta.npz"

    def save_meta(self):
        self.packed.flush()
        tmp = self.meta_path() + ".tmp.npz"
        np.savez(tmp, n=self.n, cap=self.cap, gen=self.gen)
        os.replace(tmp, self.meta_path())

    def load_meta(self):
        d = np.load(self.meta_path())
        self.n = int(d["n"]); self.gen[:] = d["gen"]
        self.hashes = {self.packed[i].tobytes() for i in range(self.count())}


# ------------------------------------------------------------------ tensor assembly (shared by main-process inference and child-process training)
def build_X(packed, ch16, field16=None):
    """packed (n, 1276) uint8, ch16 (n, 3, 51, 51) [, field16 (n, 101, 101)] → X (n, 4|5, 101, 101) float32:
    SDF [+ implicit field] + bilinearly upsampled coarse-solution channels (channel order matches sdf, field, nat2 of cnn)."""
    n = len(packed)
    sdf = np.empty((n, HY, HXH), np.float32)
    for i in range(n):
        m = np.unpackbits(packed[i], count=HY * HXH).reshape(HY, HXH).astype(bool)
        sdf[i] = S.sdf_from_mask(m, 0.10)
    return build_X_from_sdf(sdf, ch16, field16)


def build_X_from_sdf(sdf16, ch16, field16=None):
    """For inference: the workers have already computed the SDF (float16), which saves the distance transform in the main process."""
    import torch
    import torch.nn.functional as F
    n = len(sdf16)
    k = 1 + (1 if field16 is not None else 0)
    X = np.empty((n, k + 3, HY, HXH), np.float32)
    X[:, 0] = np.asarray(sdf16, np.float32)
    if field16 is not None:
        X[:, 1] = np.asarray(field16, np.float32)
    c = torch.from_numpy(np.asarray(ch16, np.float32))
    X[:, k:] = F.interpolate(c, size=(HY, HXH), mode="bilinear", align_corners=False).numpy()
    return X


def vae_field_rows(packed, chunk=2000):
    """Packed half-domain masks (n, 1276) → (n, 5151) float16 VAE fields: mirrored to the full domain 101x201, zero-centered
    SDF with bandwidth 0.5 (material < 0), sampled on a 51x101 grid. Identical to fields.vae_fields (the one used in the
    offline study)."""
    from scipy import ndimage as ndi
    n = len(packed)
    out = np.empty((n, VAE_DIM), np.float16)
    rows = np.round(np.linspace(0, 100, 51)).astype(int)
    cols = np.round(np.linspace(0, 200, 101)).astype(int)
    for i in range(n):
        h = np.unpackbits(packed[i], count=HY * HXH).reshape(HY, HXH).astype(bool)
        m = np.concatenate([h[:, ::-1][:, :-1], h], 1)
        if m.any() and not m.all():
            sdf = ndi.distance_transform_edt(~m) - ndi.distance_transform_edt(m)
        else:
            sdf = np.full(m.shape, 1.0 if not m.any() else -1.0) * 50.0
        out[i] = np.clip(sdf * 0.01 / 0.5, -1.0, 1.0)[np.ix_(rows, cols)].ravel()
    return out


# ------------------------------------------------------------------ retraining (separate child process: python online.py retrain ...)
def _split_recent(gen_arr, idx, frac=0.1, lo=64, hi_frac=0.25):
    """Validation set = the newest frac by generation (at least lo, at most hi_frac): early stopping targets the current population, not the old distribution."""
    order = idx[np.argsort(gen_arr[idx], kind="stable")]
    nv = int(min(max(int(frac * len(idx)), lo), max(int(hi_frac * len(idx)), 1)))   # at most 1/4 for validation with small samples
    return order[-nv:], order[:-nv]


def _recency_resample(tr, gen_arr, rng, keep_recent=8000, keep_old=2000):
    """Warm-retraining subset: the newest keep_recent + keep_old random older samples, then a mild time-weighted resampling by generation (recent samples weigh more)."""
    order = tr[np.argsort(gen_arr[tr], kind="stable")]
    if len(order) > keep_recent + keep_old:
        old = order[:-keep_recent]
        order = np.concatenate([rng.choice(old, keep_old, replace=False), order[-keep_recent:]])
    if len(order) == 0:
        return order
    g = gen_arr[order].astype(float)
    w = 0.4 + 0.6 * (g - g.min()) / max(g.max() - g.min(), 1.0)
    w = w / w.sum()
    return rng.choice(order, len(order), replace=True, p=w)


def _train_one(cfg, X, A, tgt, tr, va, warm_state, epochs, patience, lr, seed, threads, phys=None):
    """Train one residual model (with a physics auxiliary head when phys=(Pn, pmask)). Returns (model, xstd, ystd, hist, val metrics)."""
    import torch
    from cppn_moqd.surrogate.cnn import _fit
    torch.set_num_threads(threads)
    xstd = S.Standardizer().fit(A[tr]); ystd = S.Standardizer().fit(tgt[tr])
    An = xstd(A).astype(np.float32); Tn = ystd(tgt).astype(np.float32)
    T_ = lambda arr, idx=None: torch.from_numpy(np.ascontiguousarray(arr if idx is None else arr[idx]))   # noqa: E731
    model = make_model(cfg)
    warm = warm_state is not None
    if warm:
        try:
            model.load_state_dict(warm_state)
        except Exception as e:
            print(f"[retrain] warm start failed ({e}); cold start", flush=True)
            warm = False
    torch.manual_seed(seed)
    fitcfg = dict(lr=lr, wd=cfg["wd"], bs=cfg["bs"], _seed=seed)
    if phys is not None:
        Pn, pm = phys
        physw = cfg["physw"]
    else:
        Pn, pm, physw = np.zeros_like(Tn), np.zeros(len(Tn), np.float32), 0.0
    hist = _fit(model, T_(X), T_(An), T_(Tn), T_(np.ones(len(X), np.float32)), torch.from_numpy(tr), torch.from_numpy(va),
                fitcfg, epochs=epochs, patience=patience, main_is_phys=False, physw=physw,
                Pt=T_(Pn), pm=T_(pm), verbose=False)
    pv = ystd.inv(predict_main(model, T_(X, va), T_(An, va)))
    return model, xstd, ystd, hist, pv, warm


def retrain_main(argv):
    import argparse
    import torch
    p = argparse.ArgumentParser()
    p.add_argument("--prefix", required=True); p.add_argument("--out", required=True)
    p.add_argument("--warm", default=""); p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=4); p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--gen", type=int, default=0)
    p.add_argument("--lr", type=float, default=0.0)   # 0 = 1e-3 for warm retraining / model config value for cold retraining
    p.add_argument("--bd", type=int, default=0); p.add_argument("--uprefix", default=""); p.add_argument("--bd-snap", default="")
    p.add_argument("--mprefix", default="", help="mask reservoir (SUR_BD_MODE=uni)")
    p.add_argument("--cold", action="store_true", help="cold retrain of the physics stream although --warm is given (uni: G stays warm unless SUR_UNI_G_COLD=1)")
    p.add_argument("--gonly", action="store_true", help="uni: train the geometry stream only (P copied from --warm); the G child of the daemon")
    p.add_argument("--ponly", action="store_true", help="uni: train the physics stream only (G kept bitwise from --warm)")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    t0 = time.time()
    meta = np.load(a.prefix + "_meta.npz")
    n, cap = int(meta["n"]), int(meta["cap"])
    cnt = min(n, cap)
    if cnt < 100:
        print(f"[retrain] only {cnt} training designs (< 100): skipped", flush=True)
        sys.exit(2)
    cfg = default_model_cfg()
    packed = np.array(np.load(a.prefix + "_packed.npy", mmap_mode="r")[:cnt])   # read fully into memory first, so the main process is not writing while we read
    ch = np.array(np.load(a.prefix + "_ch.npy", mmap_mode="r")[:cnt])
    fld = np.array(np.load(a.prefix + "_field.npy", mmap_mode="r")[:cnt]) if cfg.get("field") else None
    xs = (np.array(np.load(a.prefix + "_xs.npy", mmap_mode="r")[:cnt])
          if cfg.get("kind") == "uni" and os.path.exists(a.prefix + "_xs.npy") else None)
    aux, y, yc, gen = meta["aux"][:cnt], meta["y"][:cnt], meta["yc"][:cnt], meta["gen"][:cnt]
    yf = meta["yf"][:cnt] if "yf" in meta.files else np.full((cnt, 2), np.nan)
    auxf = meta["auxf"][:cnt] if "auxf" in meta.files else np.full((cnt, N_AUX), np.nan, np.float32)
    warm_d = None
    if a.warm and os.path.exists(a.warm):
        warm_d = torch.load(a.warm, map_location="cpu", weights_only=False)
    cold = warm_d is None or bool(getattr(a, "cold", False))   # --cold: cold retraining of the physics stream (the uni geometry stream still warm-starts from the previous model)
    rng = np.random.RandomState(a.seed + a.gen)
    lr = a.lr if a.lr > 0 else (cfg["lr"] if cold else 1e-3)
    if cfg.get("kind") == "uni":
        _retrain_uni(a, cfg, bd_cfg(), dict(packed=packed, ch=ch, fld=fld, aux=aux, y=y, yc=yc, yf=yf, auxf=auxf, gen=gen, cnt=cnt, xs=xs),
                     warm_d, cold, rng, lr, t0)
        return
    # ---------------- coarse residual model: target = true value − h=0.02 coarse solution; auxiliary head = h=0.01 pixel value − coarse solution (refined designs)
    X = build_X(packed, ch, fld)
    tgt = y - yc
    ptgt = yf - yc
    pok = np.isfinite(ptgt).all(1)
    va, tr_all = _split_recent(gen, np.arange(cnt))
    tr = tr_all if cold else _recency_resample(tr_all, gen, rng)
    pstd = S.Standardizer().fit(ptgt[tr][pok[tr]]) if pok[tr].sum() >= 16 else S.Standardizer().fit(tgt[tr])
    Pn = np.nan_to_num(pstd(np.where(pok[:, None], ptgt, 0.0))).astype(np.float32)
    phys = (Pn, pok.astype(np.float32)) if pok[tr].sum() >= 16 else None
    bcfg = bd_cfg()
    joint = bool(a.bd) and bcfg["mode"] == "cnn" and cfg.get("kind") == "joint"
    bd_info = None
    if joint:
        # rows = verified window ∪ unlabeled buffer; latent targets (half-domain mask Jaccard, coarse log10 C) and anchoring (BD of the current snapshot) on all rows
        t2 = time.time()
        Xb, Ab, gb, ycb, pkb = X, aux, gen, yc, packed
        tmask = np.ones(cnt, np.float32)
        if a.uprefix and os.path.exists(a.uprefix + "_meta.npz"):
            um = np.load(a.uprefix + "_meta.npz")
            un = min(int(um["n"]), int(um["cap"]))
            if un > 0:
                up = np.array(np.load(a.uprefix + "_packed.npy", mmap_mode="r")[:un])
                uch = np.array(np.load(a.uprefix + "_ch.npy", mmap_mode="r")[:un])
                ufl = np.array(np.load(a.uprefix + "_field.npy", mmap_mode="r")[:un]) if fld is not None else None
                Xb = np.concatenate([X, build_X(up, uch, ufl)]); Ab = np.concatenate([aux, um["aux"][:un]])
                del X; X = None                     # dead after concatenation: not freeing it costs the retraining child process about 4 GB extra
                gb = np.concatenate([gen, um["gen"][:un]]); ycb = np.concatenate([yc, um["yc"][:un]])
                pkb = np.concatenate([packed, up]); tmask = np.concatenate([tmask, np.zeros(un, np.float32)])
        nb_ = len(Xb)
        mhalf = np.unpackbits(pkb, axis=1, count=HY * HXH)
        tgt_b = np.concatenate([tgt, np.full((nb_ - cnt, 2), np.nan)])
        Pn_b = np.concatenate([Pn, np.zeros((nb_ - cnt, 2), np.float32)]) if phys is not None else None
        pm_b = np.concatenate([phys[1], np.zeros(nb_ - cnt, np.float32)]) if phys is not None else None
        va_b, tr_b_all = _split_recent(gb, np.arange(nb_))
        if cold:
            tr_b = tr_b_all
        else:
            lab_b = tr_b_all[tmask[tr_b_all] > 0]
            unl_b = tr_b_all[tmask[tr_b_all] == 0]
            tr_lab = _recency_resample(lab_b, gb, rng)          # labeled rows: same distribution and same quota as without the BD branch
            keep_u = _env_int("SUR_BD_UNLAB_TRAIN", 4000)       # unlabeled rows: separate quota, not taken from the labeled rows
            tr_unl = unl_b[np.argsort(gb[unl_b], kind="stable")][-keep_u:] if len(unl_b) else unl_b
            tr_b = np.concatenate([tr_lab, tr_unl]) if len(tr_unl) else tr_lab
            rng.shuffle(tr_b)
        anchor_z = None
        if a.bd_snap and os.path.exists(a.bd_snap):
            snap = torch.load(a.bd_snap, map_location="cpu", weights_only=False)
            scfg = dict(snap["cfg"]); scfg["widths"] = tuple(scfg["widths"]); scfg["blocks"] = tuple(scfg["blocks"])
            smodel = make_model(scfg); smodel.load_state_dict(snap["state"]); smodel.eval()
            if scfg.get("kind") == "joint":
                anchor_z = smodel.latent(torch.from_numpy(Xb)).numpy()
        recon_t = None
        if cfg.get("recon"):                      # reconstruction target (VAE field): the same field as the archive autoencoder, computed from the packed masks
            t_rt = time.time()
            recon_t = vae_field_rows(pkb)
            print(f"[retrain] joint bd: reconstruction targets for {len(pkb)} rows in {time.time() - t_rt:.0f}s", flush=True)
        model, xstd, ystd, hist, pv, warm, va_lab, lat_val = _train_one_joint(
            cfg, Xb, Ab, tgt_b, tmask, tr_b, va_b, None if cold else warm_d["state"], a.epochs, a.patience, lr,
            a.seed + a.gen, a.threads, None if phys is None else (Pn_b, pm_b), mhalf, ycb, anchor_z, bcfg["tag"],
            bcfg["anchor"] if anchor_z is not None else 0.0, recon_target=recon_t)
        va = va_lab
        tr = tr_b[tmask[tr_b] > 0]
        with torch.no_grad():
            zb = model.latent(torch.from_numpy(Xb)).numpy()
        bd_info = dict(mode="cnn", feat=None, pool=cfg.get("lat_pool", 4), hidden=cfg.get("lat_hidden", 256), tag=bcfg["tag"],
                       n=int(nb_), n_unlab=int(nb_ - cnt), n_train_lab=int((tmask[tr_b] > 0).sum()),
                       n_train_unlab=int((tmask[tr_b] == 0).sum()), anchored=anchor_z is not None, val_loss=float(lat_val),
                       epochs_run=len(hist), scale=float(torch.exp(model.log_scale)), z_std=zb.std(0).tolist(),
                       shift=(float(np.linalg.norm(zb - anchor_z, axis=1).mean()) if anchor_z is not None else None),
                       wall=time.time() - t2)
        print(f"[retrain] joint bd: rows {nb_} (unlab {nb_ - cnt}) epochs {len(hist)} lat val {lat_val:.4f} "
              f"scale {bd_info['scale']:.3f} z_std {np.round(zb.std(0), 3).tolist()} shift {bd_info['shift']} "
              f"anchored {anchor_z is not None}", flush=True)
    else:
        model, xstd, ystd, hist, pv, warm = _train_one(cfg, X, aux, tgt, tr, va, None if cold else warm_d["state"],
                                                       a.epochs, a.patience, lr, a.seed + a.gen, a.threads, phys)
    mae_h = np.abs(yc[va] + pv - y[va]).mean(0).tolist()
    mae_c = np.abs(yc[va] - y[va]).mean(0).tolist()
    val_mae_log = [float(v) for v in np.abs(pv - tgt[va]).mean(0)]
    state = dict(state=model.state_dict(), cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                 xstd=xstd.state(), ystd=ystd.state(),
                 n_train=int(len(np.unique(tr))), n_val=int(len(va)), n_phys=int(pok[tr].sum()) if phys else 0,
                 epochs_run=len(hist), warm=warm, gen=a.gen, lr=lr,
                 val_mae_resid_log=val_mae_log, val_mae_hybrid_log=mae_h, val_mae_coarse_log=mae_c,
                 history=[[float(v) for v in h] for h in hist], wall=time.time() - t0, fine=None)
    # ---------------- fine residual model (refined designs only): inputs SDF + implicit field + h=0.01 field channels, target = true value − h=0.01 pixel value
    fmask = np.isfinite(yf).all(1) & np.isfinite(auxf).all(1)
    fidx = np.flatnonzero(fmask)
    if len(fidx) >= _env_int("SUR_FINE_MIN", 300):
        t1 = time.time()
        chf = np.array(np.load(a.prefix + "_chf.npy", mmap_mode="r")[:cnt])[fidx]
        Xf = build_X(packed[fidx], chf, None if fld is None else fld[fidx])
        tgtf = (y - yf)[fidx]
        vaf, trf_all = _split_recent(gen[fidx], np.arange(len(fidx)))
        trf = trf_all if cold else _recency_resample(trf_all, gen[fidx], rng)
        cfg_f = dict(cfg); cfg_f["physw"] = 0.0; cfg_f["kind"] = "arch"
        warm_f = None if (cold or warm_d is None or not warm_d.get("fine")) else warm_d["fine"]["state"]
        mf, xstdf, ystdf, histf, pvf, warmf = _train_one(cfg_f, Xf, auxf[fidx], tgtf, trf, vaf, warm_f,
                                                        a.epochs, a.patience, lr, a.seed + a.gen + 7, a.threads, None)
        yfv, yv = yf[fidx][vaf], y[fidx][vaf]
        state["fine"] = dict(state=mf.state_dict(), cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg_f.items()},
                             xstd=xstdf.state(), ystd=ystdf.state(), n_train=int(len(np.unique(trf))), n_val=int(len(vaf)),
                             epochs_run=len(histf), warm=warmf,
                             val_mae_hybrid_log=np.abs(yfv + pvf - yv).mean(0).tolist(),
                             val_mae_fine_log=np.abs(yfv - yv).mean(0).tolist(),
                             history=[[float(v) for v in h] for h in histf], wall=time.time() - t1)
    # ---------------- BD branch (SUR_BD=1): trained on the frozen pooled features of the new trunk, anchored to the current snapshot; training set = verified window + unlabeled buffer
    state["bd"] = bd_info
    if a.bd and not joint:
        t2 = time.time()
        Xb, gb, ycb, pkb = X, gen, yc, packed
        if a.uprefix and os.path.exists(a.uprefix + "_meta.npz"):
            um = np.load(a.uprefix + "_meta.npz")
            un = min(int(um["n"]), int(um["cap"]))
            if un > 0:
                up = np.array(np.load(a.uprefix + "_packed.npy", mmap_mode="r")[:un])
                uch = np.array(np.load(a.uprefix + "_ch.npy", mmap_mode="r")[:un])
                ufl = np.array(np.load(a.uprefix + "_field.npy", mmap_mode="r")[:un]) if fld is not None else None
                Xb = np.concatenate([X, build_X(up, uch, ufl)]); gb = np.concatenate([gen, um["gen"][:un]])
                ycb = np.concatenate([yc, um["yc"][:un]]); pkb = np.concatenate([packed, up])
        mhalf = np.unpackbits(pkb, axis=1, count=HY * HXH)
        Xb_t = torch.from_numpy(Xb)
        Hp = trunk_pooled(model, Xb_t, bcfg["pool"])
        anchor_z = None
        if a.bd_snap and os.path.exists(a.bd_snap):
            snap = torch.load(a.bd_snap, map_location="cpu", weights_only=False)
            scfg = dict(snap["cfg"]); scfg["widths"] = tuple(scfg["widths"]); scfg["blocks"] = tuple(scfg["blocks"])
            smodel = make_model(scfg); smodel.load_state_dict(snap["state"]); smodel.eval()
            shead = bd_head_cls()(snap["bd"]["feat"], snap["bd"]["hidden"]); shead.load_state_dict(snap["bd"]["head"]); shead.eval()
            with torch.no_grad():
                anchor_z = shead(torch.from_numpy(trunk_pooled(smodel, Xb_t, snap["bd"]["pool"]))).numpy()
        warm_h = None if (warm_d is None or not warm_d.get("bd") or not warm_d["bd"].get("head")) else warm_d["bd"]["head"]
        head, bhist, bval = train_bd_head(Hp, mhalf, ycb, gb, bcfg["tag"], bcfg["epochs"], anchor_z,
                                          bcfg["anchor"] if anchor_z is not None else 0.0, warm_h, a.seed + a.gen + 11,
                                          a.threads, bcfg["hidden"])
        with torch.no_grad():
            zb = head(torch.from_numpy(Hp)).numpy()
        state["bd"] = dict(mode="det", head=head.state_dict(), feat=int(Hp.shape[1]), pool=bcfg["pool"], hidden=bcfg["hidden"],
                           tag=bcfg["tag"], n=int(len(Hp)), n_unlab=int(len(Hp) - len(X)), anchored=anchor_z is not None,
                           val_loss=float(bval), epochs_run=len(bhist), scale=float(torch.exp(head.log_scale)),
                           z_std=zb.std(0).tolist(),
                           shift=(float(np.linalg.norm(zb - anchor_z, axis=1).mean()) if anchor_z is not None else None),
                           wall=time.time() - t2)
        print(f"[retrain] bd: n {len(Hp)} (unlab {len(Hp) - len(X)}) epochs {len(bhist)} val {bval:.4f} "
              f"scale {state['bd']['scale']:.3f} z_std {np.round(zb.std(0), 3).tolist()} "
              f"shift {state['bd']['shift']} anchored {anchor_z is not None} wall {time.time() - t2:.0f}s", flush=True)
    tmp = a.out + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, a.out)
    fmsg = ""
    if state["fine"]:
        fmsg = (f" | fine n {state['fine']['n_train']} val MAE fine-hybrid {np.round(state['fine']['val_mae_hybrid_log'], 4).tolist()}"
                f" fine {np.round(state['fine']['val_mae_fine_log'], 4).tolist()}")
    print(f"[retrain] gen {a.gen} n {cnt} cold {cold} epochs {len(hist)} lr {lr:g} val MAE hybrid {np.round(mae_h, 4).tolist()} "
          f"coarse {np.round(mae_c, 4).tolist()}{fmsg} wall {time.time() - t0:.0f}s", flush=True)


def _retrain_uni(a, cfg, bcfg, R, warm_d, cold, rng, lr, t0):
    """Retraining of the unified network (SUR_BD_MODE=uni), two stages, one checkpoint:
    stage 1 geometry stream (descriptor): rows = verified window ∪ unlabeled buffer ∪ mask reservoir (masks only); loss =
    reconstruction (+ anchoring to the current snapshot's codes for designs the snapshot has seen); warm start from the
    previous version; early stopping on the reconstruction loss of the validation rows (without anchoring).
    stage 2 physics stream (surrogate): rows = verified window (coarse level; with lvl, refined designs also serve as
    fine-level samples); geometry stream frozen.
    Exactly the same code as the offline training in shared_net.py (train_geo / train_phys)."""
    import types
    import torch
    from cppn_moqd.surrogate import fields as J
    from cppn_moqd.surrogate import shared_net as U
    from cppn_moqd.surrogate.shared_net import Tensors, _sdf_stack, predict_phys, train_geo, train_phys
    w = U.parse_uni(cfg["uni"])
    packed, ch, fld, aux, y, yc, yf, auxf, gen, cnt = (R[k] for k in ("packed", "ch", "fld", "aux", "y", "yc", "yf", "auxf", "gen", "cnt"))
    chf = np.array(np.load(a.prefix + "_chf.npy", mmap_mode="r")[:cnt])
    fine_ok = np.isfinite(yf).all(1) & np.isfinite(auxf).all(1)
    Fv, masks = J.vae_fields(packed)
    half = [m[:, 100:] for m in masks]
    D = dict(n=cnt, Y=y.astype(np.float64), Yb=yc.astype(np.float64), Yf=np.where(fine_ok[:, None], yf, np.nan).astype(np.float64),
             aux={"nat2": aux.astype(np.float32), "natf": np.where(fine_ok[:, None], np.nan_to_num(auxf), aux).astype(np.float32)},
             chans={"sdf": _sdf_stack(half, 0.10), "sdf50": _sdf_stack(half, 0.5), "field": fld.astype(np.float32)[:, None],
                    "nat2": ch.astype(np.float32), "natf": np.where(fine_ok[:, None, None, None], chf, 0).astype(np.float32)},
             src=np.ones(cnt, np.int64), fine_ok=fine_ok, gen=gen.astype(np.int32), Fv=Fv, masks=masks)
    del masks
    if w["xs"]:                                     # level-set channel: exact values from the store; rows written before this channel existed (all zeros) get the degraded version
        xs = R.get("xs")
        if xs is None:
            U.ensure_xs(D)
        else:
            xs = xs.astype(np.float16)
            empty = ~np.any(xs.reshape(cnt, -1) != 0, axis=1)
            if empty.any():
                xs[empty] = U.xs_degraded_batch(D["chans"]["field"][empty, 0], D["chans"]["sdf"][empty, 0] < 0)
            D["chans"]["xs"] = xs
    # extra rows for the geometry stream: unlabeled buffer + mask reservoir (packed masks only)
    extra, extra_gen = None, np.zeros(0, np.int32)
    pk_x, gen_x = [], []
    for pre in (a.uprefix, a.mprefix):
        if pre and os.path.exists(pre + "_meta.npz"):
            um = np.load(pre + "_meta.npz")
            un = min(int(um["n"]), int(um["cap"]))
            if un > 0:
                pk_x.append(np.array(np.load(pre + "_packed.npy", mmap_mode="r")[:un])); gen_x.append(um["gen"][:un])
    if pk_x:
        pk_x = np.concatenate(pk_x); gen_x = np.concatenate(gen_x)
        seen = {packed[i].tobytes() for i in range(cnt)}
        keep = np.array([i for i in range(len(pk_x)) if pk_x[i].tobytes() not in seen], int)
        cap_x = _env_int("SUR_UNI_EXTRA_MAX", 20000)
        if len(keep) > cap_x:                       # newest first
            keep = keep[np.argsort(gen_x[keep], kind="stable")][-cap_x:]
        if len(keep):
            Fv_x, masks_x = J.vae_fields(pk_x[keep])
            half_x = [m[:, 100:] for m in masks_x]
            extra = dict(sdf=_sdf_stack(half_x, 0.10), sdf50=_sdf_stack(half_x, 0.5), Fv=Fv_x, masks=masks_x)
            extra_gen = gen_x[keep].astype(np.int32)
            del masks_x
    va, tr_all = _split_recent(gen, np.arange(cnt))
    tr = tr_all if cold else _recency_resample(tr_all, gen, rng)
    sp = dict(train=np.unique(tr), val=va, test=np.zeros(0, int), kind="online")
    T = Tensors(D, "cpu", False, extra)
    model = make_model(cfg)
    init = None
    g_keys = ("G", "lat", "dec", "log_s", "tp_head")
    g_cold_env = os.environ.get("SUR_UNI_G_COLD", "0") == "1"   # train the descriptor from scratch every time (to match the cold-retrained autoencoder of the baseline)
    if warm_d is not None:
        if not cold:
            init = warm_d["state"]
            if g_cold_env:
                init = {k: v for k, v in init.items() if k.split(".")[0] not in g_keys}
        elif not g_cold_env:                                    # physics stream cold, geometry stream warm: the descriptor keeps learning
            init = {k: v for k, v in warm_d["state"].items() if k.split(".")[0] in g_keys}
    anchor = None
    if a.bd_snap and os.path.exists(a.bd_snap) and bcfg["anchor"] > 0:
        snap = torch.load(a.bd_snap, map_location="cpu", weights_only=False)
        if snap["cfg"].get("kind") == "uni":
            sm = make_model(snap["cfg"]); sm.load_state_dict(snap["state"]); sm.eval()
            with torch.no_grad():
                Z_old = sm.encode(T.xg_all())
            g_all = np.concatenate([gen, extra_gen]) if len(extra_gen) else gen
            snap_gen = int(snap.get("bd", {}).get("gen", 10 ** 9))
            m_anchor = g_all <= snap_gen               # anchor only designs that existed when the snapshot was trained; new offspring are free
            anchor = (m_anchor, Z_old, bcfg["anchor"])
            del sm
    ns = types.SimpleNamespace(out=os.path.dirname(os.path.abspath(a.out)), jknn_cache=False)   # sj: kNN graph rebuilt per run, never cached
    t1 = time.time()
    prev_bd = (warm_d or {}).get("bd") or {}
    rounds = int(prev_bd.get("p_rounds_since_g", 0)) + 1          # number of physics-stream retrainings (since the geometry stream was last trained)
    has_g = init is not None and any(k.startswith("G.") for k in init)
    g_is_cold = not has_g                                          # geometry stream from scratch: first model, or SUR_UNI_G_COLD=1
    train_g = g_is_cold or bcfg["g_every"] <= 1 or rounds >= bcfg["g_every"]
    gonly, ponly = bool(getattr(a, "gonly", False)), bool(getattr(a, "ponly", False))
    if gonly:                                                      # daemon geometry-stream child process: train G only, copy P unchanged
        train_g = True
    elif ponly and has_g:                                          # physics-stream child process (daemon mode): G kept bitwise
        train_g = False
    wg = dict(w); wg["ep"] = bcfg["epochs_g_cold"] if g_is_cold else bcfg["epochs_g_warm"]
    steps_per_epoch = max(1, (len(sp["train"]) + T.n_extra) // w["bs"])
    if g_is_cold and bcfg["g_steps_cold"] > 0:                    # step cap for a cold start (40 epochs take 2 hours on the full window)
        wg["ep"] = max(1, min(wg["ep"], int(math.ceil(bcfg["g_steps_cold"] / steps_per_epoch))))
    if not g_is_cold and bcfg["g_steps"] > 0:                     # step budget for a warm start: epochs converted from the current row count
        wg["ep"] = max(wg["ep"], int(math.ceil(bcfg["g_steps"] / steps_per_epoch)))
    prev_steps = 0 if g_is_cold else int(prev_bd.get("g_steps_total", 0))
    if train_g:
        rg = train_geo(model, T, D, sp, wg, a.seed + a.gen, ns, anchor=anchor, init_state=init)
        n_bn = U.recalibrate_bn(model, T, np.arange(T.n), "G")   # exact BatchNorm statistics over all descriptor rows
        g_steps_total = prev_steps + int(rg["epochs_geo"]) * steps_per_epoch
        rounds = 0
    else:                                                          # physics stream only in this round: geometry stream (including BN statistics) kept bitwise
        model.load_state_dict(init, strict=False)
        rg = dict(epochs_geo=0, val_geo=float(prev_bd.get("val_loss", float("nan"))), scale=float(prev_bd.get("scale", 10.0)))
        n_bn = 0
        g_steps_total = prev_steps
    with torch.no_grad():
        Z = model.encode(T.xg_all())
    shift = None if anchor is None else float(np.linalg.norm((Z - anchor[1])[anchor[0]], axis=1).mean()) if anchor[0].any() else None
    z_std = Z[:cnt].std(0).tolist()
    wall_g = time.time() - t1
    print(f"[retrain] uni geometry stream {'trained' if train_g else 'kept'}: rows {T.n} (labelled {cnt}, extra {T.n_extra}) "
          f"epochs {rg['epochs_geo']} steps total {g_steps_total} val {rg['val_geo']:.5f} z_std {np.round(z_std, 3).tolist()} "
          f"shift {shift} anchored {anchor is not None} bn recalibrated {n_bn} {wall_g:.0f}s", flush=True)
    bd_info = dict(mode="uni", feat=None, pool=None, hidden=None, head=None, tag=cfg["uni"], n=int(T.n),
                   n_unlab=int(T.n_extra), anchored=anchor is not None, val_loss=float(rg["val_geo"]),
                   epochs_run=rg["epochs_geo"], scale=float(rg["scale"]), z_std=z_std, shift=shift, wall=wall_g, gen=a.gen,
                   g_trained=bool(train_g), g_steps_total=int(g_steps_total), p_rounds_since_g=int(rounds))
    if gonly:                                                      # checkpoint of the geometry-stream child: everything from the previous model + the new G + descriptor info
        state = dict(warm_d)
        state.update(state=model.state_dict(), gen=a.gen, wall=time.time() - t0, bd=bd_info, gonly=True)
        tmp = a.out + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, a.out)
        print(f"[retrain] uni geometry-only checkpoint gen {a.gen} steps total {g_steps_total} total {time.time() - t0:.0f}s", flush=True)
        return
    t2 = time.time()
    wp = dict(w); wp["ep"] = a.epochs
    st = train_phys(model, T, D, sp, wp, a.seed + a.gen, ns)
    z_va, _ = predict_phys(model, T, st, va, np.zeros(len(va), int))
    pv = st["ystd"].inv(z_va)
    tgt = y - yc
    mae_h = np.abs(yc[va] + pv - y[va]).mean(0).tolist()
    mae_c = np.abs(yc[va] - y[va]).mean(0).tolist()
    val_mae_log = [float(v) for v in np.abs(pv - tgt[va]).mean(0)]
    fine_info = None
    va_f = va[fine_ok[va]]
    if w["lvl"] and len(va_f) >= 8:
        zf, _ = predict_phys(model, T, st, va_f, np.ones(len(va_f), int))
        pf = st["ystd_f"].inv(zf)
        fine_info = dict(n_train=int(fine_ok[sp["train"]].sum()), n_val=int(len(va_f)), epochs_run=st["epochs_phys"],
                         val_mae_hybrid_log=np.abs(yf[va_f] + pf - y[va_f]).mean(0).tolist(),
                         val_mae_fine_log=np.abs(yf[va_f] - y[va_f]).mean(0).tolist(), wall=0.0)
    state = dict(state=model.state_dict(), cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                 xstd=st["xstd"].state(), ystd=st["ystd"].state(), ystd_f=st["ystd_f"].state(),
                 n_train=int(len(sp["train"])), n_val=int(len(va)), n_phys=int(fine_ok[sp["train"]].sum()),
                 epochs_run=st["epochs_phys"], warm=not cold, gen=a.gen, lr=lr,
                 val_mae_resid_log=val_mae_log, val_mae_hybrid_log=mae_h, val_mae_coarse_log=mae_c,
                 history=[], wall=time.time() - t0, fine=fine_info, bd=bd_info)
    tmp = a.out + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, a.out)
    fmsg = "" if fine_info is None else (f" | fine n {fine_info['n_train']} val MAE fine-hybrid "
                                         f"{np.round(fine_info['val_mae_hybrid_log'], 4).tolist()} fine {np.round(fine_info['val_mae_fine_log'], 4).tolist()}")
    print(f"[retrain] uni gen {a.gen} n {cnt} cold {cold} epochs {st['epochs_phys']} lr {lr:g} val MAE hybrid {np.round(mae_h, 4).tolist()} "
          f"coarse {np.round(mae_c, 4).tolist()}{fmsg} | physics {time.time() - t2:.0f}s total {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ main-process object
def _kendall(a, b):
    from scipy.stats import kendalltau
    if len(a) < 8:
        return float("nan")
    t = kendalltau(a, b).correlation
    return float(t) if np.isfinite(t) else float("nan")


class HybridSurrogate:
    def __init__(self, workdir):
        import torch
        self.dir = workdir
        self.retrain_every = _env_int("SUR_RETRAIN", 5)
        self.cold_every = _env_int("SUR_COLD_EVERY", 8)
        self.min_train = _env_int("SUR_MIN_TRAIN", 800)
        self.epochs_warm = _env_int("SUR_EPOCHS_WARM", 8)
        self.epochs_cold = _env_int("SUR_EPOCHS_COLD", 60)
        self.tau_min = _env_float("SUR_TAU_MIN", 0.85)
        self.lam = _env_float("SUR_LAMBDA", 0.5)          # pessimistic margin for front candidates = λ·rolling MAE
        self.n_audit = _env_int("SUR_AUDIT", 10)
        self.n_unc = _env_int("SUR_UNCERTAIN", 20)
        self.max_front = _env_int("SUR_MAX_FRONT", 60)
        self.max_cell = _env_int("SUR_MAX_CELL", 60)      # per-generation cap on "cell entrant" verifications
        self.val_fixed = _env_int("SUR_VAL_FIXED", 0)    # >0: fixed number of verifications per generation (identical FEA budget across paired runs)
        self.cell_cap = _env_int("V2_REFS_P", 30) + 1      # max elites per cell (p+1)
        self.max_val = _env_int("SUR_MAX_VAL", 250)
        self.train_threads = _env_int("SUR_TRAIN_THREADS", 16)
        torch.set_num_threads(_env_int("SUR_THREADS", 8))
        self.store = Store(os.path.join(workdir, "sur_store"), _env_int("SUR_WINDOW", 20000))
        self.model, self.xstd, self.ystd = None, None, None
        self.model_f, self.xstd_f, self.ystd_f = None, None, None   # fine residual model (designs refined to h=0.01)
        self.use_field = False
        self.version, self.active = 0, False
        self.active_f = np.zeros(2, bool)
        self.active_t = np.zeros(2, bool)           # per-objective activation (Cs, Ct): the residual model is used for whichever objective it predicts better
        self.n_retrain, self.last_retrain_gen = 0, -10 ** 9
        self.n_dropped = {}                        # number of candidates cut by SUR_MAX_VAL (per category)
        self.child, self.child_gen, self.child_cold = None, None, False
        self.gchild, self.gchild_gen, self.last_g_gen, self.g_version = None, None, -10 ** 9, 0     # daemon geometry-stream child process (uni)
        self.g_daemon_every = _env_int("SUR_UNI_G_DAEMON_EVERY", 10)
        self.roll = deque(maxlen=_env_int("SUR_ROLL", 5))   # verification pairs of recent generations (yc, pred_h, y)
        self.roll_f = deque(maxlen=_env_int("SUR_ROLL", 5))  # refined designs: (fine, fine_h, y)
        self.rng = np.random.RandomState(_env_int("SUR_SEED", 0))
        # dedicated random stream for the unlabeled buffer: it must not consume the verification stream (audit/front/entrants/fill), otherwise a SUR_BD=1 run
        # would draw different audit and fill designs than the SUR_BD=0 control with the same seed from the first generation on, breaking the paired comparison.
        self.urng = np.random.RandomState(_env_int("SUR_SEED", 0) + 7919)
        # dedicated random stream for the random fill of the fixed budget (SUR_VAL_FIXED): whether to fill and from how large a pool differ between runs (permutation consumption depends on
        # the pool size); using self.rng would shift the audit/front/entrant sampling of every later generation between the paired runs.
        self.brng = np.random.RandomState(_env_int("SUR_SEED", 0) + 104729)
        self.model_path = os.path.join(workdir, "surrogate.pt")
        self.new_model_path = os.path.join(workdir, "surrogate_new.pt")
        self.new_g_path = os.path.join(workdir, "surrogate_gnew.pt")
        # BD branch (SUR_BD=1): unlabeled offspring buffer, branch of the newest model (bd_cur), frozen snapshot (bd_snap: unchanged between two reassignments)
        self.bdc = bd_cfg()
        self.ustore = Store(os.path.join(workdir, "sur_ustore"), self.bdc["unlab_cap"]) if self.bdc["on"] else None
        self.mstore = (MaskStore(os.path.join(workdir, "sur_mstore"), self.bdc["reservoir_cap"])
                       if (self.bdc["on"] and self.bdc["mode"] == "uni" and self.bdc["reservoir"]) else None)
        self.uni = False                            # current model is the unified network (kind=uni): physics stream gives the residual, geometry stream the descriptor
        self.ystd_f = None
        self.bd_cur, self.bd_snap, self.model_cfg, self.bd_swaps = None, None, None, 0
        self.bd_snap_path = os.path.join(workdir, "bd_snapshot.pt")
        self.log_f = open(os.path.join(workdir, "sur_log.txt"), "a")
        if self.log_f.tell() == 0:
            self.log_f.write("# gen n_off n_gate n_coarse_fail n_sur n_val_front n_val_cell n_val_unc n_val_audit "
                             "n_val_total n_val_feas mae_c_cs mae_c_ct mae_h_cs mae_h_ct tau_h_cs tau_h_ct "
                             "active version n_train t_cheap t_predict t_fea t_total n_nat2 n_refined n_memo "
                             "active_f mae_f_cs mae_f_ct mae_fh_cs mae_fh_ct\n")
        self.pairs_f = open(os.path.join(workdir, "sur_pairs.txt"), "a")
        if self.pairs_f.tell() == 0:
            self.pairs_f.write("# gen key kind active log10Cs_c log10Ct_c log10Cs_pred log10Ct_pred log10Cs_true "
                               "log10Ct_true bd1 bd2 policy_cell refined level\n")
        self.train_log = os.path.join(workdir, "sur_train_log.jsonl")

    # ---- model ---------------------------------------------------------------
    def _load_model(self, path):
        import torch
        d = torch.load(path, map_location="cpu", weights_only=False)
        cfg = dict(d["cfg"]); cfg["widths"] = tuple(cfg["widths"]); cfg["blocks"] = tuple(cfg["blocks"])
        if cfg.get("pools"):
            cfg["pools"] = tuple(cfg["pools"])
        m = make_model(cfg)
        m.load_state_dict(d["state"]); m.eval()
        self.model = m
        self.model_cfg = cfg
        self.bd_cur = d.get("bd")
        self.use_field = bool(cfg.get("field", False))
        self.xstd = S.Standardizer.from_state(d["xstd"]); self.ystd = S.Standardizer.from_state(d["ystd"])
        self.model_f = None
        self.uni = cfg.get("kind") == "uni"
        if self.uni:                                 # unified network: the fine level is served by the same physics stream (lvl), no second model
            self.ystd_f = S.Standardizer.from_state(d["ystd_f"]) if d.get("ystd_f") else None
            return d
        if d.get("fine"):
            cf = dict(d["fine"]["cfg"]); cf["widths"] = tuple(cf["widths"]); cf["blocks"] = tuple(cf["blocks"])
            mf = make_model(cf); mf.load_state_dict(d["fine"]["state"]); mf.eval()
            self.model_f = mf
            self.xstd_f = S.Standardizer.from_state(d["fine"]["xstd"]); self.ystd_f = S.Standardizer.from_state(d["fine"]["ystd"])
        return d

    def predict(self, payloads):
        """→ (yc, pred_h, resid_std, fine): L1 coarse log10 (n,2); blended residual-model prediction log10 (n,2) (= yc without
        a model); sum of absolute standardized residuals (n,) as the disagreement signal; fine = log10 of the h=0.01 value
        after L1.5 refinement (nan where not refined)."""
        import torch
        n = len(payloads)
        yc = np.array([[np.log10(p["coarse"]["cs"]), np.log10(p["coarse"]["ct"])] for p in payloads], float).reshape(n, 2)
        fine = np.array([[np.log10(p["coarse"]["cs_fine"]), np.log10(p["coarse"]["ct_fine"])] if p["coarse"].get("refined")
                         else [np.nan, np.nan] for p in payloads], float).reshape(n, 2)
        fine_h = fine.copy()                              # prediction of the fine residual model (= fine without a model)
        if self.model is None or n == 0:
            return yc, yc.copy(), np.zeros(n), fine, fine_h
        if self.uni:
            return self._predict_uni(payloads, yc, fine, fine_h)
        X = build_X_from_sdf([p["sdf"] for p in payloads], [p["coarse"]["ch"] for p in payloads],
                             [p["field"] for p in payloads] if self.use_field else None)
        A = self.xstd(np.stack([aux_of(p["coarse"]) for p in payloads])).astype(np.float32)
        z = predict_main(self.model, torch.from_numpy(X), torch.from_numpy(A), bs=128)
        ph = yc + self.ystd.inv(z)
        bad = ~np.isfinite(ph).all(1)                     # numerically invalid predictions fall back to the plain coarse solution
        if bad.any():
            ph[bad] = yc[bad]; z = np.where(bad[:, None], 0.0, z)
        if self.model_f is not None:
            ri = [j for j, p in enumerate(payloads) if p["coarse"].get("fine") is not None]
            if ri:
                Xf = build_X_from_sdf([payloads[j]["sdf"] for j in ri], [payloads[j]["coarse"]["fine"]["ch"] for j in ri],
                                      [payloads[j]["field"] for j in ri] if self.use_field else None)
                Af = self.xstd_f(np.stack([aux_of(payloads[j]["coarse"]["fine"]) for j in ri])).astype(np.float32)
                zf = predict_main(self.model_f, torch.from_numpy(Xf), torch.from_numpy(Af), bs=128)
                pfh = fine[ri] + self.ystd_f.inv(zf)
                okf = np.isfinite(pfh).all(1)
                fine_h[np.array(ri)[okf]] = pfh[okf]
        return yc, ph, np.abs(z).sum(1), fine, fine_h

    # ---- unified network (SUR_BD_MODE=uni) -----------------------------------
    @staticmethod
    def _payload_dataset(payloads):
        """List of payloads → the minimal data dict needed by shared_net.Tensors (channels only; no true values/masks/fields)."""
        n = len(payloads)
        z3 = np.zeros((3, CH, CH), np.float16)
        sdf = np.stack([np.asarray(p["sdf"], np.float32) for p in payloads])[:, None]
        sdf50 = np.stack([np.asarray(p["sdf50"], np.float32) if p.get("sdf50") is not None else S.sdf_from_mask(
            np.unpackbits(p["packed"], count=HY * HXH).reshape(HY, HXH).astype(bool), 0.5) for p in payloads])[:, None]
        fld = np.stack([np.asarray(p["field"], np.float32) if p.get("field") is not None else np.zeros((HY, HXH), np.float32)
                        for p in payloads])[:, None]
        ch = np.stack([np.asarray(p["coarse"]["ch"], np.float32) if p.get("coarse") is not None else z3 for p in payloads])
        chf = np.stack([np.asarray(p["coarse"]["fine"]["ch"], np.float32)
                        if (p.get("coarse") is not None and p["coarse"].get("fine") is not None) else z3 for p in payloads])
        fine_ok = np.array([p.get("coarse") is not None and p["coarse"].get("fine") is not None for p in payloads], bool)
        from cppn_moqd.surrogate.shared_net import xs_degraded_batch
        xs = np.stack([np.asarray(p["xs"], np.float16) if p.get("xs") is not None
                       else xs_degraded_batch(fld[i:i + 1, 0], sdf[i:i + 1, 0] < 0)[0] for i, p in enumerate(payloads)])
        return dict(n=n, chans=dict(sdf=sdf, sdf50=sdf50, field=fld, nat2=ch, natf=chf, xs=xs), Fv=np.zeros((n, 1), np.float32),
                    masks=np.zeros((n, 1, 1), bool), fine_ok=fine_ok)

    def _uni_level(self, T, payloads, rows, level):
        """Standardized residual prediction (and scale) of the physics stream at one level: rows are payload indices (long tensor), level 0 = h=0.02, 1 = h=0.01."""
        import torch
        m = self.model
        lv = torch.full((len(rows),), int(level), dtype=torch.long)
        x, wm = T.xp(rows, lv, m.lvl, m.dual, getattr(m, "xs", False))
        gm = m.G(T.xg(rows)) if m.fuse is not None else None
        src = [payloads[int(i)]["coarse"] if level == 0 else payloads[int(i)]["coarse"]["fine"] for i in rows]
        aux = torch.from_numpy(self.xstd(np.stack([aux_of(c) for c in src])).astype(np.float32))
        if m.lvl:
            oh = torch.tensor([[1.0, 0.0]] if level == 0 else [[0.0, 1.0]]).expand(len(rows), -1)
            aux = torch.cat([aux, oh], 1)
        out, ph, b = m.phys_forward(x, aux, gm, wm if m.di is not None else None)
        return out.numpy(), (None if b is None else b.numpy())

    def _predict_uni(self, payloads, yc, fine, fine_h):
        import torch
        from cppn_moqd.surrogate.shared_net import Tensors
        n = len(payloads)
        self.model.eval()
        with torch.no_grad():
            T = Tensors(self._payload_dataset(payloads), "cpu", False)
            zs, bs_ = [], []
            for i in range(0, n, 128):
                z, b = self._uni_level(T, payloads, torch.arange(i, min(n, i + 128)), 0)
                zs.append(z); bs_.append(b)
            z = np.concatenate(zs)
            b = None if bs_[0] is None else np.concatenate(bs_)
            ph = yc + self.ystd.inv(z)
            bad = ~np.isfinite(ph).all(1)
            if bad.any():
                ph[bad] = yc[bad]; z = np.where(bad[:, None], 0.0, z)
            ri = [j for j, p in enumerate(payloads) if p["coarse"].get("fine") is not None]
            if ri and self.model.lvl and self.ystd_f is not None:
                zf, _ = self._uni_level(T, payloads, torch.tensor(ri, dtype=torch.long), 1)
                pfh = fine[ri] + self.ystd_f.inv(zf)
                okf = np.isfinite(pfh).all(1)
                fine_h[np.array(ri)[okf]] = pfh[okf]
        sig = np.abs(z).sum(1)
        if b is not None and os.environ.get("SUR_UNC_SIGNAL", "resid") == "scale":   # scale head as the disagreement signal (default is still the residual magnitude)
            sig = b.sum(1)
        self.last_scale = None if b is None else np.asarray(b, np.float64) * np.asarray(self.ystd.std, np.float64)[None, :]   # Laplace scale, log10 units (used by EHVI)
        return yc, ph, sig, fine, fine_h

    def bd_calibrate_uni(self, payloads, recal=True, warp=False, weights=None):
        """Calibrate the candidate on the archive elites before adoption (uni): (1) exact recomputation of the geometry-stream
        BatchNorm (one pass, momentum None), since after retraining the running statistics come from the reservoir rows, in
        which the elites are only a corner, so their codes are squeezed into part of [0,1]^2; (2) optional per-axis rank warp
        (descriptor_warp.fit on the logits of the elites), which makes the marginals of the elites uniform and occupies the
        most cells. Both change only the snapshot copy, the online model is unaffected. Returns dict(n, z_std_before, z_std_after)."""
        import torch
        from cppn_moqd.surrogate.shared_net import recalibrate_bn
        pl_idx = [i for i, p in enumerate(payloads) if p is not None and p.get("sdf") is not None]
        pl = [payloads[i] for i in pl_idx]
        if self.bd_snap is None or self.bd_snap.get("mode") != "uni" or len(pl) < 16:
            return None
        wv = None if weights is None else np.asarray(weights, np.float64)[pl_idx]     # map mass per design (e.g. feasible-weighted)
        d = self._payload_dataset(pl)["chans"]
        X = torch.from_numpy(np.concatenate([d["sdf"], d["sdf50"]], 1).astype(np.float32))
        m = self.bd_snap["model"]
        z0 = m.encode(X)
        info = dict(n=int(len(pl)), z_std_before=np.round(z0.std(0), 3).tolist())
        if recal:
            class _XG:
                def __init__(self, x):
                    self.x, self.dev = x, x.device

                def xg(self, r):
                    return self.x[r].float()
            recalibrate_bn(m, _XG(X), np.arange(len(X)), "G")
        self.bd_snap["warp"] = None
        if warp:                                       # 1: per-axis rank warp; 2: 2-D triangular (Knothe-Rosenblatt) transport, elites jointly uniform
            from cppn_moqd.surrogate import descriptor_warp as BW
            z1 = m.encode(X)
            kind = os.environ.get("SUR_BD_WARP_KIND", "kr" if int(warp) >= 2 else "rank")
            self.bd_snap["warp"] = BW.fit_any(BW.logit(z1), kind=kind, delta=_env_float("SUR_BD_WARP_DELTA", 0.005), w=wv)
            info["warp"] = kind
            info["weighted"] = wv is not None
        z2 = self.bd_latent_X(X.numpy())
        info["z_std_after"] = np.round(np.asarray(z2).std(0), 3).tolist()
        return info

    def has_fine(self):
        """Whether fine-level prediction is available: a second model, or the level-conditioned physics stream of the unified network."""
        return self.model_f is not None or (self.uni and self.model is not None and getattr(self.model, "lvl", False)
                                            and self.ystd_f is not None)

    def bd_add_masks(self, payloads, gen):
        """Mask reservoir (uni): half-domain masks of every successfully decoded offspring of this generation (including gate-infeasible ones)."""
        if getattr(self, "mstore", None) is None:
            return 0
        return sum(int(self.mstore.add(p["packed"], gen)) for p in payloads if p is not None and p.get("packed") is not None)

    # ---- behavior descriptor (SUR_BD=1) --------------------------------------
    def bd_available(self):
        return self.bdc["on"] and self.bd_cur is not None and self.model is not None

    def bd_ready(self):
        """Whether the descriptor of the newest model can become the snapshot (same test as bd_swap): for uni with g_min_steps > 0
        by the cumulative training steps of the geometry stream (spreading is ensured by the calibration at adoption),
        otherwise by the z_std threshold."""
        if not self.bd_available():
            return False
        b = self.bd_cur
        need = int(self.bdc.get("g_min_steps", 0)) if b.get("mode") == "uni" else 0
        if need > 0:
            return int(b.get("g_steps_total", 0)) >= need
        return min(b.get("z_std") or [0.0, 0.0]) >= _env_float("SUR_BD_ZSTD_MIN", 0.08)

    def bd_swap(self):
        """Freeze the newest model (trunk + BD branch) as the BD snapshot (called at archive reassignment). Returns whether it was
        swapped. Acceptance: the latent space must not collapse (enough standard deviation on both axes), and the latent
        validation loss must not be much worse than that of the current snapshot; otherwise the old snapshot is kept."""
        import copy
        import torch
        if not self.bd_available():
            return False
        b = self.bd_cur
        zs = min(b.get("z_std") or [0.0, 0.0])
        floor = _env_float("SUR_BD_ZSTD_MIN", 0.08)   # swapping before the latent codes have spread would squeeze the whole archive into a few cells
        need = int(self.bdc.get("g_min_steps", 0)) if b.get("mode") == "uni" else 0
        if need > 0:                                   # uni: ready = cumulative training steps of the geometry stream (spreading is left to the calibration at adoption)
            if int(b.get("g_steps_total", 0)) < need:
                print(f"[bd] snapshot not adopted: geometry stream trained {int(b.get('g_steps_total', 0))} steps < {need}", flush=True)
                return False
        elif zs < floor:
            print(f"[bd] snapshot not adopted: latent still narrow (min z_std {zs:.3f} < {floor})", flush=True)
            return False
        if self.bd_snap is not None:
            prev = self.bd_snap["bd"].get("val_loss")
            cur = b.get("val_loss")
            tol = _env_float("SUR_BD_VAL_TOL", 1.5)
            if prev is not None and cur is not None and cur > tol * prev:
                print(f"[bd] snapshot rejected: latent validation loss {cur:.4f} > {tol}x the snapshot's {prev:.4f}",
                      flush=True)
                return False
        head = None
        if self.bd_cur.get("head"):
            head = bd_head_cls()(self.bd_cur["feat"], self.bd_cur["hidden"])
            head.load_state_dict(self.bd_cur["head"]); head.eval()
        self.bd_snap = dict(model=copy.deepcopy(self.model).eval(), head=head, version=self.version, pool=self.bd_cur.get("pool"),
                            cfg=self.model_cfg, bd=self.bd_cur, mode=self.bd_cur.get("mode", "det"), warp=None)
        self.bd_swaps += 1
        # swap only the in-memory snapshot. The caller writes it to disk after the two adoption tests (_save_bd_snap(backup=True)): earlier this wrote to disk first,
        # and a concurrent retraining child process could read --bd-snap during the tests (minutes) and anchor to a candidate that might then be rejected.
        return True

    def _save_bd_snap(self, backup=False):
        """Make the snapshot file on disk match memory (called after the adoption tests): None deletes the file, so a resume does
        not load a rejected candidate. backup=True (at adoption): the old file is first renamed to .prev, so it can be restored
        if a problem shows up only after the swap."""
        import torch
        if self.bd_snap is None:
            if os.path.exists(self.bd_snap_path):
                os.remove(self.bd_snap_path)
            return
        sn = self.bd_snap
        tmp = self.bd_snap_path + ".tmp"
        torch.save(dict(state=sn["model"].state_dict(),
                        cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in sn["cfg"].items()},
                        bd=sn["bd"], version=sn["version"], swaps=self.bd_swaps, warp=sn.get("warp")), tmp)
        if backup and os.path.exists(self.bd_snap_path):
            try:
                os.replace(self.bd_snap_path, self.bd_snap_path + ".prev")
            except OSError:
                pass
        os.replace(tmp, self.bd_snap_path)

    def bd_polish(self, X, recon_t, anchor_z=None, epochs=10, anchor_w=1.0, seed=0):
        """At reassignment, fine-tune the descriptor head and decoder of the snapshot on the current archive elites (shared trunk,
        private path, all surrogate heads frozen). The incumbent autoencoder is trained exactly on the elites at every
        reassignment, while the joint descriptor has only been trained on the verified window + unlabeled offspring, so it
        does not separate the elites; this step lets the candidate first see the designs it has to organize. Loss:
        reconstruction (the same field as in training) + the coverage terms of the tag + light anchoring to the current
        positions of the elites (at first adoption this is the autoencoder's map, so the switch barely moves anything).
        Changes only the snapshot copy, the online model is unaffected."""
        import torch
        import torch.nn.functional as F
        from cppn_moqd.surrogate.descriptor_net import latent_losses, parse_config
        if self.bd_snap is None or self.bd_snap.get("mode") != "cnn":
            return None
        m = self.bd_snap["model"]
        if getattr(m, "dec", None) is None:
            return None                            # without a decoder (old tags without reconstruction) there is nothing to fine-tune
        _, w, _, _ = parse_config("cnn_" + self.bdc["tag"])
        m.eval()
        Xt = torch.from_numpy(np.asarray(X, np.float32))
        with torch.no_grad():
            Hf = torch.cat([m.pooled(m._for_latent(m.trunk(Xt[i:i + 256])), Xt[i:i + 256], None)
                            for i in range(0, len(Xt), 256)])
        Rt = torch.from_numpy(np.asarray(recon_t, np.float32))
        At = None if anchor_z is None else torch.from_numpy(np.asarray(anchor_z, np.float32))
        opt = torch.optim.Adam(list(m.lat.parameters()) + list(m.dec.parameters()), lr=5e-4)
        w_lat = dict(w); w_lat.update(metric=0.0, decor=0.0)
        rng = np.random.RandomState(seed)
        n_ = len(Hf)
        m.lat.train(); m.dec.train()
        last = None
        for ep in range(int(epochs)):
            perm = rng.permutation(n_)
            tot, nb = 0.0, 0
            for b in range(0, n_, 256):
                idx = torch.from_numpy(perm[b:b + 256])
                if len(idx) < 16:
                    continue
                opt.zero_grad(set_to_none=True)
                z, _kl = m._squash(m._head(Hf[idx]))
                zn_ = float(getattr(m, "zn", 0.0) or 0.0)      # decoder input jitter: the same as in training (tag zn)
                zd = z + torch.randn_like(z) * zn_ if zn_ > 0 else z
                loss = max(float(w.get("recon", 1.0)), 1.0) * F.mse_loss(m.dec(zd), Rt[idx])
                lat_l, _ = latent_losses(z, None, torch.zeros(len(idx), 2), m.log_scale, w_lat)
                loss = loss + lat_l
                if At is not None and anchor_w > 0:
                    loss = loss + anchor_w * ((z - At[idx]) ** 2).sum(1).mean()
                loss.backward(); opt.step()
                tot += float(loss.detach()); nb += 1
            last = tot / max(nb, 1)
        # BatchNorm recalibration: running statistics cannot converge in a few fine-tuning steps, and eval mode would flatten the codes with stale statistics (z_std down to 0.006 in a unit test).
        # recompute the statistics once over all elites as a cumulative average (momentum=None), so the eval statistics equal the distribution of these elites.
        bns = [mod for mod in list(m.lat.modules()) + list(m.dec.modules()) if isinstance(mod, torch.nn.modules.batchnorm._BatchNorm)]
        if bns:
            moms = [bn.momentum for bn in bns]
            for bn in bns:
                bn.reset_running_stats(); bn.momentum = None
            m.lat.train(); m.dec.train()
            with torch.no_grad():
                # all elites in one pass: exact statistics (a chunked momentum=None average weights the short last chunk like a full one; with a 1-row last chunk
                # BatchNorm1d raises in training mode, so n % 512 == 1 would crash the whole run). The decoder BN is recomputed on the same codes.
                if n_ >= 2:
                    zr, _ = m._squash(m._head(Hf))
                    m.dec(zr)
            for bn, mo in zip(bns, moms):
                bn.momentum = mo
        m.eval()
        with torch.no_grad():
            zf = m._squash(m._head(Hf))[0].numpy()
        return dict(n=int(n_), epochs=int(epochs), final_loss=round(last, 4) if last is not None else None,
                    z_std=[round(float(v), 3) for v in zf.std(0)], bn_recalibrated=len(bns))

    def _load_bd_snap(self):
        import torch
        if not os.path.exists(self.bd_snap_path):
            return False
        d = torch.load(self.bd_snap_path, map_location="cpu", weights_only=False)
        cfg = dict(d["cfg"]); cfg["widths"] = tuple(cfg["widths"]); cfg["blocks"] = tuple(cfg["blocks"])
        m = make_model(cfg); m.load_state_dict(d["state"]); m.eval()
        head = None
        if d["bd"].get("head"):
            head = bd_head_cls()(d["bd"]["feat"], d["bd"]["hidden"]); head.load_state_dict(d["bd"]["head"]); head.eval()
        self.bd_snap = dict(model=m, head=head, version=d["version"], pool=d["bd"]["pool"], cfg=cfg, bd=d["bd"],
                            mode=d["bd"].get("mode", "det"), warp=d.get("warp"))
        self.bd_swaps = int(d.get("swaps", 1))
        return True

    def bd_latent_X(self, X):
        import torch
        Xt = torch.from_numpy(np.asarray(X, np.float32))
        if self.bd_snap["mode"] == "uni":           # geometry stream: X = (n, 2, 101, 101) SDFs with bandwidth 0.10 / 0.5
            Z = self.bd_snap["model"].encode(Xt).astype(float)
            W = self.bd_snap.get("warp")
            if W is not None:                        # per-axis rank warp fitted on the elites at adoption (descriptor_warp): spreads the elites over [0,1]^2
                from cppn_moqd.surrogate import descriptor_warp as BW
                Z = BW.apply_any(W, BW.logit(Z))
            return Z
        if self.bd_snap["mode"] == "cnn":
            return self.bd_snap["model"].latent(Xt).numpy().astype(float)
        Hp = trunk_pooled(self.bd_snap["model"].net if hasattr(self.bd_snap["model"], "net") else self.bd_snap["model"], Xt, self.bd_snap["pool"])
        with torch.no_grad():
            return self.bd_snap["head"](torch.from_numpy(Hp)).numpy().astype(float)

    def bd_latent(self, payloads):
        """Snapshot BD: payloads (sdf/field, coarse-solution channels; zero channels where the coarse solution failed, rare) → (n, 2)."""
        n = len(payloads)
        if n == 0:
            return np.zeros((0, 2))
        if self.bd_snap["mode"] == "uni":
            d = self._payload_dataset(payloads)["chans"]
            return self.bd_latent_X(np.concatenate([d["sdf"], d["sdf50"]], 1))
        ch = [p["coarse"]["ch"] if p.get("coarse") is not None else np.zeros((3, CH, CH), np.float16) for p in payloads]
        snap_field = bool(self.bd_snap["cfg"].get("field", False))   # use the snapshot's own config, not that of the current residual model
        X = build_X_from_sdf([p["sdf"] for p in payloads], ch, [p["field"] for p in payloads] if snap_field else None)
        return self.bd_latent_X(X)

    def bd_add_unlabelled(self, payloads, gen):
        """Random (unverified) offspring go to the unlabeled buffer, used only to train the BD branch (not used for memoization)."""
        if self.ustore is None or not payloads:
            return 0
        k = min(self.bdc["unlab"], len(payloads))
        pick = self.urng.choice(len(payloads), k, replace=False)
        return sum(int(self.ustore.add(payloads[i], np.nan, np.nan, gen)) for i in pick)

    # ---- verification set ----------------------------------------------------
    def choose_validation(self, idx_sur, idx_fail, pred_used, resid, packed, cells, front_F, gen, cell_members=None, cell_masks=None, cand_masks=None):
        """idx_sur: indices of the individuals with surrogate values (aligned with pred_used/resid/packed/cells: item j belongs
        to idx_sur[j]).
        cell_members: cell → array of log10 (Cs, Ct) of the current elites of that cell (None = old rule: one offspring of
        this generation per cell).
        Returns dict(kind → list of genome indices), groups mutually exclusive, total ≤ SUR_MAX_VAL."""
        chosen, kinds = set(), {}
        kinds["coarse_fail"] = list(idx_fail)
        chosen.update(idx_fail)
        m = len(idx_sur)
        # draw the random audit first (before any other rule): then it is an unbiased sample of the surrogate-valued individuals, which the accuracy reported in the paper relies on.
        # drawing from what is left after the front/entrant/disagreement rules would only sample the "easy tail".
        na = min(self.n_audit, m)
        audit = [idx_sur[j] for j in self.rng.choice(m, na, replace=False)] if na else []
        kinds["audit"] = list(audit)
        chosen.update(audit)
        margin = self.lam * self._mae_for_margin()
        q = pred_used - margin[None, :] if m else np.zeros((0, 2))
        # near-duplicate gate: with SUR_TWIN_JACCARD > 0, offspring whose mask Jaccard with a current member of their cell is >= the threshold take no
        # cell entrant slots and no near-miss fill slots (front slots unaffected): in a 3000-generation archive 56 % of the members have a twin >= 0.9 in the same cell.
        twin_thr = _env_float("SUR_TWIN_JACCARD", 0.0)
        _twin_cache = {}
        _cm = cand_masks if cand_masks is not None else packed      # candidate masks: packed like cell_masks (the main loop passes the right half of the 51x101 decoded field)

        def _is_twin(j):
            if twin_thr <= 0 or cell_masks is None:
                return False
            if j in _twin_cache:
                return _twin_cache[j]
            M = cell_masks.get(cells[j])
            r = False
            if M is not None and len(M):
                a = np.unpackbits(np.asarray(_cm[j], np.uint8)).astype(np.float32)
                B = np.unpackbits(np.asarray(M, np.uint8), axis=1).astype(np.float32)
                n = min(a.shape[0], B.shape[1]); a = a[:n]; B = B[:, :n]
                inter = B @ a; union = B.sum(1) + a.sum() - inter
                r = bool((inter / np.maximum(union, 1.0)).max() >= twin_thr)
            _twin_cache[j] = r
            return r
        self.twin_stats = dict(cell_twins=0, miss_twins=0)
        # 1. front candidates: pessimistic values non-dominated by the current front
        cand = []
        if m:
            if front_F is None or len(front_F) == 0:
                cand = list(range(m))
            else:
                FL = np.log10(np.maximum(front_F, 1e-12))
                for j in range(m):
                    dom = (FL <= q[j]).all(1) & (FL < q[j]).any(1)
                    if not dom.any():
                        cand.append(j)
        policy = os.environ.get("SUR_VAL_POLICY", "margin")
        if policy == "ehvi" and m:
            # front slots ranked by expected hypervolume improvement (per-design Laplace scale of the surrogate as the predictive distribution), deduplicated at Hamming distance >= 40 bits, SUR_FRONT_SLOTS slots
            FL = np.log10(np.maximum(front_F, 1e-12)) if (front_F is not None and len(front_F)) else None
            ls = getattr(self, "last_scale", None)
            sc = ls if (ls is not None and len(ls) == m) else np.broadcast_to(self._mae_for_margin(), (m, 2))
            e = ehvi_mc(pred_used, np.maximum(sc, 1e-4), FL, self.rng, n_samples=_env_int("SUR_EHVI_SAMPLES", 32))
            # the candidates the surrogate is least sure about are excluded from the front ranking: their EHVI is an "exploration bonus", and the verified
            # non-dominated designs are mostly fragile, singular geometries that, once on the front, supply half of the parents (feasible offspring rate of front parents 0.19 under plain EHVI vs 0.50 under the pessimistic rule).
            # SUR_EHVI_SCALE_Q = quantile of the per-design scale (max over the two objectives) that is kept, 0 = off (plain EHVI).
            qs = float(os.environ.get("SUR_EHVI_SCALE_Q", "0") or 0)
            n_excl = 0
            if 0 < qs < 1 and ls is not None and len(ls) == m:
                s1 = np.asarray(sc, float).max(1)
                keep_s = s1 <= np.quantile(s1, qs)
                n_excl = int((~keep_s & (e > 1e-9)).sum())
                e = np.where(keep_s, e, 0.0)
            order = [int(j) for j in np.argsort(-e) if e[j] > 1e-9 and idx_sur[j] not in chosen]
            slots = _env_int("SUR_FRONT_SLOTS", 26)
            picked, bits = [], []
            for j in order:
                bj = np.unpackbits(packed[j])
                if any(int((bj != pb).sum()) < 40 for pb in bits):
                    continue
                picked.append(j); bits.append(bj)
                if len(picked) >= slots:
                    break
            n_fill = 0
            if os.environ.get("SUR_EHVI_FILL", "").strip() == "pess" and len(picked) < slots:
                # front slots left over by the ranking: fall back to the pessimistic rule (random among pessimistic non-dominated candidates), not left to the near-miss fill
                ps = set(picked)
                rest = [int(j) for j in cand if j not in ps and idx_sur[j] not in chosen]
                if rest:
                    k = min(slots - len(picked), len(rest))
                    fill = [int(v) for v in self.rng.choice(rest, k, replace=False)]
                    picked += fill; n_fill = len(fill)
            cand = picked
            self.ehvi_stats = dict(n_pos=int((e > 1e-9).sum()), top=float(e[order[0]]) if order else 0.0, picked=len(picked),
                                   excluded=n_excl, filled=n_fill)
            if gen % 50 == 0:
                print(f"[sur] gen {gen}: EHVI policy: {self.ehvi_stats['n_pos']} candidates with positive EHVI, "
                      f"top {self.ehvi_stats['top']:.4g}, {len(picked)} verified for the front"
                      f" ({n_excl} excluded by the scale quantile, {n_fill} filled by the pessimistic rule)", flush=True)
        elif len(cand) > self.max_front:
            cand = list(self.rng.choice(cand, self.max_front, replace=False))
        kinds["front"] = [idx_sur[j] for j in cand if idx_sur[j] not in chosen]   # skip those already drawn by the audit
        chosen.update(kinds["front"])
        # 2. cell entrants: pessimistic value (pred − λ·MAE) not dominated by the current elites of its cell (or the cell is empty) → would enter the elite set, verify;
        #    dominated offspring keep surrogate values (they can neither enter the elite set nor affect the front). cell_members=None falls back to the old rule (one offspring of this generation per cell).
        cell_pick = []
        miss = []                                       # (gap, j): ranking of rejected offspring by how close they came to being entrants, used for the fill under a fixed budget
        #                                                 (empty under the old rule cell_members=None: the whole fill is random)
        if cell_members is not None:
            for j in range(m):
                if idx_sur[j] in chosen:
                    continue
                M = cell_members.get(cells[j])
                if isinstance(M, tuple):            # (values, is surrogate value): surrogate elites get the margin → harder to dominate → more conservative verification
                    M, is_sur = M
                    if len(M):
                        M = M + margin[None, :] * np.asarray(is_sur, float)[:, None]
                if M is None or len(M) == 0:
                    cell_pick.append(j); continue
                dom = (M <= q[j]).all(1) & (M < q[j]).any(1)
                if not dom.any():
                    if _is_twin(j):
                        self.twin_stats["cell_twins"] += 1
                    else:
                        cell_pick.append(j)
                else:                                   # degree of domination: the smaller, the closer to being an entrant
                    if _is_twin(j):
                        self.twin_stats["miss_twins"] += 1
                    else:
                        miss.append((float(np.min(np.max(q[j][None, :] - M[dom], axis=1))), j))
            if policy == "ehvi":
                slots_c = _env_int("SUR_CELL_SLOTS", 12)
                if len(cell_pick) > slots_c:
                    def _gap(j):                                    # more negative = more clearly better than the current elites of its cell; empty cells first
                        M = cell_members.get(cells[j])
                        if isinstance(M, tuple):
                            M = M[0]
                        if M is None or len(M) == 0:
                            return -np.inf
                        return float(np.min(np.max(q[j][None, :] - M, axis=1)))
                    cell_pick = sorted(cell_pick, key=_gap)[:slots_c]
            elif len(cell_pick) > self.max_cell:
                cell_pick = [int(v) for v in self.rng.choice(cell_pick, self.max_cell, replace=False)]
        else:
            by_cell = {}
            for j in range(m):
                by_cell.setdefault(cells[j], []).append(j)
            for c, js in by_cell.items():
                P = pred_used[js]
                nd = [js[k] for k in range(len(js))
                      if not ((P <= P[k]).all(1) & (P < P[k]).any(1)).any()]
                free = [j for j in nd if idx_sur[j] not in chosen] or [j for j in js if idx_sur[j] not in chosen]
                if free:
                    cell_pick.append(int(self.rng.choice(free)))
        kinds["cell"] = [idx_sur[j] for j in cell_pick]
        chosen.update(kinds["cell"])
        if twin_thr > 0 and cell_masks is not None and gen % 50 == 0:
            print(f"[sur] gen {gen}: twin gate ({twin_thr:g}): {self.twin_stats['cell_twins']} entrant twins and "
                  f"{self.twin_stats['miss_twins']} near-miss twins skipped; {len(cell_pick)} cell entrants verified", flush=True)
        # 3. largest coarse-solution/CNN disagreement, deduplicated by mask Hamming distance
        unc = []
        if self.model is not None and self.n_unc > 0 and m:
            order = np.argsort(-resid)
            picked_bits = [np.unpackbits(packed[j]) for j in cell_pick + cand]
            for j in order:
                if idx_sur[j] in chosen or len(unc) >= self.n_unc:
                    continue
                b = np.unpackbits(packed[j])
                if any(int((b != pb).sum()) < 40 for pb in picked_bits):
                    continue
                unc.append(j); picked_bits.append(b)
        kinds["uncertain"] = [idx_sur[j] for j in unc]
        chosen.update(kinds["uncertain"])
        # 4. (the random audit was already drawn at the start, see above)
        # 4b. fixed budget: any shortfall is filled with the rejected offspring of smallest gap, so paired runs have the same FEA count every generation (the front is FEA-only,
        #     and half of the parents come from the front, so the number of verifications directly shapes the parent distribution and must be matched)
        if self.val_fixed > 0:
            total = sum(len(v) for v in kinds.values())
            need = self.val_fixed - total
            kinds["budget"] = []
            if need > 0 and miss:
                for _d, j in sorted(miss)[:need]:
                    if idx_sur[j] not in chosen:
                        kinds["budget"].append(idx_sur[j]); chosen.add(idx_sur[j])
            if need > 0 and len(kinds["budget"]) < need:      # if still short, fill at random (from non-twins first when the near-duplicate gate is on)
                rest = [i for i in idx_sur if i not in chosen]
                if twin_thr > 0 and cell_masks is not None:
                    pos_of = {i: j for j, i in enumerate(idx_sur)}
                    nontwin = [i for i in rest if not _is_twin(pos_of[i])]
                    if len(nontwin) >= need - len(kinds["budget"]):
                        rest = nontwin
                k = min(need - len(kinds["budget"]), len(rest))
                if k > 0:
                    # dedicated stream self.brng: whether to fill and the pool size differ between runs, so this must not advance self.rng (see __init__)
                    extra = [int(v) for v in self.brng.choice(rest, k, replace=False)]
                    kinds["budget"] += extra; chosen.update(extra)
            self.max_val = self.val_fixed
        # 5. total cap: truncate starting from the lowest priority
        total = sum(len(v) for v in kinds.values())
        # truncation order: disagreement picks first, then entrants, then the audit, front candidates last; the audit is the unbiased sample behind the paper's accuracy figures,
        # and the front candidates determine the front reported in the paper, so neither may be dropped silently
        for k in ("budget", "uncertain", "cell", "audit", "front"):
            if k not in kinds:
                continue
            if total <= self.max_val:
                break
            cut = min(len(kinds[k]), total - self.max_val)
            if cut:
                self.n_dropped[k] = self.n_dropped.get(k, 0) + cut
                if k in ("front", "cell", "audit"):   # truncating these three kinds affects the conclusions, so it must appear in the log
                    print(f"[sur] gen {gen}: validation cap {self.max_val} dropped {cut} of {len(kinds[k])} "
                          f"{k} candidates (cumulative {self.n_dropped[k]})", flush=True)
            kinds[k] = kinds[k][:len(kinds[k]) - cut]
            total -= cut
        return kinds

    def _mae_for_margin(self):
        pairs = [p for gp in self.roll for p in gp]
        if len(pairs) < 20:
            return np.array([0.06, 0.03])
        arr = np.array(pairs)                                  # (n, 6): yc, pred_h, y
        mae_c = np.abs(arr[:, 0:2] - arr[:, 4:6]).mean(0)       # error of the plain coarse solution
        mae_h = np.abs(arr[:, 2:4] - arr[:, 4:6]).mean(0)       # error after the residual-model correction
        src = np.where(self.active_t, mae_h, mae_c)             # per objective: the same source as used by blend
        return np.maximum(src, 0.01)

    # ---- observation / statistics --------------------------------------------
    def observe(self, gen, genomes, payloads, kinds, yc_map, pred_map, fineh_map=None):
        """Called after verification: records (coarse, predicted, true), updates the rolling statistics and activation state, adds the true values to the training set. Returns the statistics dict of this generation."""
        fineh_map = fineh_map or {}
        pairs, pairs_f, n_feas, n_added = [], [], 0, 0
        for kind, idxs in kinds.items():
            for i in idxs:
                g, p = genomes[i], payloads[i]
                f = g.fitness
                feas = f[0] < INFEAS and f[1] < INFEAS and f[0] > 0 and f[1] > 0
                if feas:
                    n_feas += 1
                    n_added += int(self.store.add(p, f[0], f[1], gen))
                if p.get("coarse") is None or not feas:
                    continue
                c = p["coarse"]
                yc, ph = yc_map[i], pred_map[i]
                yt = (np.log10(f[0]), np.log10(f[1]))
                if c.get("refined"):        # refined at L1.5: columns = (h=0.01 pixel value, fine residual model prediction, true value); counts toward the activation statistics of the fine model
                    pf = np.array([np.log10(c["cs_fine"]), np.log10(c["ct_fine"])])
                    pfh = fineh_map.get(i)
                    pfh = pf if pfh is None or not np.all(np.isfinite(pfh)) else np.asarray(pfh)
                    pairs_f.append((pf[0], pf[1], pfh[0], pfh[1], yt[0], yt[1]))
                    self.pairs_f.write(f"{gen} {g.key} {kind}+ref {int(self.active_f[0]) + 2 * int(self.active_f[1])} "
                                       f"{pf[0]:.5f} {pf[1]:.5f} {pfh[0]:.5f} {pfh[1]:.5f} {yt[0]:.5f} {yt[1]:.5f}\n")
                    continue
                pairs.append((yc[0], yc[1], ph[0], ph[1], yt[0], yt[1]))
                b = np.asarray(getattr(g, "behavior", [np.nan, np.nan]), dtype=float).reshape(-1)
                b = b if b.size >= 2 and np.all(np.isfinite(b[:2])) else np.array([np.nan, np.nan])
                self.pairs_f.write(f"{gen} {g.key} {kind} {int(self.active)} {yc[0]:.5f} {yc[1]:.5f} "
                                   f"{ph[0]:.5f} {ph[1]:.5f} {yt[0]:.5f} {yt[1]:.5f} "
                                   f"{b[0]:.5f} {b[1]:.5f} {getattr(g, 'policy_cell', -1)} "
                                   f"{int(bool(c.get('refined')))} {c.get('level', '-')}\n")
        self.pairs_f.flush()
        self.roll.append(pairs); self.roll_f.append(pairs_f)
        st = self.rolling_stats()
        # activation gate (per objective): a model exists, its shadow predictions on the recent verification sets are no worse than the plain coarse solution (5 % tolerance), and τ is met
        if self.model is not None and st["n"] >= 30:
            self.active_t = np.array([st["mae_h"][t] <= st["mae_c"][t] * 1.05 and st["tau_h"][t] >= self.tau_min
                                      for t in range(2)], bool)
            self.active = bool(self.active_t.any())
        if self.has_fine() and st["n_f"] >= 30:   # fine residual model (or the fine level of the unified network): same gate, relative to the h=0.01 pixel value
            self.active_f = np.array([st["mae_fh"][t] <= st["mae_f"][t] * 1.05 and st["tau_fh"][t] >= self.tau_min
                                      for t in range(2)], bool)
        elif not self.has_fine():
            self.active_f[:] = False
        st.update(n_val_feas=n_feas, n_added=n_added)
        return st

    def blend(self, yc, ph, fine=None, fine_h=None):
        """Surrogate values: designs refined at L1.5 take the h=0.01 value (corrected by the fine residual model for objectives where it is active); the others take, per objective, the residual model prediction (when active) or the plain coarse solution."""
        out = yc.copy()
        for t in range(2):
            if self.active_t[t]:
                out[:, t] = ph[:, t]
        if fine is not None:
            ref = np.isfinite(fine).all(1)
            out[ref] = fine[ref]
            if fine_h is not None:
                for t in range(2):
                    if self.active_f[t]:
                        out[ref, t] = fine_h[ref, t]
        return out

    def rolling_stats(self):
        nan = float("nan")
        pairs = [p for gp in self.roll for p in gp]
        st = dict(n=0, mae_c=[nan, nan], mae_h=[nan, nan], tau_h=[nan, nan], tau_c=[nan, nan],
                  n_f=0, mae_f=[nan, nan], mae_fh=[nan, nan], tau_fh=[nan, nan])
        if pairs:
            a = np.array(pairs)
            st.update(n=len(a), mae_c=np.abs(a[:, 0:2] - a[:, 4:6]).mean(0).tolist(),
                      mae_h=np.abs(a[:, 2:4] - a[:, 4:6]).mean(0).tolist(),
                      tau_h=[_kendall(a[:, 2], a[:, 4]), _kendall(a[:, 3], a[:, 5])],
                      tau_c=[_kendall(a[:, 0], a[:, 4]), _kendall(a[:, 1], a[:, 5])])
        pairs_f = [p for gp in self.roll_f for p in gp]
        if pairs_f:
            b = np.array(pairs_f)
            st.update(n_f=len(b), mae_f=np.abs(b[:, 0:2] - b[:, 4:6]).mean(0).tolist(),
                      mae_fh=np.abs(b[:, 2:4] - b[:, 4:6]).mean(0).tolist(),
                      tau_fh=[_kendall(b[:, 2], b[:, 4]), _kendall(b[:, 3], b[:, 5])])
        return st

    # ---- retraining schedule -------------------------------------------------
    def poll_child(self):
        """Child process finished → swap the model (atomically), log the training. Returns True if the model was swapped.
        Watchdog (SUR_CHILD_TIMEOUT seconds, 0 = off): on an overloaded machine a 60-epoch cold retraining can run for hours
        (in an earlier run one started at generation 432 had not finished by generation 1000, and the surrogate had not been
        updated since generation 367); a child that times out is killed and the next retraining is warm."""
        if self.child is None:
            return False
        if self.child.poll() is None:
            to = _env_float("SUR_CHILD_TIMEOUT", 0.0)
            if to > 0 and time.time() - getattr(self, "child_t0", time.time()) > to:
                el = time.time() - self.child_t0
                try:
                    self.child.kill(); self.child.wait(timeout=30)
                except Exception:
                    pass
                self.n_child_timeout = getattr(self, "n_child_timeout", 0) + 1
                self.force_warm_next = True
                print(f"[sur] retrain child (gen {self.child_gen}, cold={self.child_cold}) killed by the watchdog after "
                      f"{el:.0f}s > {to:.0f}s (timeouts {self.n_child_timeout}); the next retrain is warm", flush=True)
            else:
                return False
        rc = self.child.returncode
        self.child = None
        if rc != 0 or not os.path.exists(self.new_model_path):
            self.n_child_fail = getattr(self, "n_child_fail", 0) + 1
            msg = f"[sur] retrain child failed rc={rc} (consecutive failures {self.n_child_fail})"
            if self.n_child_fail >= 3:
                msg += ("  *** the surrogate and the BD snapshot are now frozen; check sur_retrain.log "
                        "(rc=-9 means the child was killed, most likely out of memory) ***")
            print(msg, flush=True)
            return False
        self.n_child_fail = 0
        was_cold = self.child_cold
        g_prev = None
        if self.g_daemon_on() and self.model is not None and self.bd_cur is not None:
            g_prev = ({k: v.detach().clone() for k, v in self.model.state_dict().items() if k.split(".")[0] in G_KEYS}, self.bd_cur)
        d = self._load_model(self.new_model_path)
        os.replace(self.new_model_path, self.model_path)
        if g_prev is not None and int(g_prev[1].get("g_steps_total", 0)) > int((d.get("bd") or {}).get("g_steps_total", 0)):
            self.model.load_state_dict(g_prev[0], strict=False)      # the geometry stream was trained again after the physics child started: keep the newer G
            self.bd_cur = g_prev[1]; d["bd"] = g_prev[1]
            self._persist_model(d)
        if was_cold:                                # a cold retraining is a brand-new model: the rolling evidence of the old model no longer applies
            self.roll.clear(); self.roll_f.clear()
            self.active_t[:] = False; self.active = False; self.active_f[:] = False
            print("[sur] cold model loaded: activation gates and rolling window reset", flush=True)
        self.version += 1
        self.n_retrain += 1
        with open(self.train_log, "a") as f:
            f.write(json.dumps(dict(version=self.version, launched_gen=self.child_gen, cold=self.child_cold,
                                    n_train=d["n_train"], n_val=d["n_val"], epochs_run=d["epochs_run"],
                                    val_mae_resid_log=d["val_mae_resid_log"], val_mae_hybrid_log=d["val_mae_hybrid_log"],
                                    val_mae_coarse_log=d["val_mae_coarse_log"], wall=d["wall"], lr=d.get("lr"),
                                    history=d["history"],
                                    fine=None if not d.get("fine") else {k: v for k, v in d["fine"].items() if k not in ("state", "cfg", "xstd", "ystd")},
                                    bd=None if not d.get("bd") else {k: v for k, v in d["bd"].items() if k != "head"})) + "\n")
        fmsg = "" if not d.get("fine") else (f", fine n={d['fine']['n_train']} val MAE fine-hybrid "
                                             f"{np.round(d['fine']['val_mae_hybrid_log'], 4).tolist()} fine {np.round(d['fine']['val_mae_fine_log'], 4).tolist()}")
        if d.get("bd"):
            b = d["bd"]
            fmsg += (f", bd n={b['n']} val {b['val_loss']:.4f} scale {b['scale']:.2f} shift {b['shift']} "
                     f"anchored={b['anchored']} {b['wall']:.0f}s")
        print(f"[sur] model v{self.version} loaded (launched gen {self.child_gen}, cold={self.child_cold}, "
              f"n={d['n_train']}, val MAE hybrid {np.round(d['val_mae_hybrid_log'], 4).tolist()} "
              f"coarse {np.round(d['val_mae_coarse_log'], 4).tolist()}{fmsg}, {d['wall']:.0f}s)", flush=True)
        return True

    def g_daemon_on(self):
        return os.environ.get("SUR_UNI_G_DAEMON", "0") == "1" and getattr(self, "uni", False)

    def _persist_model(self, d):
        """Model file on disk = model in memory (with the newest geometry stream merged in): later child processes warm-start from it, and a resume restores from it."""
        import torch
        d = dict(d); d["state"] = self.model.state_dict(); d["bd"] = self.bd_cur
        tmp = self.model_path + ".tmp"
        torch.save(d, tmp)
        os.replace(tmp, self.model_path)

    def _merge_g(self, path):
        """Checkpoint of the geometry-stream child → replace G of the in-memory model (physics stream untouched), update the descriptor info, save to disk."""
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        gk = {k: v for k, v in ck["state"].items() if k.split(".")[0] in G_KEYS}
        self.model.load_state_dict(gk, strict=False); self.model.eval()
        self.bd_cur = ck["bd"]
        self.g_version += 1
        base = torch.load(self.model_path, map_location="cpu", weights_only=False) if os.path.exists(self.model_path) else dict(ck)
        self._persist_model(base)
        b = ck["bd"]
        print(f"[sur] geometry stream g{self.g_version} merged (launched gen {self.gchild_gen}, steps total {b.get('g_steps_total')}, "
              f"val {b['val_loss']:.4f} z_std {np.round(b['z_std'], 3).tolist()} {b['wall']:.0f}s)", flush=True)

    def poll_gchild(self):
        if self.gchild is None or self.gchild.poll() is None:
            return False
        rc = self.gchild.returncode
        self.gchild = None
        if rc != 0 or not os.path.exists(self.new_g_path):
            print(f"[sur] geometry-stream child failed rc={rc}", flush=True)
            return False
        self._merge_g(self.new_g_path)
        os.remove(self.new_g_path)
        return True

    def maybe_retrain_g(self, gen):
        """Daemon geometry stream: when a model exists and no G child is running, start one every SUR_UNI_G_DAEMON_EVERY generations (in parallel with the physics child)."""
        self.poll_gchild()
        if not self.g_daemon_on() or self.model is None or not os.path.exists(self.model_path) or self.gchild is not None:
            return
        if gen - self.last_g_gen < self.g_daemon_every:
            return
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(self.train_threads)
        self.store.save_meta(); self.ustore.save_meta()
        cmd = [sys.executable, "-m", "cppn_moqd.surrogate.online", "retrain", "--prefix", self.store.prefix, "--out", self.new_g_path,
               "--gen", str(gen), "--threads", str(self.train_threads), "--epochs", "1", "--patience", "1",
               "--warm", self.model_path, "--gonly", "--bd", "1", "--uprefix", self.ustore.prefix, "--bd-snap", self.bd_snap_path]
        if getattr(self, "mstore", None) is not None:
            self.mstore.save_meta()
            cmd += ["--mprefix", self.mstore.prefix]
        logf = open(os.path.join(self.dir, "sur_retrain_g.log"), "a")
        self.gchild = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                       cwd=_REPO)
        self.gchild_gen, self.last_g_gen = gen, gen
        print(f"[sur] geometry-stream child launched at gen {gen}", flush=True)

    def maybe_retrain(self, gen):
        self.poll_child()
        self.maybe_retrain_g(gen)
        if self.child is not None:
            return
        if gen - self.last_retrain_gen < self.retrain_every or self.store.count() < self.min_train:
            return
        cold = self.model is None or (self.n_retrain % self.cold_every == 0)
        if getattr(self, "force_warm_next", False) and self.model is not None:
            cold = False; self.force_warm_next = False          # the watchdog just killed a cold retraining: use a warm one next so the model catches up first
        self.store.save_meta()
        env = dict(os.environ)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = str(self.train_threads)
        cmd = [sys.executable, "-m", "cppn_moqd.surrogate.online", "retrain", "--prefix", self.store.prefix,
               "--out", self.new_model_path, "--gen", str(gen), "--threads", str(self.train_threads),
               "--epochs", str(self.epochs_cold if cold else self.epochs_warm),
               "--patience", str(15 if cold else 4)]
        if not cold:
            cmd += ["--warm", self.model_path]
        elif getattr(self, "uni", False) and self.model is not None and os.path.exists(self.model_path):
            cmd += ["--warm", self.model_path, "--cold"]   # uni: physics stream cold, geometry stream warm (the descriptor is not reset by a cold retraining of the surrogate)
        if self.g_daemon_on() and self.model is not None:
            cmd += ["--ponly"]                              # daemon mode: the geometry stream is trained by its own child process, the physics child leaves it alone
        if self.bdc["on"]:
            self.ustore.save_meta()
            cmd += ["--bd", "1", "--uprefix", self.ustore.prefix, "--bd-snap", self.bd_snap_path]
            if getattr(self, "mstore", None) is not None:
                self.mstore.save_meta()
                cmd += ["--mprefix", self.mstore.prefix]
        logf = open(os.path.join(self.dir, "sur_retrain.log"), "a")
        self.child = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                      cwd=_REPO)
        self.child_gen, self.child_cold, self.last_retrain_gen = gen, cold, gen
        self.child_t0 = time.time()
        print(f"[sur] retrain launched at gen {gen} (cold={cold}, n={self.store.count()})", flush=True)

    def wait_child(self, timeout=3600):
        to = _env_float("SUR_CHILD_TIMEOUT", 0.0)
        if to > 0:
            timeout = min(timeout, max(60.0, to - (time.time() - getattr(self, "child_t0", time.time()))))
        if self.child is not None:
            try:
                self.child.wait(timeout=timeout)
            except Exception:
                self.child.kill()
            self.poll_child()

    # ---- log / snapshot ------------------------------------------------------
    def log_gen(self, gen, counts, st, timings):
        f = lambda v: "nan" if v is None or not np.isfinite(v) else f"{v:.4f}"      # noqa: E731
        self.log_f.write(" ".join(map(str, [gen, counts["n_off"], counts["n_gate"], counts["n_coarse_fail"],
                                            counts["n_sur"], counts["n_val_front"], counts["n_val_cell"],
                                            counts["n_val_unc"], counts["n_val_audit"], counts["n_val_total"],
                                            st.get("n_val_feas", 0), f(st["mae_c"][0]), f(st["mae_c"][1]),
                                            f(st["mae_h"][0]), f(st["mae_h"][1]), f(st["tau_h"][0]), f(st["tau_h"][1]),
                                            int(self.active_t[0]) + 2 * int(self.active_t[1]), self.version, self.store.count(),
                                            f"{timings['cheap']:.2f}", f"{timings['predict']:.2f}",
                                            f"{timings['fea']:.2f}", f"{timings['total']:.2f}",
                                            counts.get("n_nat2", 0), counts.get("n_refined", 0), counts.get("n_memo", 0),
                                            int(self.active_f[0]) + 2 * int(self.active_f[1]),
                                            f(st["mae_f"][0]), f(st["mae_f"][1]), f(st["mae_fh"][0]), f(st["mae_fh"][1])])) + "\n")
        self.log_f.flush()

    def save(self):
        self.store.save_meta()
        if self.ustore is not None:
            self.ustore.save_meta()
        if getattr(self, "mstore", None) is not None:
            self.mstore.save_meta()
        st = dict(version=self.version, active=self.active, active_t=self.active_t.tolist(), active_f=self.active_f.tolist(),
                  n_retrain=self.n_retrain, last_retrain_gen=self.last_retrain_gen, roll=list(self.roll), roll_f=list(self.roll_f),
                  rng=self.rng.get_state(), urng=self.urng.get_state(), brng=self.brng.get_state(), bd_swaps=self.bd_swaps)
        tmp = os.path.join(self.dir, "sur_state.pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(st, f)
        os.replace(tmp, os.path.join(self.dir, "sur_state.pkl"))

    def load(self):
        p = os.path.join(self.dir, "sur_state.pkl")
        if not os.path.exists(p):
            return False
        with open(p, "rb") as f:
            st = pickle.load(f)
        if os.path.exists(self.store.meta_path()):
            self.store.load_meta()
        if os.path.exists(self.model_path):
            self._load_model(self.model_path)
        if self.ustore is not None and os.path.exists(self.ustore.meta_path()):
            self.ustore.load_meta()
        if getattr(self, "mstore", None) is not None and os.path.exists(self.mstore.meta_path()):
            self.mstore.load_meta()
        if self.bdc["on"]:
            self._load_bd_snap()
        self.version, self.active = st["version"], st["active"]
        self.active_t = np.array(st.get("active_t", [st["active"]] * 2), bool)
        self.n_retrain, self.last_retrain_gen = st["n_retrain"], st["last_retrain_gen"]
        self.roll = deque(st["roll"], maxlen=self.roll.maxlen)
        self.roll_f = deque(st.get("roll_f", []), maxlen=self.roll_f.maxlen)
        self.active_f = np.array(st.get("active_f", [False, False]), bool)
        self.rng.set_state(st["rng"])
        if "urng" in st:                          # older state files lack it: keep the freshly created stream
            self.urng.set_state(st["urng"])
        if "brng" in st:                          # likewise: state files written before the fix lack the fill stream; keep the freshly created one
            self.brng.set_state(st["brng"])
        print(f"[sur] resumed: model v{self.version} active={self.active} n_train={self.store.count()}", flush=True)
        return True


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "retrain":
        retrain_main(sys.argv[2:])
    else:
        print(__doc__)
