"""
Phase 11 W2 - trajectory prediction (TRAJ) on KITTI tracking labels (label_02 + oxts; Car, Van, Pedestrian, Cyclist in a world frame built from
GPS/IMU pose + camera-frame box centres). 5 Hz, observe 8 steps (1.4 s), predict 12 (2.4 s), windows every 4 frames, split by sequence
(test = 0001 0006 0008 0010 0013 0016 0018). Scored agents moved >= 0.5 m while observed; all agents with a complete window are neighbours.
Learned models are LIGHT re-implementations (one deterministic / most likely / mean output is scored; best-of-20 is only reported).
value = 1 - ADE / ADE(reference). Reference of the learned models: constant velocity (mean of the last 3 observed steps); of `kalman`: standing still.
Loss used for the last-10% <= 0.8 x first-10% rule: training ADE in metres for every model (objectives such as NLL can be negative).
"""
import argparse
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import p2common as P

ROOTS = [Path(os.environ.get("P11_TRACK", "/nonexistent")), P.DATA / "kitti_tracking_labels", P.DATA / "Physical_AI" / "KITTI_tracking" / "training"]
TEST = {1, 6, 8, 10, 13, 16, 18}; OBS, PRE, NA = 8, 12, 24


def scenes():
    root = next((r for r in ROOTS if (r / "label_02").is_dir()), None)
    if root is None:
        raise FileNotFoundError("missing: kitti_tracking_labels")
    out = {0: [], 1: []}
    for f in sorted((root / "label_02").glob("*.txt")):
        ox = np.loadtxt(root / "oxts" / f.name, usecols=range(6)); s = math.cos(math.radians(ox[0, 0])); ex = s * 6378137 * np.radians(ox[:, 1]); ey = s * 6378137 * np.log(np.tan(np.pi * (90 + ox[:, 0]) / 360)); ex -= ex[0]; ey -= ey[0]; tr = {}
        for l in open(f):
            q = l.split()
            if q[2] in ("Car", "Van", "Pedestrian", "Cyclist") and int(q[0]) < len(ox):
                t = int(q[0]); fw, lf, y = float(q[15]) + 1.08, .32 - float(q[13]), ox[t, 5]; tr.setdefault(int(q[1]), {})[t] = (ex[t] + math.cos(y) * fw - math.sin(y) * lf, ey[t] + math.sin(y) * fw + math.cos(y) * lf)
        for t0 in range(0, len(ox) - 2 * (OBS + PRE), 4):
            T = range(t0, t0 + 2 * (OBS + PRE), 2); a = [[v[t] for t in T] for v in tr.values() if all(t in v for t in T)]
            if not a:
                continue
            a = np.array(a, np.float32); mv = np.linalg.norm(a[:, OBS - 1] - a[:, 0], axis=1) >= .5; o = np.argsort(~mv, kind="stable")[:NA]; a, mv = a[o], mv[o]
            if mv.any():
                z = np.zeros((NA, OBS + PRE, 2), np.float32); z[:len(a)] = a - a[mv][0, OBS - 1]; m = np.zeros(NA, bool); m[:len(a)] = True; k = np.zeros(NA, bool); k[:len(a)] = mv; out[int(int(f.stem) in TEST)].append((z, m, k))
    return [tuple(torch.from_numpy(np.stack(x)) for x in zip(*out[i])) for i in (0, 1)]


def agentframe(z):                              # every agent: origin = last observed point, x axis = observed heading
    o = z[:, :, OBS - 1:OBS]; h = z[:, :, OBS - 1] - z[:, :, OBS - 4]; a = torch.atan2(h[..., 1], h[..., 0]) * (h.norm(dim=-1) > .15); c, s = a.cos(), a.sin(); R = torch.stack([torch.stack([c, s], -1), torch.stack([-s, c], -1)], -2)
    return torch.einsum("bnij,bntj->bnti", R, z - o), o[:, :, 0], a, R


class B:                                        # batch
    def __init__(s, z, m, k):
        l, s.p, s.a, s.R = agentframe(z); s.x, s.y, s.m, s.k, s.z = l[:, :, :OBS], l[:, :, OBS:], m, k, z; s.v = F.pad(s.x[:, :, 1:] - s.x[:, :, :-1], (0, 0, 1, 0)); s.f = torch.cat([s.x / 10, s.v], -1)
        s.rel = torch.einsum("bnij,bnkj->bnki", s.R, s.p[:, None] - s.p[:, :, None]); s.d = s.rel.norm(dim=-1); s.vel = (z[:, :, OBS - 1] - z[:, :, OBS - 4]) / 3; s.rv = torch.einsum("bnij,bnkj->bnki", s.R, s.vel[:, None] - s.vel[:, :, None]); s.nb = m[:, None] & m[:, :, None] & ~torch.eye(z.shape[1], dtype=torch.bool, device=z.device)


def ade(p, b):
    return ((p - b.y).norm(dim=-1).mean(-1) * b.k).sum() / b.k.sum()


def mlp(*c):
    return nn.Sequential(*[x for i in range(len(c) - 1) for x in ((nn.Linear(c[i], c[i + 1]), nn.ReLU()) if i < len(c) - 2 else (nn.Linear(c[i], c[i + 1]),))])


def cum(o, b):
    return o.view(*b.x.shape[:2], PRE, 2).cumsum(2)


class Base(nn.Module):
    def loss(s, b):
        p = s(b); a = ade(p, b); return a, a


class Seq2Seq(Base):
    def __init__(s, h=64):
        super().__init__(); s.e = nn.LSTM(4, h, batch_first=True); s.d = nn.LSTMCell(2, h); s.o = nn.Linear(h, 2)

    def dec(s, st, v):
        o = []
        for _ in range(PRE):
            st = s.d(v, st); v = s.o(st[0]) + v; o.append(v)
        return torch.stack(o, 1)

    def enc(s, b):
        _, (h, c) = s.e(b.f.flatten(0, 1)); return h[0], c[0]

    def forward(s, b):
        return s.dec(s.enc(b), b.v[:, :, -1].flatten(0, 1)).view(*b.x.shape[:2], PRE, 2).cumsum(2)


class MDN(Base):                                # K=5 trajectory modes, per-step diagonal Gaussians; the most likely mode is scored
    def __init__(s, K=5):
        super().__init__(); s.K = K; s.n = mlp(OBS * 4, 128, 128, K * (PRE * 4 + 1))

    def par(s, b):
        o = s.n(b.f.flatten(2)).view(*b.x.shape[:2], s.K, -1); return o[..., -1].log_softmax(-1), o[..., :2 * PRE].reshape(*o.shape[:3], PRE, 2).cumsum(-2), o[..., 2 * PRE:4 * PRE].reshape(*o.shape[:3], PRE, 2).clamp(-4, 4)

    def forward(s, b):
        w, mu, _ = s.par(b); return mu.gather(2, w.argmax(-1)[..., None, None, None].expand(-1, -1, 1, PRE, 2))[:, :, 0]

    def loss(s, b):
        w, mu, l = s.par(b); n = (-.5 * ((b.y[:, :, None] - mu) / l.exp()) ** 2 - l).sum((-1, -2)); return -(torch.logsumexp(w + n, -1) * b.k).sum() / b.k.sum() / PRE, ade(s(b), b)


class TCN(Base):
    def __init__(s, c=64):
        super().__init__(); s.i = nn.Conv1d(4, c, 1); s.c = nn.ModuleList(nn.Conv1d(c, c, 3, dilation=d) for d in (1, 2, 4)); s.o = nn.Linear(c, 2 * PRE)

    def forward(s, b):
        x = s.i(b.f.flatten(0, 1).transpose(1, 2))
        for c in s.c:
            x = x + F.relu(c(F.pad(x, (2 * c.dilation[0], 0))))
        return cum(s.o(x[..., -1]), b)


class Grip(Base):                               # GRIP++: distance graph (25 m) + trainable per-hop weights, spatial/temporal convolutions, GRU seq2seq
    def __init__(s, c=64):
        super().__init__(); s.i = nn.Linear(4, c); s.g = nn.ModuleList(nn.ModuleList([nn.Linear(c, c), nn.Linear(c, c), nn.Conv2d(c, c, (1, 3), padding=(0, 1))]) for _ in range(3)); s.e = nn.GRU(c, c, batch_first=True); s.d = nn.GRUCell(2, c); s.o = nn.Linear(c, 2)

    def forward(s, b):
        A = (b.nb & (b.d < 25)).float(); A = A / A.sum(-1, keepdim=True).clamp(min=1); x = s.i(b.f)
        for u, w, t in s.g:
            y = F.relu(u(x) + w(torch.einsum("bnk,bktc->bntc", A, x))); x = x + F.relu(t(y.permute(0, 3, 1, 2)).permute(0, 2, 3, 1))
        h = s.e(x.flatten(0, 1))[1][0]; v = b.v[:, :, -1].flatten(0, 1); o = []
        for _ in range(PRE):
            h = s.d(v, h); v = v + s.o(h); o.append(v)
        return torch.stack(o, 1).view(*b.x.shape[:2], PRE, 2).cumsum(2)


class SocialCircle(Base):                       # neighbours summarised in 8 angular sectors: mean distance, direction, speed (+ a learned conditional gate)
    def __init__(s, c=64, n=8):
        super().__init__(); s.n = n; s.t = mlp(OBS * 4, 128, c); s.c = mlp(4, 32, c); s.g = nn.Sequential(nn.Linear(2 * c, c), nn.Sigmoid()); s.a = nn.MultiheadAttention(c, 4, batch_first=True); s.o = mlp(2 * c, 128, 2 * PRE)

    def forward(s, b):
        Bn, N = b.x.shape[:2]; th = torch.atan2(b.rel[..., 1], b.rel[..., 0]) % (2 * math.pi); q = F.one_hot((th / (2 * math.pi) * s.n).long().clamp(0, s.n - 1), s.n).float() * b.nb[..., None]; ft = torch.stack([b.d / 20, th / 6.2832, b.rv.norm(dim=-1)], -1)
        cnt = q.sum(2); c = torch.einsum("bnkq,bnkf->bnqf", q, ft) / cnt[..., None].clamp(min=1); c = s.c(torch.cat([c, (cnt > 0).float()[..., None]], -1)); e = s.t(b.f.flatten(2)); g = s.g(torch.cat([e[:, :, None].expand_as(c), c], -1)); c = (g * c).flatten(0, 1); r = s.a(e.flatten(0, 1)[:, None], c, c)[0].view(Bn, N, -1); return cum(s.o(torch.cat([e, r], -1)), b)


class STGCNN(Base):                             # kernel adjacency 1/distance, spatio-temporal graph convolution, time-extrapolator CNN, bivariate Gaussian
    def __init__(s, c=16):
        super().__init__(); s.g = nn.Linear(4, c); s.r = nn.Linear(4, c); s.t = nn.Conv2d(c, c, (3, 1), padding=(1, 0)); s.x = nn.ModuleList(nn.Conv2d(OBS if i == 0 else PRE, PRE, 3, padding=1) for i in range(5)); s.o = nn.Linear(c, 5)

    def par(s, b):
        A = torch.where(b.nb, 1 / b.d.clamp(min=.5), torch.zeros_like(b.d)) + torch.diag_embed(b.m.float()); D = A.sum(-1).clamp(min=1e-6) ** -.5; A = D[..., None] * A * D[:, :, None]; x = F.prelu(torch.einsum("bnk,bktc->bntc", A, s.g(b.f)) + s.r(b.f), torch.tensor(.25, device=A.device)); x = F.relu(x + s.t(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)); x = x.permute(0, 2, 1, 3)
        for i, l in enumerate(s.x):
            y = F.leaky_relu(l(x), .25); x = y if i == 0 else x + y
        o = s.o(x.permute(0, 2, 1, 3)); return o[..., :2] + b.v[:, :, -1:], o[..., 2:4].clamp(-4, 3), torch.tanh(o[..., 4]) * .95

    def forward(s, b):
        return s.par(b)[0].cumsum(2)

    def loss(s, b):
        mu, l, r = s.par(b); dv = torch.cat([b.y[:, :, :1], b.y[:, :, 1:] - b.y[:, :, :-1]], 2); u = (dv - mu) / l.exp(); q = 1 - r ** 2; n = (u[..., 0] ** 2 + u[..., 1] ** 2 - 2 * r * u[..., 0] * u[..., 1]) / (2 * q) + l.sum(-1) + .5 * q.log(); return (n.mean(-1) * b.k).sum() / b.k.sum(), ade(mu.cumsum(2), b)


class STGAT(Seq2Seq):                           # M-LSTM, graph attention at every step, G-LSTM, noise + variety loss; the noise-free output is scored
    def __init__(s, h=32, z=8):
        super().__init__(h); s.z = z; s.q = nn.Linear(h, h); s.w = nn.Linear(2 * h + 2, 1); s.g = nn.LSTM(h, h, batch_first=True); s.d = nn.LSTMCell(2, 2 * h + z); s.o = nn.Linear(2 * h + z, 2)

    def ctx(s, b):
        Bn, N = b.x.shape[:2]; H, _ = s.e(b.f.flatten(0, 1)); H = H.view(Bn, N, OBS, -1); q = s.q(H); i, j = q[:, :, None].expand(-1, -1, N, -1, -1), q[:, None].expand(-1, N, -1, -1, -1); e = F.leaky_relu(s.w(torch.cat([i, j, (b.rel / 20)[:, :, :, None].expand(-1, -1, -1, OBS, -1)], -1)), .2)[..., 0]; mk = b.nb | torch.eye(N, dtype=torch.bool, device=H.device); a = e.masked_fill(~mk[..., None], -1e9).softmax(2); G = F.elu(torch.einsum("bnkt,bktc->bntc", a, q)); return torch.cat([H[:, :, -1].flatten(0, 1), s.g(G.flatten(0, 1))[1][0][0]], 1)

    def out(s, c, b, n):
        h = torch.cat([c, n], 1); return s.dec((h, torch.zeros_like(h)), b.v[:, :, -1].flatten(0, 1)).view(*b.x.shape[:2], PRE, 2).cumsum(2)

    def forward(s, b):
        c = s.ctx(b); return s.out(c, b, c.new_zeros(len(c), s.z))

    def loss(s, b):
        c = s.ctx(b); L = torch.stack([((s.out(c, b, torch.randn(len(c), s.z, device=c.device) * (i > 0)) - b.y) ** 2).sum((-1, -2)) for i in range(5)]); return (L.amin(0) * b.k).sum() / b.k.sum(), ade(s(b), b)


class PECNet(Base):                             # endpoint CVAE, non-local social pooling, endpoint-conditioned path; prior mean is scored
    def __init__(s, c=64, z=16):
        super().__init__(); s.z = z; s.p = mlp(OBS * 4, 256, c); s.e = mlp(2, 32, c); s.q = mlp(2 * c, 128, 2 * z); s.d = mlp(c + z, 256, 2); s.k, s.v = nn.Linear(2 * c, c), nn.Linear(2 * c, 2 * c); s.o = mlp(2 * c, 256, 2 * (PRE - 1))

    def path(s, h, g, b):
        f = torch.cat([h, s.e(g / 10)], -1); k = s.k(f); mk = (b.nb & (b.d < 30)) | torch.eye(f.shape[1], dtype=torch.bool, device=f.device); a = (k @ k.transpose(1, 2) / 8).masked_fill(~mk, -1e9).softmax(-1); f = f + a @ s.v(f); t = torch.arange(1, PRE, device=f.device)[None, None, :, None] / PRE; return torch.cat([s.o(f).view(*f.shape[:2], PRE - 1, 2) + g[:, :, None] * t, g[:, :, None]], 2)

    def forward(s, b, z=None):
        h = s.p(b.f.flatten(2)); g = s.d(torch.cat([h, h.new_zeros(*h.shape[:2], s.z) if z is None else z], -1)) * 10; return s.path(h, g, b)

    def loss(s, b):
        h = s.p(b.f.flatten(2)); G = b.y[:, :, -1]; m, l = s.q(torch.cat([h, s.e(G / 10)], -1)).chunk(2, -1); l = l.clamp(-6, 4); g = s.d(torch.cat([h, m + torch.randn_like(m) * (.5 * l).exp()], -1)) * 10; w = lambda v: (v * b.k).sum() / b.k.sum(); p = s.path(h, g, b); return w(((g - G) ** 2).sum(-1)) + w(-.5 * (1 + l - m ** 2 - l.exp()).sum(-1)) + w(((p - b.y) ** 2).sum((-1, -2)) / PRE), ade(s(b), b)


class SocialTF(Base):                           # attention over time inside an agent, then over agents, future queries decode the path
    def __init__(s, c=64, L=2):
        super().__init__(); s.i = nn.Linear(4, c); s.pt = nn.Parameter(torch.randn(OBS, c) * .02); mk = lambda: nn.TransformerEncoderLayer(c, 4, 2 * c, 0., batch_first=True, norm_first=True); s.t, s.g = nn.ModuleList(mk() for _ in range(L)), nn.ModuleList(mk() for _ in range(L)); s.r = nn.Linear(4, c); s.q = nn.Parameter(torch.randn(PRE, c) * .02); s.d = nn.TransformerDecoderLayer(c, 4, 2 * c, 0., batch_first=True, norm_first=True); s.o = nn.Linear(c, 2)

    def forward(s, b):
        Bn, N = b.x.shape[:2]; sc = torch.cat([b.p / 20, b.a.cos()[..., None], b.a.sin()[..., None]], -1); x = s.i(b.f) + s.pt + s.r(sc)[:, :, None]; pad = ~b.m[:, None].expand(-1, OBS, -1).flatten(0, 1)
        for t, g in zip(s.t, s.g):
            x = t(x.flatten(0, 1)).view(Bn, N, OBS, -1); x = g(x.transpose(1, 2).flatten(0, 1), src_key_padding_mask=pad).view(Bn, OBS, N, -1).transpose(1, 2)
        o = s.o(s.d(s.q.expand(Bn * N, -1, -1), x.flatten(0, 1))).view(Bn, N, PRE, 2); return (o + b.v[:, :, -1:]).cumsum(2)


class SocialImplicit(Base):                     # speed zones with their own small cells, noise-driven, implicit maximum likelihood (IMLE); mean of 20 samples is scored
    def __init__(s, c=32, Z=4):
        super().__init__(); s.Z = Z; s.lo = nn.ModuleList(nn.Sequential(nn.Conv1d(4 + 2, c, 3, padding=1), nn.ReLU(), nn.Conv1d(c, c, 3, padding=1), nn.ReLU()) for _ in range(Z)); s.gl = nn.ModuleList(nn.Linear(c, c) for _ in range(Z)); s.o = nn.ModuleList(nn.Linear(c * OBS, 2 * PRE) for _ in range(Z))

    def smp(s, b, n):
        Bn, N = b.x.shape[:2]; sp = b.vel.norm(dim=-1); zo = (sp > .1).long() + (sp > .5).long() + (sp > 1.5).long(); A = (b.nb & (b.d < 15)).float(); A = A / A.sum(-1, keepdim=True).clamp(min=1); out = 0
        f = b.f.repeat(n, 1, 1, 1); e = torch.randn(n * Bn, N, 1, 2, device=f.device).expand(-1, -1, OBS, -1) * .5; x = torch.cat([f, e], -1).flatten(0, 1).transpose(1, 2)
        for z in range(s.Z):
            h = s.lo[z](x).transpose(1, 2).reshape(n * Bn, N, OBS, -1); h = h + torch.einsum("bnk,bktc->bntc", A.repeat(n, 1, 1), s.gl[z](h)); out = out + s.o[z](h.flatten(2)) * (zo == z).repeat(n, 1)[..., None]
        return (out.view(n, Bn, N, PRE, 2) + b.v[None, :, :, -1:]).cumsum(3)

    def forward(s, b):
        return s.smp(b, 20).mean(0)

    def loss(s, b):
        p = s.smp(b, 8); L = (p - b.y).norm(dim=-1).mean(-1); return (L.amin(0) * b.k).sum() / b.k.sum(), ade(p.mean(0), b)


M = {"mdn": MDN, "seq2seq": Seq2Seq, "tcn": TCN, "grip": Grip, "socialcircle": SocialCircle, "stgcnn": STGCNN, "stgat": STGAT, "pecnet": PECNet, "socialtf": SocialTF, "socialimplicit": SocialImplicit}


def kalman(z):                                  # constant-velocity Kalman filter per agent and axis (q 1 m/s^2, r 0.1 m), open-loop prediction
    dt = .2; Fm = torch.tensor([[1, dt], [0, 1.]], dtype=z.dtype); Q = torch.tensor([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]], dtype=z.dtype); x = torch.stack([z[:, :, 0], torch.zeros_like(z[:, :, 0])], -1); Pm = torch.diag(torch.tensor([.01, 100.], dtype=z.dtype)); o = []
    for t in range(1, OBS + PRE):
        x = x @ Fm.T; Pm = Fm @ Pm @ Fm.T + Q
        if t < OBS:
            K = Pm[:, 0] / (Pm[0, 0] + .01); x = x + (z[:, :, t] - x[..., 0])[..., None] * K; Pm = Pm - torch.outer(K, Pm[0])
        else:
            o.append(x[..., 0])
    return torch.stack(o, 2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True, choices=[*M, "kalman"]); ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--minutes", type=float, default=20); a = ap.parse_args(); kf = a.model == "kalman"

    def body(job):
        torch.manual_seed(P.SEED); dev = torch.device("cuda" if torch.cuda.is_available() and not kf else "cpu"); tr, te = [[t.to(dev) for t in q] for q in scenes()]; job.extra(windows_train=len(tr[0]), windows_test=len(te[0]), agents_test=int(te[2].sum()), data="KITTI tracking label_02 + oxts", seed=P.SEED)
        w = lambda p, y, k: float(((p - y).norm(dim=-1).mean(-1) * k).sum() / k.sum()); fd = lambda p, y, k: float(((p - y)[:, :, -1].norm(dim=-1) * k).sum() / k.sum()); z, m, k = te; Y = z[:, :, OBS:]; vel = (z[:, :, OBS - 1] - z[:, :, OBS - 4]) / 3; cv = z[:, :, OBS - 1:OBS] + vel[:, :, None] * torch.arange(1, PRE + 1, device=dev)[None, None, :, None]; acv, ast = w(cv, Y, k), w(z[:, :, OBS - 1:OBS].expand_as(Y), Y, k); job.extra(ade_constant_velocity=acv, ade_standing=ast, fde_constant_velocity=fd(cv, Y, k))
        if kf:
            p = kalman(z); job.extra(ade=w(p, Y, k), fde=fd(p, Y, k)); job.finish(1 - w(p, Y, k) / ast); return
        net = M[a.model]().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps); t0 = time.time(); st = 0; job.extra(params=sum(p.numel() for p in net.parameters()), light_reimplementation=True)
        while st < a.steps and time.time() - t0 < a.minutes * 60:
            i = torch.randint(len(tr[0]), (a.bs,), device=dev); th = torch.rand(a.bs, device=dev) * 6.2832; c, s = th.cos(), th.sin(); R = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2); zz = torch.einsum("bij,bntj->bnti", R, tr[0][i]); zz[..., 1] *= torch.where(torch.rand(a.bs, device=dev) < .5, -1., 1.)[:, None, None]
            l, d = net.loss(B(zz, tr[1][i], tr[2][i])); opt.zero_grad(set_to_none=True); l.backward(); g = nn.utils.clip_grad_norm_(net.parameters(), 1.)
            if not torch.isfinite(g):
                job.finish(None, "fail", "non_finite_gradient"); return
            opt.step(); sch.step(); job.log_step(st, 0, d.item(), objective=l.item()); st += 1
            if st % 1000 == 0:
                print(st, round(d.item(), 3), f"{(time.time() - t0) / 60:.1f} min", flush=True)
        net.eval(); q = []
        with torch.no_grad():
            for i in torch.arange(len(z), device=dev).split(64):
                b = B(z[i], m[i], k[i]); q.append(net(b))
            q = torch.cat(q); y = agentframe(z)[0][:, :, OBS:]; job.extra(ade=w(q, y, k), fde=fd(q, y, k), train_min=round((time.time() - t0) / 60, 1))
        torch.save(net.state_dict(), job.dir / "model.pth"); job.finish(1 - w(q, y, k) / acv)
    P.run_guarded(lambda: P.Job(a.name, "TRAJ", "S-run" if kf else "S-train", "ADE_skill", baseline=0., criteria={"metric_min": .05} if kf else {"loss_drop": .8, "metric_min": 1e-6}), body)
