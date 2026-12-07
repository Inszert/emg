"""Advanced learning: augmentation, self-supervised pretraining, contrastive / metric losses, domain adaptation (DANN-lite and
per-person normalisation), knowledge distillation, prototype classifier and ensembling of stored probabilities.

Augmentation (`Augmenter`) is LABEL PRESERVING by design (gain, realistic noise, small shifts / stretch / warp, short masks,
one dead pod, baseline offset) and acts on windows in the count domain, before normalisation.  `mixup` mixes two windows AND
their soft labels (so the label stays consistent with the mixture); use it only if you accept summed activations.
The dataset's own pre-generated categories (conservative, noise_heavy, ...) are a separate, additional source of variation.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import FS, N_CLASSES
from .models import ModelUnavailable

AUGS = ["scale", "noise", "shift", "stretch", "warp", "mask", "chdrop", "baseline", "mixup"]


# ------------------------------------------------------------------------------------------------------ augmentation
def _interp(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x (B,W,C), pos (B,W) fractional source positions -> linear interpolation along time."""
    W = x.shape[1]
    pos = pos.clamp(0, W - 1)
    lo = pos.floor().long()
    hi = (lo + 1).clamp(max=W - 1)
    fr = (pos - lo.float()).unsqueeze(-1)
    g = lambda i: torch.gather(x, 1, i.unsqueeze(-1).expand(-1, -1, x.shape[2]))  # noqa: E731
    return g(lo) * (1 - fr) + g(hi) * fr


class Augmenter:
    def __init__(self, names, p: float = 0.5, strength: float = 1.0, fs: float = FS, nonneg: bool = True, seed: int = 0):
        names = [n for n in (names or []) if n]
        bad = [n for n in names if n not in AUGS]
        if bad:
            raise ValueError(f"unknown augmentation {bad}; available {AUGS}")
        self.names, self.p, self.s, self.fs, self.nonneg = names, p, strength, fs, nonneg
        self.g = None
        self.seed = seed

    def _gen(self, dev):
        if self.g is None:
            self.g = torch.Generator(device=dev)
            self.g.manual_seed(self.seed)
        return self.g

    def _r(self, shape, dev):
        return torch.rand(shape, device=dev, generator=self._gen(dev))

    def _n(self, shape, dev):
        return torch.randn(shape, device=dev, generator=self._gen(dev))

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,W,C) -> augmented copy (mixup is separate: see mix())."""
        B, W, C = x.shape
        dev = x.device
        for n in self.names:
            if n == "mixup":
                continue
            on = (self._r((B,), dev) < self.p).view(B, 1, 1)
            y = x
            unit = x.abs().mean((1, 2), keepdim=True) + 1e-3
            if n == "scale":
                g = torch.exp((self._r((B, 1, 1), dev) * 2 - 1) * 0.35 * self.s)
                jit = torch.exp(self._n((B, 1, C), dev) * 0.08 * self.s)
                y = x * g * jit
            elif n == "noise":
                sd = 0.05 * self.s * unit + (2.0 * self.s if self.nonneg else 0.0)
                y = x + self._n(x.shape, dev) * sd
            elif n == "shift":
                m = max(1, W // 5)
                k = (self._r((B, 1), dev) * (2 * m + 1)).floor() - m
                pos = torch.arange(W, device=dev).unsqueeze(0).float() + k
                y = _interp(x, pos)
            elif n == "stretch":
                f = 1 + (self._r((B, 1), dev) * 2 - 1) * 0.1 * self.s
                c = (W - 1) / 2
                pos = (torch.arange(W, device=dev).unsqueeze(0).float() - c) * f + c
                y = _interp(x, pos)
            elif n == "warp":
                knots = 1 + 0.3 * self.s * self._n((B, 1, 5), dev)
                inc = F.interpolate(knots, size=W, mode="linear", align_corners=True).squeeze(1).clamp(min=0.2)
                cs = torch.cumsum(inc, 1)
                pos = (cs - cs[:, :1]) / (cs[:, -1:] - cs[:, :1]).clamp(min=1e-6) * (W - 1)
                y = _interp(x, pos)
            elif n == "mask":
                L = max(1, int(W * 0.15 * self.s))
                st = (self._r((B, 1), dev) * max(W - L, 1)).floor()
                t = torch.arange(W, device=dev).unsqueeze(0).float()
                m = ((t >= st) & (t < st + L)).unsqueeze(-1)
                y = torch.where(m, x.mean(1, keepdim=True).expand_as(x), x)
            elif n == "chdrop":
                ch = (self._r((B,), dev) * C).floor().long()
                m = F.one_hot(ch, C).bool().unsqueeze(1)
                y = torch.where(m, x.amin(1, keepdim=True).expand_as(x), x)
            elif n == "baseline":
                y = x + self._r((B, 1, 1), dev) * (0.1 * unit + 5.0 * (1 if self.nonneg else 0)) * self.s
            x = torch.where(on, y, x)
        if self.nonneg:
            x = x.clamp(min=0)
        return x

    def has_mixup(self):
        return "mixup" in self.names

    def mix(self, x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
        """mixup of windows and soft labels (consistent label = mixture)."""
        B = x.shape[0]
        lam = torch.distributions.Beta(alpha, alpha).sample((B,)).to(x.device)
        perm = torch.randperm(B, device=x.device)
        return lam.view(B, 1, 1) * x + (1 - lam.view(B, 1, 1)) * x[perm], lam.view(B, 1) * y + (1 - lam.view(B, 1)) * y[perm]


# ------------------------------------------------------------------------------------------------------- losses
def nt_xent(z1: torch.Tensor, z2: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """SimCLR NT-Xent between two views (B,D)."""
    z = F.normalize(torch.cat([z1, z2], 0), dim=1)
    n = z1.shape[0]
    sim = z @ z.t() / tau
    sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


def supcon(z: torch.Tensor, labels: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """Supervised contrastive loss on one view (B,D) with hard labels (B,)."""
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / tau
    B = z.shape[0]
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(eye, -1e9)
    pos = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye
    lp = sim - torch.logsumexp(sim, 1, keepdim=True)
    npos = pos.sum(1)
    ok = npos > 0
    if not ok.any():
        return z.sum() * 0
    return -((lp * pos).sum(1)[ok] / npos[ok]).mean()


def batch_hard_triplet(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    z = F.normalize(z, dim=1)
    d = torch.cdist(z, z)
    same = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = (d * (same & ~eye)).amax(1)
    neg = (d + 1e9 * same).amin(1)
    ok = (same & ~eye).any(1) & (~same).any(1)
    if not ok.any():
        return z.sum() * 0
    return F.relu(pos - neg + margin)[ok].mean()


def proto_loss(z: torch.Tensor, labels: torch.Tensor, tau: float = 0.2) -> torch.Tensor:
    """Prototypical loss inside a batch: class prototype = mean embedding of the other members; query nearest prototype."""
    z = F.normalize(z, dim=1)
    cls = labels.unique()
    if len(cls) < 2:
        return z.sum() * 0
    protos = torch.stack([z[labels == c].mean(0) for c in cls])
    logits = -torch.cdist(z, F.normalize(protos, dim=1)) ** 2 / tau
    tgt = (labels.unsqueeze(1) == cls.unsqueeze(0)).float().argmax(1)
    return F.cross_entropy(logits, tgt)


class _GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def distill_loss(student_logits, teacher_logits, target_soft, T: float = 2.0, alpha: float = 0.5, class_w=None):
    from .models import soft_ce
    kd = F.kl_div(F.log_softmax(student_logits.float() / T, 1), F.softmax(teacher_logits.float() / T, 1), reduction="batchmean") * T * T
    return alpha * kd + (1 - alpha) * soft_ce(student_logits, target_soft, class_w)


class Aux:
    """Auxiliary objectives added to the supervised loss.  spec keys: contrastive (supcon|simclr_like off), metric
    (triplet|proto), adv_person (DANN weight), distill (alpha) with a teacher.  weights via aux_weight."""

    def __init__(self, spec: dict, feat_dim: int, n_persons: int, device):
        self.metric = spec.get("metric")
        self.supcon = bool(spec.get("contrastive"))
        self.adv = float(spec.get("adv_person") or 0.0)
        self.w = float(spec.get("aux_weight", 0.3))
        self.n_persons = n_persons
        self.modules = nn.ModuleDict()
        if self.supcon:
            self.modules["proj"] = nn.Sequential(nn.Linear(feat_dim, feat_dim), nn.ReLU(), nn.Linear(feat_dim, 32))
        if self.adv > 0:
            if n_persons < 2:
                raise ModelUnavailable("adv_person (DANN) needs >= 2 training persons")
            self.modules["dom"] = nn.Sequential(nn.Linear(feat_dim, 64), nn.ReLU(), nn.Linear(64, n_persons))
        self.modules.to(device)
        self.active = bool(self.metric or self.supcon or self.adv > 0)

    def parameters(self):
        return list(self.modules.parameters())

    def loss(self, feats, target_soft, person, frac):
        hard = target_soft.argmax(1)
        l = feats.sum() * 0
        if self.supcon:
            l = l + self.w * supcon(self.modules["proj"](feats), hard)
        if self.metric == "triplet":
            l = l + self.w * batch_hard_triplet(feats, hard)
        elif self.metric == "proto":
            l = l + self.w * proto_loss(feats, hard)
        if self.adv > 0:
            lam = self.adv * (2 / (1 + np.exp(-10 * frac)) - 1)
            l = l + F.cross_entropy(self.modules["dom"](_GradRev.apply(feats, lam)), person)
        return l


# --------------------------------------------------------------------------------------------- self-supervised
def pretrain_masked(net, batch_fn, device, steps: int = 200, lr: float = 1e-3, mask_frac: float = 0.25, bs: int = 128, log=print):
    """Masked reconstruction for conv-1D nets: hide random time segments of the (normalised) input, reconstruct them from the
    trunk features.  Unlabelled: labels from batch_fn are ignored.  Returns the final loss."""
    enc = getattr(net, "enc", None)
    if enc is None or not hasattr(enc, "trunk"):
        raise ModelUnavailable("ssl=masked is implemented for cnn1d / se_cnn1d / chanattn_cnn1d (models with a conv trunk)")
    name = net.in_names[0]
    inputs, _, _ = batch_fn(bs)
    x0 = inputs[name]
    if x0.dim() != 3:
        raise ModelUnavailable("ssl=masked needs a sequence representation (raw/envelope/psd)")
    C = x0.shape[1]
    dec = nn.Conv1d(enc.b3[0].out_channels, C, 1).to(device)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=lr)
    net.train()
    last = float("nan")
    for s in range(steps):
        inputs, _, _ = batch_fn(bs)
        x = inputs[name]
        L = x.shape[-1]
        m = torch.zeros(x.shape[0], 1, L, device=device)
        seg = max(1, int(L * mask_frac))
        st = torch.randint(0, max(L - seg, 1), (x.shape[0],), device=device)
        idx = torch.arange(L, device=device).unsqueeze(0)
        m = ((idx >= st.unsqueeze(1)) & (idx < st.unsqueeze(1) + seg)).float().unsqueeze(1)
        rec = dec(enc.trunk(x * (1 - m)))
        loss = (((rec - x) ** 2) * m).sum() / m.sum().clamp(min=1) / C
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
    log(f"  ssl masked reconstruction: {steps} steps, final loss {last:.4f}")
    return last


def pretrain_simclr(net, batch_fn, aug: Augmenter, device, steps: int = 200, lr: float = 1e-3, bs: int = 128, log=print,
                    to_inputs=None):
    """SimCLR-style: two augmented views of the same window, NT-Xent on projected embeddings.  to_inputs(x_counts)->inputs dict."""
    d = net.feat_dim
    proj = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 32)).to(device)
    opt = torch.optim.AdamW(list(net.parameters()) + list(proj.parameters()), lr=lr)
    net.train()
    last = float("nan")
    for s in range(steps):
        x = batch_fn(bs, raw=True)
        z1 = proj(net.features(to_inputs(aug(x))))
        z2 = proj(net.features(to_inputs(aug(x))))
        loss = nt_xent(z1, z2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        last = float(loss.detach())
    log(f"  ssl simclr: {steps} steps, final NT-Xent {last:.4f}")
    return last


class PrototypeClassifier:
    """Nearest-prototype classifier on embeddings (metric-learning evaluation head)."""

    def __init__(self):
        self.protos = None

    def fit(self, emb: np.ndarray, y: np.ndarray):
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        self.protos = np.zeros((N_CLASSES, e.shape[1]), np.float32)
        self.present = np.zeros(N_CLASSES, bool)
        for c in range(N_CLASSES):
            m = y == c
            if m.any():
                p = e[m].mean(0)
                self.protos[c] = p / (np.linalg.norm(p) + 1e-8)
                self.present[c] = True
        return self

    def predict_proba(self, emb: np.ndarray, tau: float = 0.2):
        e = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-8)
        d2 = ((e[:, None, :] - self.protos[None]) ** 2).sum(-1)
        lg = -d2 / tau
        lg[:, ~self.present] = -1e9
        lg -= lg.max(1, keepdims=True)
        p = np.exp(lg)
        return (p / p.sum(1, keepdims=True)).astype(np.float32)


# ---------------------------------------------------------------------------------------------------- ensemble
def save_probs(path: str, sample_ids, probs: np.ndarray, y: np.ndarray):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, ids=np.asarray(sample_ids).astype(str), probs=probs.astype(np.float16), y=y.astype(np.int8))


def ensemble_probs(paths, weights=None):
    """Average stored per-sample probabilities of several runs on the SAME test set (aligned by sample id).  Returns
    (ids, mean_probs, y)."""
    zs = [np.load(p, allow_pickle=False) for p in paths]
    ids = zs[0]["ids"]
    for z in zs[1:]:
        if not np.array_equal(z["ids"], ids):
            common = np.intersect1d(ids, z["ids"])
            if len(common) == 0:
                raise ValueError("ensemble members were not evaluated on the same samples")
            ids = common
    acc, y = 0, None
    w = np.ones(len(zs)) if weights is None else np.asarray(weights, float)
    for z, wi in zip(zs, w):
        order = {s: i for i, s in enumerate(z["ids"])}
        sel = np.array([order[s] for s in ids])
        acc = acc + wi * z["probs"][sel].astype(np.float32)
        y = z["y"][sel]
    return ids, acc / w.sum(), y.astype(int)
