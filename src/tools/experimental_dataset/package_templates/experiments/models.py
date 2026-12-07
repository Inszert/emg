"""Torch models.  Every model takes a DICT of representations (see representations.py `out_specs`) and returns logits.

    net = build_model("cnn_gru", in_specs, n_classes=8, size="small")
    logits = net({"raw": tensor(B, 8, W)})
    feats  = net.features({...})            # (B, D) embedding, used by self-supervised / contrastive / metric learning

Names: cnn1d, cnn2d, cnn_lstm, cnn_gru, cnn_bilstm, resnet18, efficientnet_b0, tcn, transformer, cnn_attn, multibranch,
       cnn_transformer, cnn_gru_attn, se_cnn1d (squeeze-excite channel attention), chanattn_cnn1d (attention over input pods),
       mlp (vector inputs).
Sizes: small / medium / large (`choose_size("auto")` picks from the VRAM of the GPU).  All are small by default.
Inputs of another kind are adapted (image -> sequence by flattening channel x height, sequence -> 1-row image), so
any model can be paired with any representation; whether that is sensible is for the experiment to show.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import N_CLASSES


class ModelUnavailable(Exception):
    pass


SIZES = {
    "small": dict(w=16, rnn=32, d=32, heads=2, layers=1, tcn=16, levels=3, base=12, eff=0.25),
    "medium": dict(w=32, rnn=64, d=64, heads=4, layers=2, tcn=32, levels=4, base=24, eff=0.5),
    "large": dict(w=64, rnn=128, d=128, heads=4, layers=3, tcn=64, levels=5, base=64, eff=1.0),
}
MODEL_NAMES = ["cnn1d", "cnn2d", "cnn_lstm", "cnn_gru", "cnn_bilstm", "resnet18", "efficientnet_b0", "tcn", "transformer",
               "cnn_attn", "multibranch", "cnn_transformer", "cnn_gru_attn", "se_cnn1d", "chanattn_cnn1d", "mlp"]


def choose_size(size: str, device: str) -> str:
    if size != "auto":
        if size not in SIZES:
            raise ValueError(f"size must be small|medium|large|auto (got {size!r})")
        return size
    if device != "cuda":
        return "small"
    from .env import total_vram_mb
    gb = total_vram_mb() / 1024
    return "small" if gb < 4.5 else ("medium" if gb < 14 else "large")


# --------------------------------------------------------------------------------------------------- adapters
def to_seq(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 4:
        return t.flatten(1, 2)
    if t.dim() == 2:
        return t.unsqueeze(1)
    return t


def to_img(t: torch.Tensor) -> torch.Tensor:
    if t.dim() == 3:
        return t.unsqueeze(1)
    if t.dim() == 2:
        return t.unsqueeze(1).unsqueeze(1)
    return t


def seq_channels(kind, shape):
    if kind == "seq":
        return shape[0]
    if kind == "img":
        return shape[0] * shape[1]
    return 1


def img_channels(kind, shape):
    return shape[0] if kind == "img" else 1


class SE1d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f1, self.f2 = nn.Linear(c, max(2, c // r)), nn.Linear(max(2, c // r), c)

    def forward(self, x):
        s = x.mean(-1)
        return x * torch.sigmoid(self.f2(F.relu(self.f1(s)))).unsqueeze(-1)


class SE2d(nn.Module):
    def __init__(self, c, r=4):
        super().__init__()
        self.f1, self.f2 = nn.Linear(c, max(2, c // r)), nn.Linear(max(2, c // r), c)

    def forward(self, x):
        s = x.mean((-1, -2))
        return x * torch.sigmoid(self.f2(F.relu(self.f1(s)))).unsqueeze(-1).unsqueeze(-1)


class ChanGate(nn.Module):
    """Channel attention on the INPUT pods: gates from per-pod mean/std over time."""

    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * c, max(8, 2 * c)), nn.ReLU(), nn.Linear(max(8, 2 * c), c))

    def forward(self, x):
        s = torch.cat([x.mean(-1), x.std(-1, unbiased=False)], 1)
        return x * (2 * torch.sigmoid(self.net(s))).unsqueeze(-1)


def _cbr1(i, o, k=3):
    return nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.ReLU())


def _cbr2(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, stride=s, padding=k // 2), nn.BatchNorm2d(o), nn.ReLU())


# ---------------------------------------------------------------------------------------------------- encoders
class Conv1dEnc(nn.Module):
    def __init__(self, c_in, w, se=False, gate=False):
        super().__init__()
        self.gate = ChanGate(c_in) if gate else nn.Identity()
        self.b1, self.b2, self.b3 = _cbr1(c_in, w), _cbr1(w, 2 * w), _cbr1(2 * w, 2 * w)
        self.se = SE1d(2 * w) if se else nn.Identity()
        self.out_dim = 4 * w

    def trunk(self, x):
        x = self.gate(to_seq(x))
        return self.se(self.b3(self.b2(self.b1(x))))

    def forward(self, x):
        h = self.trunk(x)
        return torch.cat([h.mean(-1), h.amax(-1)], 1)


class Conv2dEnc(nn.Module):
    def __init__(self, c_in, w):
        super().__init__()
        self.net = nn.Sequential(_cbr2(c_in, w), nn.MaxPool2d(2, ceil_mode=True), _cbr2(w, 2 * w), nn.MaxPool2d(2, ceil_mode=True),
                                 _cbr2(2 * w, 4 * w))
        self.out_dim = 8 * w

    def forward(self, x):
        h = self.net(to_img(x))
        return torch.cat([h.mean((-1, -2)), h.amax((-1, -2))], 1)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, h):  # (B, L, D)
        a = torch.softmax(self.score(h), 1)
        return (a * h).sum(1)


class RnnEnc(nn.Module):
    def __init__(self, c_in, w, hidden, kind="gru", bi=False, attn=False):
        super().__init__()
        self.front = nn.Sequential(_cbr1(c_in, w), _cbr1(w, w))
        rnn = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = rnn(w, hidden, batch_first=True, bidirectional=bi)
        d = hidden * (2 if bi else 1)
        self.pool = AttnPool(d) if attn else None
        self.out_dim = 2 * d

    def forward(self, x):
        h = self.front(to_seq(x)).transpose(1, 2)
        o, _ = self.rnn(h)
        first = self.pool(o) if self.pool is not None else o[:, -1]
        return torch.cat([first, o.mean(1)], 1)


class CausalBlock(nn.Module):
    def __init__(self, i, o, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1, self.c2 = nn.Conv1d(i, o, k, dilation=d), nn.Conv1d(o, o, k, dilation=d)
        self.n1, self.n2 = nn.BatchNorm1d(o), nn.BatchNorm1d(o)
        self.res = nn.Conv1d(i, o, 1) if i != o else nn.Identity()

    def forward(self, x):
        y = F.relu(self.n1(self.c1(F.pad(x, (self.pad, 0)))))
        y = F.relu(self.n2(self.c2(F.pad(y, (self.pad, 0)))))
        return F.relu(y + self.res(x))


class TCNEnc(nn.Module):
    def __init__(self, c_in, ch, levels, k=3):
        super().__init__()
        blocks, i = [], c_in
        for l in range(levels):
            blocks.append(CausalBlock(i, ch, k, 2 ** l))
            i = ch
        self.net = nn.Sequential(*blocks)
        self.out_dim = 2 * ch

    def forward(self, x):
        h = self.net(to_seq(x))
        return torch.cat([h[..., -1], h.mean(-1)], 1)


def sinusoid(L, d, device):
    pos = torch.arange(L, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(L, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : pe[:, 1::2].shape[1]]
    return pe


class TransformerEnc(nn.Module):
    def __init__(self, c_in, d, heads, layers, conv_front=False, w=16):
        super().__init__()
        self.front = nn.Sequential(_cbr1(c_in, w), _cbr1(w, w)) if conv_front else None
        self.inp = nn.Linear(w if conv_front else c_in, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out_dim = d

    def forward(self, x):
        x = to_seq(x)
        if self.front is not None:
            x = self.front(x)
        h = self.inp(x.transpose(1, 2))
        h = h + sinusoid(h.shape[1], h.shape[2], h.device).unsqueeze(0)
        return self.enc(h).mean(1)


class CnnAttnEnc(nn.Module):
    """Conv front + squeeze-excite + attention over TIME."""

    def __init__(self, c_in, w):
        super().__init__()
        self.front = nn.Sequential(_cbr1(c_in, w), _cbr1(w, 2 * w))
        self.se = SE1d(2 * w)
        self.pool = AttnPool(2 * w)
        self.out_dim = 4 * w

    def forward(self, x):
        h = self.se(self.front(to_seq(x))).transpose(1, 2)
        return torch.cat([self.pool(h), h.mean(1)], 1)


class BasicBlock(nn.Module):
    def __init__(self, i, o, stride):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(i, o, 3, stride, 1, bias=False), nn.Conv2d(o, o, 3, 1, 1, bias=False)
        self.n1, self.n2 = nn.BatchNorm2d(o), nn.BatchNorm2d(o)
        self.sc = None if (stride == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, stride, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        y = self.n2(self.c2(F.relu(self.n1(self.c1(x)))))
        return F.relu(y + (x if self.sc is None else self.sc(x)))


class ResNet18Enc(nn.Module):
    """ResNet18-style ([2,2,2,2] basic blocks), first conv adapted to the image channels, no max-pool (images are small)."""

    def __init__(self, c_in, base, hw, use_tv=False):
        super().__init__()
        self.tv = None
        if use_tv:
            try:
                import torchvision
                m = torchvision.models.resnet18(weights=None)
                m.conv1 = nn.Conv2d(c_in, 64, 3, 1, 1, bias=False)
                m.maxpool = nn.Identity()
                m.fc = nn.Identity()
                self.tv, self.out_dim = m, 512
                return
            except Exception:
                pass
        L, i = [], base
        L += [nn.Conv2d(c_in, base, 3, 1, 1, bias=False), nn.BatchNorm2d(base), nn.ReLU()]
        h = min(hw)
        for k, mult in enumerate([1, 2, 4, 8]):
            o = base * mult
            s = 2 if (k > 0 and h >= 4) else 1
            h = (h + 1) // 2 if s == 2 else h
            L += [BasicBlock(i, o, s), BasicBlock(o, o, 1)]
            i = o
        self.net = nn.Sequential(*L)
        self.out_dim = i

    def forward(self, x):
        x = to_img(x)
        if self.tv is not None:
            return self.tv(x)
        return self.net(x).mean((-1, -2))


class MBConv(nn.Module):
    def __init__(self, i, o, expand, k, stride):
        super().__init__()
        m = i * expand
        L = []
        if expand != 1:
            L += [nn.Conv2d(i, m, 1, bias=False), nn.BatchNorm2d(m), nn.SiLU()]
        L += [nn.Conv2d(m, m, k, stride, k // 2, groups=m, bias=False), nn.BatchNorm2d(m), nn.SiLU(), SE2d(m, 4),
              nn.Conv2d(m, o, 1, bias=False), nn.BatchNorm2d(o)]
        self.net = nn.Sequential(*L)
        self.skip = stride == 1 and i == o

    def forward(self, x):
        y = self.net(x)
        return x + y if self.skip else y


class EfficientNetB0Enc(nn.Module):
    """EfficientNet-B0-style (MBConv + squeeze-excite) with width multiplier; torchvision's B0 for size 'large' if present."""

    CFG = [(1, 16, 1, 3, 1), (6, 24, 2, 3, 2), (6, 40, 2, 5, 2), (6, 80, 3, 3, 2), (6, 112, 3, 5, 1), (6, 192, 4, 5, 2), (6, 320, 1, 3, 1)]

    def __init__(self, c_in, width, hw, use_tv=False):
        super().__init__()
        self.tv = None
        if use_tv:
            try:
                import torchvision
                m = torchvision.models.efficientnet_b0(weights=None)
                m.features[0][0] = nn.Conv2d(c_in, 32, 3, 1, 1, bias=False)
                self.tv, self.out_dim = m.features, 1280
                return
            except Exception:
                pass
        r = lambda v: max(8, int(round(v * width / 4) * 4))  # noqa: E731
        stem = r(32)
        L = [nn.Conv2d(c_in, stem, 3, 1, 1, bias=False), nn.BatchNorm2d(stem), nn.SiLU()]
        i, h = stem, min(hw)
        for e, c, n, k, s in self.CFG:
            o = r(c)
            for j in range(n):
                st = s if j == 0 else 1
                if st == 2 and h < 4:
                    st = 1
                if st == 2:
                    h = (h + 1) // 2
                L.append(MBConv(i, o, e, k, st))
                i = o
        top = r(1280 / 2)
        L += [nn.Conv2d(i, top, 1, bias=False), nn.BatchNorm2d(top), nn.SiLU()]
        self.net = nn.Sequential(*L)
        self.out_dim = top

    def forward(self, x):
        x = to_img(x)
        h = self.tv(x) if self.tv is not None else self.net(x)
        return h.mean((-1, -2))


class MLPEnc(nn.Module):
    def __init__(self, d_in, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(d_in, hidden * 4), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden * 4, hidden * 2),
                                 nn.ReLU())
        self.out_dim = hidden * 2

    def forward(self, x):
        return self.net(x)


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def make_encoder(name, kind, shape, P, size):
    if name == "mlp":
        return MLPEnc(_numel(shape), P["w"])
    cs, ci = seq_channels(kind, shape), img_channels(kind, shape)
    hw = shape[-2:] if kind == "img" else ((1, shape[-1]) if kind == "seq" else (1, shape[0]))
    if kind == "seq":
        hw = (shape[0], shape[1])
    if name == "cnn1d":
        return Conv1dEnc(cs, P["w"])
    if name == "se_cnn1d":
        return Conv1dEnc(cs, P["w"], se=True)
    if name == "chanattn_cnn1d":
        return Conv1dEnc(cs, P["w"], se=True, gate=True)
    if name == "cnn2d":
        return Conv2dEnc(ci, P["w"])
    if name in ("cnn_lstm", "cnn_gru", "cnn_bilstm", "cnn_gru_attn"):
        kind_r = "lstm" if "lstm" in name else "gru"
        return RnnEnc(cs, P["w"], P["rnn"], kind_r, bi=(name == "cnn_bilstm"), attn=(name == "cnn_gru_attn"))
    if name == "tcn":
        return TCNEnc(cs, P["tcn"], P["levels"])
    if name == "transformer":
        return TransformerEnc(cs, P["d"], P["heads"], P["layers"])
    if name == "cnn_transformer":
        return TransformerEnc(cs, P["d"], P["heads"], P["layers"], conv_front=True, w=P["w"])
    if name == "cnn_attn":
        return CnnAttnEnc(cs, P["w"])
    if name == "resnet18":
        return ResNet18Enc(ci, P["base"], hw, use_tv=(size == "large"))
    if name == "efficientnet_b0":
        return EfficientNetB0Enc(ci, P["eff"], hw, use_tv=(size == "large"))
    raise ModelUnavailable(f"unknown model {name!r}; available: {MODEL_NAMES}")


class Net(nn.Module):
    def __init__(self, name, in_specs, n_classes=N_CLASSES, size="small", dropout=0.2):
        super().__init__()
        P = SIZES[size]
        self.name, self.size, self.in_names = name, size, list(in_specs)
        if name == "multibranch":
            if len(in_specs) < 2:
                raise ModelUnavailable("multibranch needs at least two representations, e.g. rep=[raw, stft, cwt]")
            encs = {}
            for n, (kind, shape) in in_specs.items():
                nm = {"seq": "cnn1d", "img": "cnn2d", "vec": "mlp"}[kind]
                encs[n] = make_encoder(nm, kind, shape, P, size)
            self.encs = nn.ModuleDict(encs)
            tot = sum(e.out_dim for e in encs.values())
            self.fuse = nn.Sequential(nn.Linear(tot, 4 * P["w"]), nn.ReLU(), nn.Dropout(dropout))
            self.feat_dim = 4 * P["w"]
        else:
            if len(in_specs) != 1:
                raise ModelUnavailable(f"model {name!r} takes one representation (got {list(in_specs)}); use multibranch to fuse several")
            n, (kind, shape) = next(iter(in_specs.items()))
            self.enc = make_encoder(name, kind, shape, P, size)
            self.feat_dim = self.enc.out_dim
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(self.feat_dim, n_classes))

    def features(self, inputs):
        if self.name == "multibranch":
            return self.fuse(torch.cat([self.encs[n](inputs[n]) for n in self.in_names], 1))
        return self.enc(inputs[self.in_names[0]])

    def forward(self, inputs):
        return self.head(self.features(inputs))


def build_model(name, in_specs, n_classes=N_CLASSES, size="small", **kw) -> Net:
    if name not in MODEL_NAMES:
        raise ModelUnavailable(f"unknown model {name!r}; available: {MODEL_NAMES}")
    return Net(name, in_specs, n_classes, size, **kw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def soft_ce(logits, target, class_w=None, smoothing=0.0):
    """Cross-entropy with soft targets (B,K).  Hard labels = one-hot targets.  class_w (K,) weights each sample by
    sum_k target_k * w_k (so a soft mixture is weighted by the mixture of class weights)."""
    lp = F.log_softmax(logits.float(), 1)
    if smoothing:
        target = target * (1 - smoothing) + smoothing / target.shape[1]
    l = -(target * lp).sum(1)
    if class_w is None:
        return l.mean()
    w = (target * class_w.unsqueeze(0)).sum(1)
    return (l * w).sum() / w.sum().clamp(min=1e-6)
