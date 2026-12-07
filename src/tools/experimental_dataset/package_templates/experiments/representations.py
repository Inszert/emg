"""Signal representations, computed on the fly in torch (GPU when the input tensor is on the GPU).

Input  : x of shape (B, W, 8) float32 (window of W frames at 50 Hz, one row per time step).
Output : dict name -> tensor.  Kinds:
    seq  (B, C, L)          raw, envelope, psd           -> 1-D nets
    img  (B, C, H, W')      stft, cwt, gasf, gadf, rp, mtf, corr   (C = number of selected pods, image resized to `img`)
    vec  (B, D)             wavelet (DWT band statistics), corr_vec

`channels` selects the pods (list of 0..7) BEFORE the representation, so "each channel separately" is channels=[k]
and "multichannel" is channels=None/'all' (pods become image channels / sequence channels).

Honest notes (also written into every run record via `Representations.warnings`):
  * At 50 Hz, 100 ms = 5 frames: STFT/CWT/PSD of such windows have almost no frequency resolution.
  * GAF rescales every window/channel to [-1, 1] and so removes the absolute level, which in this dataset carries a lot of
    the class information (see the DC-only control); RP/MTF similarly work on shape.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from . import FS


class RepresentationUnavailable(Exception):
    pass


REPS = ("raw", "envelope", "psd", "stft", "cwt", "gasf", "gadf", "gaf", "rp", "mtf", "wavelet", "corr", "corr_vec")
MIN_FRAMES = {"raw": 1, "envelope": 3, "psd": 4, "stft": 4, "cwt": 4, "gasf": 3, "gadf": 3, "rp": 3, "mtf": 4, "wavelet": 4,
              "corr": 3, "corr_vec": 3}


# ------------------------------------------------------------------------------------------------------ functions
def resize(x: torch.Tensor, size: int) -> torch.Tensor:
    if x.shape[-2] == size and x.shape[-1] == size:
        return x
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def stft_mag(x: torch.Tensor, n_fft: int = 16, hop: int = 1) -> torch.Tensor:
    """x (B,C,W) -> magnitude (B,C,F,T) with Hann window; short signals are right-padded by replication to n_fft."""
    W = x.shape[-1]
    n_fft = min(n_fft, W)
    if W < n_fft:
        x = F.pad(x, (0, n_fft - W), mode="replicate")
    fr = x.unfold(-1, n_fft, hop)                       # (B,C,T,n_fft)
    win = torch.hann_window(n_fft, periodic=True, device=x.device, dtype=x.dtype)
    sp = torch.fft.rfft(fr * win, dim=-1).abs()         # (B,C,T,F)
    return sp.permute(0, 1, 3, 2)


def morlet_bank(freqs, fs: float, w0: float = 6.0, max_half: int = 64, kind: str = "morlet"):
    """Kernel bank (2*nf, 1, L): real and imaginary parts (imag zeros for ricker), L odd."""
    ks = []
    for f in freqs:
        if kind == "morlet":
            s = w0 * fs / (2 * math.pi * f)              # scale in frames
            half = int(min(max_half, math.ceil(4 * s)))
        else:
            s = math.sqrt(2) * fs / (2 * math.pi * f)
            half = int(min(max_half, math.ceil(4 * s)))
        ks.append((s, half))
    half = max(h for _, h in ks)
    t = torch.arange(-half, half + 1, dtype=torch.float32)
    re, im = [], []
    for (s, _), f in zip(ks, freqs):
        u = t / s
        env = torch.exp(-0.5 * u * u)
        if kind == "morlet":
            norm = math.pi ** -0.25 / math.sqrt(s)
            re.append(norm * env * torch.cos(w0 * u))
            im.append(norm * env * torch.sin(w0 * u))
        else:
            norm = 1.0 / math.sqrt(s)
            re.append(norm * (1 - u * u) * env)
            im.append(torch.zeros_like(u))
    return torch.stack(re + im, 0).unsqueeze(1)


def cwt_mag(x: torch.Tensor, bank: torch.Tensor, n_scales: int) -> torch.Tensor:
    """x (B,C,W) -> scalogram magnitude (B,C,n_scales,W) via a Morlet/Ricker filter bank (zero padded 'same' conv)."""
    B, C, W = x.shape
    L = bank.shape[-1]
    y = F.conv1d(x.reshape(B * C, 1, W), bank.to(x.dtype), padding=L // 2)[..., :W]
    re, im = y[:, :n_scales], y[:, n_scales:]
    return torch.sqrt(re * re + im * im + 1e-12).reshape(B, C, n_scales, W)


def gaf(x: torch.Tensor, kind: str = "gasf") -> torch.Tensor:
    """x (B,C,W) -> (B,C,W,W).  Per window/channel min-max to [-1,1], phi=arccos(x).
    GASF_ij = cos(phi_i + phi_j), GADF_ij = sin(phi_i - phi_j)."""
    mn = x.amin(-1, keepdim=True)
    mx = x.amax(-1, keepdim=True)
    xs = torch.where(mx - mn > 1e-6, 2 * (x - mn) / (mx - mn + 1e-12) - 1, torch.zeros_like(x)).clamp(-1, 1)
    phi = torch.acos(xs)
    c, s = torch.cos(phi), torch.sin(phi)
    if kind == "gasf":
        return c.unsqueeze(-1) * c.unsqueeze(-2) - s.unsqueeze(-1) * s.unsqueeze(-2)
    return s.unsqueeze(-1) * c.unsqueeze(-2) - c.unsqueeze(-1) * s.unsqueeze(-2)


def recurrence(x: torch.Tensor, mode: str = "soft", eps: float = 0.5, scale: float = 1.0) -> torch.Tensor:
    """x (B,C,W) -> (B,C,W,W).  soft: min(|xi-xj|/scale, 1) (distance); binary: 1 where |xi-xj| < eps (recurrence)."""
    d = (x.unsqueeze(-1) - x.unsqueeze(-2)).abs()
    if mode == "binary":
        return (d < eps).to(x.dtype)
    return (d / scale).clamp(0, 1)


def mtf(x: torch.Tensor, n_bins: int = 8) -> torch.Tensor:
    """Markov Transition Field.  x (B,C,W) -> (B,C,W,W): MTF_ij = P(bin_j follows bin_i) of that window's own transitions.
    Bins are equal-frequency (rank based) so the field is amplitude free."""
    B, C, W = x.shape
    Q = max(2, min(n_bins, W))
    rank = x.argsort(-1).argsort(-1)
    q = (rank * Q // W).clamp(max=Q - 1)
    oh = F.one_hot(q, Q).to(x.dtype)                                  # (B,C,W,Q)
    cnt = torch.einsum("nxta,nxtb->nxab", oh[:, :, :-1], oh[:, :, 1:])
    tm = cnt / cnt.sum(-1, keepdim=True).clamp(min=1.0)
    return torch.einsum("nxia,nxab,nxjb->nxij", oh, tm, oh)


def corr_matrix(x: torch.Tensor) -> torch.Tensor:
    """x (B,C,W) -> Pearson correlation between channels (B,C,C); constant channels give 0 (not NaN)."""
    xc = x - x.mean(-1, keepdim=True)
    cov = xc @ xc.transpose(1, 2)
    d = cov.diagonal(dim1=1, dim2=2).clamp(min=0).sqrt()
    den = d.unsqueeze(2) * d.unsqueeze(1)
    r = torch.where(den > 1e-8, cov / den.clamp(min=1e-8), torch.zeros_like(cov))
    eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
    return r * (1 - eye) + eye * (d > 1e-4).to(x.dtype).unsqueeze(2)


def _wavelet_filters_t(name, device, dtype):
    from .preprocessing import wavelet_filters
    h, g = wavelet_filters(name)
    return torch.tensor(h, device=device, dtype=dtype), torch.tensor(g, device=device, dtype=dtype)


def dwt_torch(x: torch.Tensor, wavelet: str = "db2", levels: int = 3):
    """Periodised orthogonal DWT along the last axis (same transform as preprocessing.wavedec).  Returns (approx, [details])."""
    h, g = _wavelet_filters_t(wavelet, x.device, x.dtype)
    det = []
    a = x
    for _ in range(levels):
        if a.shape[-1] % 2:
            a = torch.cat([a, a[..., -1:]], -1)
        lo = sum(h[k] * torch.roll(a, -k, -1) for k in range(len(h)))[..., ::2]
        hi = sum(g[k] * torch.roll(a, -k, -1) for k in range(len(g)))[..., ::2]
        det.append(hi)
        a = lo
    return a, det


def max_wavelet_levels(W: int, flen: int, want: int) -> int:
    lv, n = 0, W
    while lv < want and n >= max(4, flen):
        n = (n + 1) // 2
        lv += 1
    return lv


def wavelet_features(x: torch.Tensor, wavelet="db2", levels=3) -> torch.Tensor:
    """x (B,C,W) -> (B, C * (L+1) * 3): per band log energy, mean abs, std (approx band + L detail bands)."""
    from .preprocessing import wavelet_filters
    lv = max_wavelet_levels(x.shape[-1], len(wavelet_filters(wavelet)[0]), levels)
    a, det = dwt_torch(x, wavelet, lv)
    bands = [a] + det[::-1]
    f = []
    for b in bands:
        f += [torch.log1p((b * b).mean(-1)), b.abs().mean(-1), b.std(-1, unbiased=False)]
    return torch.cat(f, -1)


def wavelet_dim(W, C, wavelet="db2", levels=3):
    from .preprocessing import wavelet_filters
    lv = max_wavelet_levels(W, len(wavelet_filters(wavelet)[0]), levels)
    return C * (lv + 1) * 3


def psd(x: torch.Tensor, nfft: int = 32, fs: float = FS) -> torch.Tensor:
    """x (B,C,W) -> log1p periodogram (B,C,nfft//2+1) of the mean-removed, Hann windowed window."""
    W = x.shape[-1]
    xc = x - x.mean(-1, keepdim=True)
    win = torch.hann_window(W, periodic=False, device=x.device, dtype=x.dtype) if W > 1 else torch.ones(1, device=x.device, dtype=x.dtype)
    sp = torch.fft.rfft(xc * win, n=max(nfft, W), dim=-1)
    p = (sp.real ** 2 + sp.imag ** 2) / max(W, 1)
    return torch.log1p(p)


# -------------------------------------------------------------------------------------------------------- module
class Representations(torch.nn.Module):
    """Builds the requested representations for windows of W frames.  `out_specs` tells models what to expect."""

    def __init__(self, names, W: int, channels=None, img: int = 32, fs: float = FS, n_bins: int = 8, wavelet: str = "db2",
                 wavelet_levels: int = 3, cwt_kind: str = "morlet", cwt_fmin: float = 2.0, cwt_fmax: float = 24.0,
                 n_fft: int = 16, rp_mode: str = "soft", rp_eps: float = 0.5, rp_scale: float = 1.0):
        super().__init__()
        if isinstance(names, str):
            names = [names]
        names = ["gasf" if n == "gaf" else n for n in names]
        for n in names:
            if n not in REPS:
                raise RepresentationUnavailable(f"unknown representation {n!r}; available: {REPS}")
            if W < MIN_FRAMES[n]:
                raise RepresentationUnavailable(
                    f"representation {n!r} needs at least {MIN_FRAMES[n]} frames; window is {W} frames ({W / fs * 1000:.0f} ms at {fs:g} Hz)")
        self.names, self.W, self.img, self.fs = names, W, img, fs
        self.channels = None if channels in (None, "all") else list(channels)
        self.C = 8 if self.channels is None else len(self.channels)
        self.opts = dict(n_bins=n_bins, wavelet=wavelet, wavelet_levels=wavelet_levels, n_fft=n_fft, rp_mode=rp_mode,
                         rp_eps=rp_eps, rp_scale=rp_scale, cwt_kind=cwt_kind)
        self.warnings = []
        if W / fs * 1000 < 160 and any(n in ("stft", "cwt", "psd") for n in names):
            self.warnings.append(f"window of {W} frames ({W / fs * 1000:.0f} ms) gives almost no frequency resolution for STFT/CWT/PSD")
        if any(n in ("gasf", "gadf", "mtf") for n in names):
            self.warnings.append("GAF/MTF are amplitude-free per window (absolute level removed)")
        fmax = min(cwt_fmax, 0.96 * fs / 2)
        self.freqs = [float(f) for f in torch.logspace(math.log10(cwt_fmin), math.log10(fmax), img)] if "cwt" in names else []
        if self.freqs:
            self.register_buffer("bank", morlet_bank(self.freqs, fs, kind=cwt_kind), persistent=False)
        self.out_specs = {}
        for n in names:
            if n in ("raw", "envelope"):
                self.out_specs[n] = ("seq", (self.C, W))
            elif n == "psd":
                self.out_specs[n] = ("seq", (self.C, max(32, W) // 2 + 1))
            elif n in ("stft", "cwt", "gasf", "gadf", "rp", "mtf"):
                self.out_specs[n] = ("img", (self.C, img, img))
            elif n == "corr":
                self.out_specs[n] = ("img", (1, self.C, self.C))
            elif n == "corr_vec":
                self.out_specs[n] = ("vec", (self.C * (self.C - 1) // 2,))
            elif n == "wavelet":
                self.out_specs[n] = ("vec", (wavelet_dim(W, self.C, wavelet, wavelet_levels),))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict:
        if x.shape[-1] != 8 and self.channels is None:
            raise ValueError("expected (B, W, 8)")
        if self.channels is not None:
            x = x[..., self.channels]
        x = x.transpose(1, 2).contiguous()                     # (B,C,W)
        o, out = self.opts, {}
        for n in self.names:
            if n == "raw":
                out[n] = x
            elif n == "envelope":
                k = max(3, x.shape[-1] // 5)
                xp = F.pad(x.abs(), (k // 2, k - 1 - k // 2), mode="replicate")
                out[n] = F.avg_pool1d(xp, k, 1)
            elif n == "psd":
                out[n] = psd(x, 32, self.fs)
            elif n == "stft":
                out[n] = resize(torch.log1p(stft_mag(x, o["n_fft"], 1)), self.img)
            elif n == "cwt":
                out[n] = resize(torch.log1p(cwt_mag(x, self.bank, len(self.freqs))), self.img)
            elif n in ("gasf", "gadf"):
                out[n] = resize(gaf(x, n), self.img)
            elif n == "rp":
                out[n] = resize(recurrence(x, o["rp_mode"], o["rp_eps"], o["rp_scale"]), self.img)
            elif n == "mtf":
                out[n] = resize(mtf(x, o["n_bins"]), self.img)
            elif n == "corr":
                out[n] = corr_matrix(x).unsqueeze(1)
            elif n == "corr_vec":
                r = corr_matrix(x)
                iu = torch.triu_indices(self.C, self.C, 1, device=x.device)
                out[n] = r[:, iu[0], iu[1]]
            elif n == "wavelet":
                out[n] = wavelet_features(x, o["wavelet"], o["wavelet_levels"])
        for k, v in out.items():
            out[k] = torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
        return out
