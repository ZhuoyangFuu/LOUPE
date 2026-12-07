"""Deep time-series anomaly baselines on the 16 standardised channels, the 1 s window sampled at 10 Hz (10 x 16).

    tranad  TranAD (Tuli et al., VLDB 2022): transformer encoder on [window, focus score], two decoders on the last
            step, two-phase self-conditioning; loss (1/n) e1 + (1 - 1/n) e2 at epoch n; score = 0.5 e1 + 0.5 e2.
            Data standardised and a linear output instead of the sigmoid.
    usad    USAD (Audibert et al., KDD 2020): flattened window -> encoder (160-80-40-40) -> two decoders, adversarial
            two-phase training; score = 0.5 |W - D1(E(W))|^2 + 0.5 |W - D2(E(D1(E(W))))|^2.
Both: Adam 1e-3, 25 epochs, batch 256, seed 0, training windows every 0.5 s.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from .common import Standardiser, WindowScore, win_idx

NS = 10  # steps per window after sampling at 10 Hz
EPOCHS = 25
BATCH = 256
LR = 1e-3


class PosEnc(nn.Module):
    def __init__(self, d, n=64):
        super().__init__()
        pe = torch.zeros(n, d)
        pos = torch.arange(n)[:, None].float()
        div = torch.exp(torch.arange(0, d).float() * (-math.log(10000.0) / d))
        pe += torch.sin(pos * div) + torch.cos(pos * div)
        self.register_buffer("pe", pe[:, None, :])

    def forward(self, x):
        return x + self.pe[: x.size(0)]


class TranAD(nn.Module):
    def __init__(self, f=16):
        super().__init__()
        d = 2 * f
        self.f = f
        self.pos = PosEnc(d)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, f, 16, 0.1), 1)
        self.dec1 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, f, 16, 0.1), 1)
        self.dec2 = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, f, 16, 0.1), 1)
        self.out = nn.Linear(d, f)

    def _enc(self, src, c, tgt):
        x = torch.cat((src, c), 2) * math.sqrt(self.f)
        return tgt.repeat(1, 1, 2), self.enc(self.pos(x))

    def forward(self, src):  # src (NS, B, f)
        tgt = src[-1:]
        t, m = self._enc(src, torch.zeros_like(src), tgt)
        x1 = self.out(self.dec1(t, m))
        t, m = self._enc(src, (x1 - src) ** 2, tgt)
        return x1, self.out(self.dec2(t, m))


class USAD(nn.Module):
    def __init__(self, n=NS * 16, z=40):
        super().__init__()
        self.E = nn.Sequential(
            nn.Linear(n, n // 2), nn.ReLU(), nn.Linear(n // 2, n // 4), nn.ReLU(), nn.Linear(n // 4, z), nn.ReLU()
        )
        mk = lambda: nn.Sequential(
            nn.Linear(z, n // 4), nn.ReLU(), nn.Linear(n // 4, n // 2), nn.ReLU(), nn.Linear(n // 2, n)
        )
        self.D1, self.D2 = mk(), mk()


def _subsample(A, ix):
    return A[ix[:, :: 100 // NS]] if ix.shape[1] == 100 else A[ix]  # (n, NS, 16)


def _train_tranad(Xt, device, g):
    net = TranAD().to(device)
    opt = torch.optim.Adam(net.parameters(), LR)
    for ep in range(1, EPOCHS + 1):
        net.train()
        perm = torch.randperm(len(Xt), device=device, generator=g)
        for i in range(0, len(Xt), BATCH):
            b = Xt[perm[i : i + BATCH]].permute(1, 0, 2)
            x1, x2 = net(b)
            tg = b[-1:]
            loss = (1 / ep) * ((x1 - tg) ** 2).mean() + (1 - 1 / ep) * ((x2 - tg) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


def _train_usad(Xt, device, g):
    net = USAD().to(device)
    o1 = torch.optim.Adam(list(net.E.parameters()) + list(net.D1.parameters()), LR)
    o2 = torch.optim.Adam(list(net.E.parameters()) + list(net.D2.parameters()), LR)
    for ep in range(1, EPOCHS + 1):
        perm = torch.randperm(len(Xt), device=device, generator=g)
        for i in range(0, len(Xt), BATCH):
            b = Xt[perm[i : i + BATCH]].reshape(-1, NS * 16)
            w1 = net.D1(net.E(b))
            w3 = net.D2(net.E(w1))
            l1 = (1 / ep) * ((b - w1) ** 2).mean() + (1 - 1 / ep) * ((b - w3) ** 2).mean()
            o1.zero_grad()
            l1.backward()
            o1.step()
            z = net.E(b)
            w1 = net.D1(z)
            w2 = net.D2(z)
            w3 = net.D2(net.E(w1))
            l2 = (1 / ep) * ((b - w2) ** 2).mean() - (1 - 1 / ep) * ((b - w3) ** 2).mean()
            o2.zero_grad()
            l2.backward()
            o2.step()
    return net.eval()


def deep_baseline(name, fit_dfs, device):
    std = Standardiser(fit_dfs)
    Xtr = np.concatenate([_subsample(std(d), win_idx(len(d), 100, 50)) for d in fit_dfs if len(d) >= 100]).astype(
        np.float32
    )
    torch.manual_seed(0)
    g = torch.Generator(device=device).manual_seed(0)
    Xt = torch.as_tensor(Xtr, device=device)
    if name == "tranad":
        net = _train_tranad(Xt, device, g)

        def score(d, ix):
            W = torch.as_tensor(_subsample(std(d), ix), device=device)
            out = []
            with torch.no_grad():
                for i in range(0, len(W), 2048):
                    b = W[i : i + 2048].permute(1, 0, 2)
                    x1, x2 = net(b)
                    tg = b[-1:]
                    out.append(
                        (0.5 * ((x1 - tg) ** 2).mean((0, 2)) + 0.5 * ((x2 - tg) ** 2).mean((0, 2))).cpu().numpy()
                    )
            return np.concatenate(out)

    elif name == "usad":
        net = _train_usad(Xt, device, g)

        def score(d, ix):
            W = torch.as_tensor(_subsample(std(d), ix), device=device).reshape(len(ix), -1)
            out = []
            with torch.no_grad():
                for i in range(0, len(W), 4096):
                    b = W[i : i + 4096]
                    w1 = net.D1(net.E(b))
                    w3 = net.D2(net.E(w1))
                    out.append((0.5 * ((b - w1) ** 2).mean(1) + 0.5 * ((b - w3) ** 2).mean(1)).cpu().numpy())
            return np.concatenate(out)

    else:
        raise ValueError(name)
    det = WindowScore(name, score)
    det.model = net
    det.info.update(train_windows=len(Xtr), epochs=EPOCHS)
    return det
