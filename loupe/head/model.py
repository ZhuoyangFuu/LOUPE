"""Evidence head: a small causal CNN over the window sequence of a flight, trained with fault labels.

Loss classes per window:
    1   fault window, the first 30 s after the onset of a motor or propeller fault
    0   healthy window (healthy flights, calibration pool, before an onset)
    2   window of a simulated nuisance event (wind gust, load drop) after its onset; a negative
   -1   ignored (straddling the onset, later than 30 s after it, or after a real sensor fault)
Classes 0 and 2 are both negatives; the class weights balance the three classes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from ..data import info

NUISANCE_FAULTS = {"wind_affect", "load_lose"}
LABEL_HORIZON_S = 30.0


class Head(nn.Module):
    """Causal dilated convolution, receptive field 15 windows = 7.5 s, about 6k parameters."""

    def __init__(self, nf, ch=32):
        super().__init__()
        self.pad = [2, 4, 8]
        self.c = nn.ModuleList(
            [nn.Conv1d(nf, ch, 3, dilation=1), nn.Conv1d(ch, ch, 3, dilation=2), nn.Conv1d(ch, ch, 3, dilation=4)]
        )
        self.o = nn.Conv1d(ch, 1, 1)

    def forward(self, x):  # (B, nf, T) -> (B, T) logits
        for p, c in zip(self.pad, self.c):
            x = torch.relu(c(nn.functional.pad(x, (p, 0))))
        return self.o(x).squeeze(1)


def loss_classes(g: pd.DataFrame) -> np.ndarray:
    """Loss classes of the windows of one flight (see the module docstring)."""
    y = g.y.to_numpy()
    cl = np.zeros(len(g), np.int8)
    kind = g.kind.iloc[0]
    if kind in ("anom", "other"):
        r = info(g.flight_id.iloc[0])
        if kind == "anom":
            cl[y == 1] = 1
            cl[(y == 1) & (g.t_end.to_numpy() > r.rc_t_inject + LABEL_HORIZON_S)] = -1
        else:
            cl[y == 1] = 2 if r.fault_type in NUISANCE_FAULTS else -1
    cl[y == -1] = -1
    return cl


class WindowTable:
    """Window table split by flight: inputs x (n_windows, n_inputs), loss classes cl and row indices ix per flight."""

    def __init__(self, W: pd.DataFrame, inputs):
        self.W = W.reset_index(drop=True)
        self.fid, self.x, self.cl, self.ix = [], [], [], []
        for fid, g in self.W.groupby("flight_id", sort=False):
            self.fid.append(fid)
            self.x.append(inputs(g))
            self.cl.append(loss_classes(g))
            self.ix.append(g.index.to_numpy())

    def items(self):
        return list(zip(self.x, self.cl))


def fit_head(items, seed, device, epochs=30, lr=2e-3, weight_decay=1e-4):
    """Trains a Head on a list of (inputs, classes) flights, one flight per step, class-balanced BCE."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Head(nf=items[0][0].shape[1]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    data = [
        (torch.as_tensor(x.T[None], device=device), torch.as_tensor(c.astype(np.int64), device=device))
        for x, c in items
    ]
    cnt = np.bincount(np.concatenate([c[c >= 0] for _, c in items]), minlength=3).astype(float)
    wc = torch.as_tensor(cnt.sum() / (3 * np.maximum(cnt, 1)) * (cnt > 0), dtype=torch.float32, device=device)
    for _ in range(epochs):
        for i in rng.permutation(len(data)):
            X, C = data[i]
            m = C >= 0
            if not m.any():
                continue
            logit = net(X)[0]
            bce = nn.functional.binary_cross_entropy_with_logits(logit[m], (C == 1).float()[m], reduction="none")
            loss = (bce * wc[C.clamp(min=0)][m]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net.eval()


@torch.no_grad()
def score_head(net, T: WindowTable, device):
    s = np.zeros(len(T.W))
    for x, ix in zip(T.x, T.ix):
        s[ix] = net(torch.as_tensor(x.T[None], device=device))[0].cpu().numpy()
    return s
