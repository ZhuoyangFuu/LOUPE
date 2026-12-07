"""Classical and simple learned baselines.

sigma3     fixed-threshold physics residual: least-squares theta without the aerodynamic moment, nominal mixer
           input, no network and no nuisance or rotor solve; score = window mean of sum_k (r_k / sigma_k)^2, alarm
           when the score is more than 3 standard deviations of the calibration windows above their mean
lstm_ae    LSTM autoencoder (64-16-64) on 1 s windows of the 16 standardised channels; score = reconstruction MSE
iforest    isolation forest (200 trees) on the window mean, std, min and max of the 16 channels
ekf        the autopilot's EKF innovation test ratios (velocity, position, height, magnetometer)
autocorr   lag-1 autocorrelation of the body rates (critical slowing down) over a 10 s window at 10 Hz
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..detect.channels import residual_samples
from ..detect.pipeline import apply_u_source
from ..physics.phys_model import Theta
from .common import Standardiser, WindowScore, win_idx

EKF_RATIOS = ["vel_test_ratio", "pos_test_ratio", "hgt_test_ratio", "mag_test_ratio"]


def sigma3(fit_dfs, theta: Theta):
    sig = np.concatenate([residual_samples(apply_u_source(d, "mixer"), theta) for d in fit_dfs]).std(0) + 1e-9

    def score(d, ix):
        r = residual_samples(apply_u_source(d, "mixer"), theta) / sig
        return (r**2).sum(1)[ix].mean(1)

    det = WindowScore("sigma3", score, fixed=True)
    det.info["sigma"] = sig.tolist()
    return det


class LSTMAutoencoder(nn.Module):
    def __init__(self, n=16, h=64, b=16):
        super().__init__()
        self.enc = nn.LSTM(n, h, batch_first=True)
        self.to_b = nn.Linear(h, b)
        self.from_b = nn.Linear(b, h)
        self.dec = nn.LSTM(h, h, batch_first=True)
        self.out = nn.Linear(h, n)

    def forward(self, x):
        _, (hN, _) = self.enc(x)
        hd = self.from_b(self.to_b(hN[-1]))[:, None, :].repeat(1, x.shape[1], 1)
        y, _ = self.dec(hd)
        return self.out(y)


def lstm_ae(fit_dfs, device, epochs=25, batch=256):
    std = Standardiser(fit_dfs)
    torch.manual_seed(0)
    Xtr = np.concatenate([std(d)[win_idx(len(d), 100, 200)] for d in fit_dfs if len(d) >= 100])
    ae = LSTMAutoencoder().to(device)
    opt = torch.optim.Adam(ae.parameters(), 1e-3)
    Xt = torch.as_tensor(Xtr, device=device)
    g = torch.Generator(device=device).manual_seed(0)
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), device=device, generator=g)
        for i in range(0, len(Xt), batch):
            b = Xt[perm[i : i + batch]]
            loss = ((ae(b) - b) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    ae.eval()

    def score(d, ix):
        Xw = torch.as_tensor(std(d)[ix], device=device)
        with torch.no_grad():
            return np.concatenate(
                [
                    ((ae(Xw[i : i + 1024]) - Xw[i : i + 1024]) ** 2).mean((1, 2)).cpu().numpy()
                    for i in range(0, len(Xw), 1024)
                ]
            )

    det = WindowScore("lstm_ae", score)
    det.model = ae
    det.info["train_windows"] = len(Xtr)
    return det


def iforest(fit_dfs):
    from sklearn.ensemble import IsolationForest

    std = Standardiser(fit_dfs)
    feats = lambda d, ix: (lambda Xw: np.concatenate([Xw.mean(1), Xw.std(1), Xw.min(1), Xw.max(1)], 1))(std(d)[ix])
    F = np.concatenate([feats(d, win_idx(len(d), 100, 100)) for d in fit_dfs if len(d) >= 100])
    iso = IsolationForest(n_estimators=200, random_state=0, n_jobs=1).fit(F)
    det = WindowScore("iforest", lambda d, ix: -iso.score_samples(feats(d, ix)))
    det.info["train_windows"] = len(F)
    return det


def ekf():
    return WindowScore("ekf", lambda d, ix: np.nan_to_num(d[EKF_RATIOS].max(axis=1).to_numpy())[ix].mean(1))


def autocorr():
    def score(d, ix):
        w = d[["w_x", "w_y", "w_z"]].to_numpy(float)[ix]  # (n, 1000, 3)
        x = w.reshape(len(ix), 100, 10, 3).mean(2)  # 10 Hz
        tt = np.arange(100) - 49.5
        x = x - x.mean(1, keepdims=True)
        x = x - tt[None, :, None] * (x * tt[None, :, None]).sum(1, keepdims=True) / (tt**2).sum()  # linear detrend
        ac = (x[:, :-1] * x[:, 1:]).sum(1) / np.maximum((x**2).sum(1), 1e-12)
        return ac.mean(1)

    return WindowScore("autocorr", score, L=1000)
