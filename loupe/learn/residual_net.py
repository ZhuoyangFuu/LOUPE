"""Learned correction g_phi: MLP -> 64 -> 64 -> 6, tanh.

Input modes:
  state : [vb (3), w (3), |vb|, voltage_v, mean(u)]           9 inputs (LOUPE). No per-motor command, so the network
          cannot re-learn the torque allocation and cannot extrapolate from a command pattern it never saw (steady
          wind or CoM compensation, rotor-loss compensation).
  full  : [vb (3), w (3), u (4), |vb|, voltage_v]            12 inputs (the "full input" ablation).
``x_clip`` > 0 clamps the standardized inputs to +-x_clip (extrapolation guard).
Inputs are standardized with training mean/std (stored in the model). Output: correction to y_hat,
standardized per row by the healthy std of y - y_hat(theta) (sigma, stored). ``forward`` returns the
correction in raw units (m/s^2, rad/s^2). Models are saved as <path>.pt + <path>.pt.json (input mode).
"""

from __future__ import annotations

import json, os
import numpy as np
import torch
import torch.nn as nn

INPUT_COLS = ["vb_x", "vb_y", "vb_z", "w_x", "w_y", "w_z", "u_0", "u_1", "u_2", "u_3"]
INPUT_MODES = {"full": 12, "state": 9}


def make_inputs(df, mode: str = "full") -> np.ndarray:
    vb = df[["vb_x", "vb_y", "vb_z"]].to_numpy(np.float32)
    w = df[["w_x", "w_y", "w_z"]].to_numpy(np.float32)
    u = df[[f"u_{i}" for i in range(4)]].to_numpy(np.float32)
    nv = np.linalg.norm(vb, axis=1, keepdims=True)
    volt = df[["voltage_v"]].to_numpy(np.float32)
    if mode == "full":
        return np.concatenate([vb, w, u, nv, volt], 1)
    if mode == "state":
        return np.concatenate([vb, w, nv, volt, u.mean(1, keepdims=True)], 1)
    raise ValueError(mode)


class ResidualNet(nn.Module):
    def __init__(
        self,
        n_in: int = 12,
        hidden=(64, 64),
        n_out: int = 6,
        input_mode: str = "full",
        x_clip: float = 0.0,
        out_bound: float = 0.0,
    ):
        super().__init__()
        self.out_bound = float(out_bound)  # > 0 bounds the standardized output to +-out_bound via tanh (0 = unbounded)
        layers = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        layers += [nn.Linear(d, n_out)]
        self.net = nn.Sequential(*layers)
        self.input_mode = input_mode
        self.x_clip = float(x_clip)
        self.hidden = tuple(hidden)
        self.register_buffer("x_mean", torch.zeros(n_in))
        self.register_buffer("x_std", torch.ones(n_in))
        self.register_buffer("sigma", torch.ones(n_out))

    def set_standardization(self, X: np.ndarray, sigma: np.ndarray):
        self.x_mean.copy_(torch.as_tensor(X.mean(0), dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(np.maximum(X.std(0), 1e-6), dtype=torch.float32))
        self.sigma.copy_(torch.as_tensor(sigma, dtype=torch.float32))

    def forward_std(self, x):
        """Standardized output (units of sigma)."""
        xs = (x - self.x_mean) / self.x_std
        if self.x_clip > 0:
            xs = torch.clamp(xs, -self.x_clip, self.x_clip)
        o = self.net(xs)
        return self.out_bound * torch.tanh(o / self.out_bound) if self.out_bound > 0 else o

    def forward(self, x):
        return self.forward_std(x) * self.sigma

    @torch.no_grad()
    def predict_np(self, X: np.ndarray, batch: int = 65536) -> np.ndarray:
        self.eval()
        dev = self.sigma.device
        out = []
        for i in range(0, len(X), batch):
            out.append(self(torch.as_tensor(X[i : i + batch], dtype=torch.float32, device=dev)).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 6), np.float32)

    def as_callable(self):
        """g_phi(df) -> (N,6) raw-unit correction, as used by loupe.detect.channels."""
        return lambda df: self.predict_np(make_inputs(df, self.input_mode)).astype(np.float64)


class EnsembleResidualNet(nn.Module):
    """Deep ensemble of K PINN networks (same inputs and output scale; the seeds differ in initialisation and in the
    held-out dates). Correction = member mean (gate_q None, as in the paper). With gate_q, each output row is shrunk
    toward physics where the members disagree more than on their training inputs: s(x) = member std (standardized),
    c = training quantile q of s, correction x min(1, c / s(x))."""

    def __init__(self, members, gate_q: float | None = None, raw_mean: bool = False):
        super().__init__()
        self.raw_mean = bool(raw_mean)  # average in raw units (for members with different output scales)
        self.members = nn.ModuleList(members)
        m0 = members[0]
        self.input_mode, self.x_clip, self.hidden, self.out_bound = m0.input_mode, m0.x_clip, m0.hidden, m0.out_bound
        self.gate_q = gate_q
        self.register_buffer("sigma", m0.sigma.clone())
        self.register_buffer("c", torch.full((m0.sigma.numel(),), float("inf")))

    def stack_std(self, x):
        return torch.stack([m.forward_std(x) for m in self.members], 0)  # (K, N, 6)

    @torch.no_grad()
    def fit_gate(self, X: np.ndarray, q: float, n_max: int = 200000):
        xs = torch.as_tensor(
            X[np.random.default_rng(0).permutation(len(X))[:n_max]], dtype=torch.float32, device=self.sigma.device
        )
        s = self.stack_std(xs).std(0)
        self.c.copy_(torch.quantile(s, q, dim=0).clamp(min=1e-6))
        self.gate_q = float(q)

    def forward_std(self, x):
        o = self.stack_std(x)
        mean = o.mean(0)
        if self.gate_q is None:
            return mean
        return mean * torch.clamp(self.c / o.std(0).clamp(min=1e-9), max=1.0)

    def forward(self, x):
        if self.raw_mean and self.gate_q is None:
            return torch.stack([m(x) for m in self.members], 0).mean(0)
        return self.forward_std(x) * self.sigma

    predict_np = ResidualNet.predict_np
    as_callable = ResidualNet.as_callable


def save_gphi(model: ResidualNet, path: str):
    if isinstance(model, EnsembleResidualNet):
        torch.save(model.state_dict(), path)
        m0 = model.members[0]
        json.dump(
            {
                "input_mode": m0.input_mode,
                "x_clip": m0.x_clip,
                "n_in": int(m0.x_mean.numel()),
                "hidden": list(m0.hidden),
                "out_bound": m0.out_bound,
                "ensemble": {
                    "k": len(model.members),
                    "gate_q": model.gate_q,
                    "c": model.c.cpu().tolist(),
                    "raw_mean": model.raw_mean,
                },
            },
            open(path + ".json", "w"),
        )
        return
    torch.save(model.state_dict(), path)
    meta = {
        "input_mode": model.input_mode,
        "x_clip": model.x_clip,
        "n_in": int(model.x_mean.numel()),
        "hidden": list(model.hidden),
        "out_bound": model.out_bound,
    }
    json.dump(meta, open(path + ".json", "w"))


def load_gphi(path: str) -> ResidualNet:
    """Loads <path> and its <path>.json sidecar (input mode, clipping, architecture)."""
    meta = (
        json.load(open(path + ".json"))
        if os.path.exists(path + ".json")
        else {"input_mode": "full", "x_clip": 0.0, "n_in": 12, "hidden": [64, 64]}
    )
    if "ensemble" in meta:
        mk = lambda: ResidualNet(
            meta["n_in"], tuple(meta["hidden"]), 6, meta["input_mode"], meta["x_clip"], meta.get("out_bound", 0.0)
        )
        m = EnsembleResidualNet(
            [mk() for _ in range(meta["ensemble"]["k"])],
            meta["ensemble"]["gate_q"],
            meta["ensemble"].get("raw_mean", False),
        )
        m.load_state_dict(torch.load(path, map_location="cpu"))
        return m
    m = ResidualNet(
        meta["n_in"], tuple(meta["hidden"]), 6, meta["input_mode"], meta["x_clip"], meta.get("out_bound", 0.0)
    )
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m
