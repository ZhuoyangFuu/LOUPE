"""Numpy forward passes of the two networks of LOUPE, so the vehicle computer needs no torch.

GPhi        the learned correction g_phi: deep ensemble of K MLPs (state inputs, 64-64 tanh); mean of the members'
            standardised outputs times sigma, as loupe.learn.residual_net.EnsembleResidualNet.
HeadStream  the evidence head (causal dilated CNN of loupe.head.model.Head) evaluated one window at a time, with a
            history buffer per layer; all bagged nets (seeds x folds) are stepped together and their logits averaged.
"""

from __future__ import annotations

import numpy as np


class GPhi:
    def __init__(self, npz):
        z = np.load(npz) if isinstance(npz, str) else npz
        self.k = int(z["k"])
        self.x_clip = float(z["x_clip"])
        self.out_bound = float(z["out_bound"])
        self.sigma = z["sigma"].astype(np.float32)
        names = ("x_mean", "x_std", "W0", "b0", "W1", "b1", "W2", "b2")
        self.m = [{n: z[f"m{i}_{n}"].astype(np.float32) for n in names} for i in range(self.k)]

    @staticmethod
    def inputs(df):
        """State inputs: body velocity (3), body rate (3), speed, voltage, mean motor command."""
        vb = df[["vb_x", "vb_y", "vb_z"]].to_numpy(np.float32)
        w = df[["w_x", "w_y", "w_z"]].to_numpy(np.float32)
        u = df[[f"u_{i}" for i in range(4)]].to_numpy(np.float32)
        return np.concatenate(
            [
                vb,
                w,
                np.linalg.norm(vb, axis=1, keepdims=True),
                df[["voltage_v"]].to_numpy(np.float32),
                u.mean(1, keepdims=True),
            ],
            1,
        )

    def forward_x(self, X):
        X = np.asarray(X, np.float32)
        acc = np.zeros((len(X), 6), np.float32)
        for m in self.m:
            xs = (X - m["x_mean"]) / m["x_std"]
            if self.x_clip > 0:
                xs = np.clip(xs, -self.x_clip, self.x_clip)
            h = np.tanh(xs @ m["W0"].T + m["b0"])
            h = np.tanh(h @ m["W1"].T + m["b1"])
            o = h @ m["W2"].T + m["b2"]
            if self.out_bound > 0:
                o = self.out_bound * np.tanh(o / self.out_bound)
            acc += o
        return (acc / self.k * self.sigma).astype(np.float64)

    def __call__(self, df):
        return self.forward_x(self.inputs(df))


class HeadStream:
    DIL = (1, 2, 4)

    def __init__(self, npz):
        z = np.load(npz) if isinstance(npz, str) else npz
        self.n = int(z["n_nets"])
        self.W = [z[f"c{j}_w"].astype(np.float32) for j in range(3)]  # (n, out, in, 3)
        self.b = [z[f"c{j}_b"].astype(np.float32) for j in range(3)]
        self.Wo = z["o_w"].astype(np.float32)[:, 0, :, 0]
        self.bo = z["o_b"].astype(np.float32)[:, 0]
        self.reset()

    def reset(self):
        nf, ch = self.W[0].shape[2], self.W[0].shape[1]
        # input history of each layer, newest last, length (kernel - 1) * dilation + 1
        self.hist = [np.zeros((self.n, 2 * d + 1, c), np.float32) for d, c in zip(self.DIL, (nf, ch, ch))]

    def step(self, x):
        """x: inputs of the newest window. Returns the mean logit over the nets and the per-net logits."""
        a = np.broadcast_to(np.asarray(x, np.float32), (self.n, len(x)))
        for j, d in enumerate(self.DIL):
            H = self.hist[j]
            H[:, :-1] = H[:, 1:]
            H[:, -1] = a
            taps = H[:, [0, d, 2 * d]]  # x[t - 2d], x[t - d], x[t] = kernel taps 0, 1, 2
            a = np.maximum(np.einsum("nkc,nock->no", taps, self.W[j]) + self.b[j], 0.0)
        logit = np.einsum("nc,nc->n", a, self.Wo) + self.bo
        return float(logit.mean()), logit
