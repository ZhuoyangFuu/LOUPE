"""Closed-loop physics-informed neural network (PINN).

    y_hat = f_theta(vb, w, u) + g_phi(x)

f_theta is the rigid-body model of loupe/physics/phys_model.py written as a differentiable layer (a2 = 0, j = 0,
c_v = 0 fixed, as in every least-squares fit); g_phi is the state-input ResidualNet. Both are trained jointly on 1 s
windows of healthy flight with

    L = L_force + L_bp + L_aero + L_net + beta * L_aphynity + lambda * L_prior

  L_force   force rows, raw residual, network output detached
  L_bp      torque rows on band-passed signals (0.5-8 Hz). In closed loop the slow part of the motor commands is the
            autopilot's trim, which produces no motion; fitting the torque gains on it biases them towards zero.
            f_theta is linear in u, w and vb, so BP(f_theta(x)) = f_theta(BP(x)) exactly.
  L_aero    torque rows, raw residual, with the rate-loop part and the network detached (trains the aero moment only)
  L_net     window-demeaned residual of all six rows, physics detached: the part of the residual that the detector's
            per-window nuisance terms cannot absorb, which is what transfers across days and maneuvers
  L_aphy    size of the network output (keeps the network from explaining what the physics can)
  L_prior   distance of the physical parameters from their least-squares values

After training, output rows whose held-out window loss is not lower with the network are switched off (row gate).
The result is exported as a Theta json and a ResidualNet .pt, so the detector runs it unchanged.
"""

from __future__ import annotations

import copy
import dataclasses
import time

import numpy as np
import torch
import torch.nn as nn

from loupe.physics.allocation import SIGN_QUAD_X
from loupe.physics.phys_model import Theta
from .residual_net import ResidualNet

TRAIN = ["a1", "d_x", "d_y", "d_z", "b_r", "b_p", "b_y", "r_x", "r_y", "r_z", "m_r", "m_p"]
NONNEG = ["d_x", "d_y", "d_z", "r_x", "r_y", "r_z"]
POS = ["a1", "b_r", "b_p", "b_y"]
LOSS_TERMS = ("force", "bp", "aero", "net", "aphy", "prior")


class PhysLayer(nn.Module):
    """Differentiable f_theta. forward(vb, w, u) -> (N, 6) [specific force; angular acceleration]."""

    def __init__(self, th: Theta):
        super().__init__()
        fixed = [th.a2, th.c_v, th.j_x, th.j_y, th.j_z]  # least-squares fits leave these at numerical zero
        assert max(abs(v) for v in fixed) < 1e-6, f"the PINN layer assumes a2 = c_v = j = 0, got {fixed}"
        self.th0 = dataclasses.replace(th, a2=0.0, c_v=0.0, j_x=0.0, j_y=0.0, j_z=0.0)
        self.p = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(getattr(th, k)))) for k in TRAIN})
        self.register_buffer("S", torch.as_tensor(SIGN_QUAD_X, dtype=torch.float32))

    def parts(self, vb, w, u):
        """Force rows, rate-loop torque rows (allocation + damping) and aero moment rows."""
        p = self.p
        T = p["a1"] * u
        f = torch.stack([-p["d_x"] * vb[:, 0], -p["d_y"] * vb[:, 1], -T.sum(1) - p["d_z"] * vb[:, 2]], 1)
        tau = (T @ self.S.T) * torch.stack([p["b_r"], p["b_p"], p["b_y"]])
        damp = -torch.stack([p["r_x"], p["r_y"], p["r_z"]]) * w
        aero = torch.stack([p["m_r"] * vb[:, 1], p["m_p"] * vb[:, 0], torch.zeros_like(vb[:, 0])], 1)
        return f, tau + damp, aero

    def forward(self, vb, w, u):
        f, td, aero = self.parts(vb, w, u)
        return torch.cat([f, td + aero], 1)

    @torch.no_grad()
    def project(self):
        for k in NONNEG:
            self.p[k].clamp_(min=0.0)
        for k in POS:
            self.p[k].clamp_(min=1e-3)

    def theta(self) -> Theta:
        d = {k: float(v.detach().cpu()) for k, v in self.p.items()}
        return dataclasses.replace(self.th0, **d)


def losses(phys, net, b, sig, sig_w, sig_bp, beta, th0_t, scale_t, lam, no_bp=False):
    """Loss of one batch of windows. b: dict of (B, L, k) tensors (vb, w, u, y, x and band-passed bvb, bw, bu, by).

    no_bp: ablation without the band-passed term; the torque gains and damping are then trained on the raw torque
    residual ("raw loss" in the paper).
    """
    B, L = b["y"].shape[:2]
    fl = lambda k: b[k].reshape(B * L, -1)
    f, td, aero = phys.parts(fl("vb"), fl("w"), fl("u"))
    g = net(fl("x"))
    y = fl("y")
    L_force = (((y[:, :3] - f - g[:, :3].detach()) / sig[:3]) ** 2).sum(1).mean()
    if no_bp:
        L_bp = torch.zeros((), device=y.device)
    else:
        _, td_bp, aero_bp = phys.parts(fl("bvb"), fl("bw"), fl("bu"))
        L_bp = (((fl("by") - (td_bp + aero_bp)) / sig_bp) ** 2).sum(1).mean()
    td_aero = td if no_bp else td.detach()
    L_aero = (((y[:, 3:] - td_aero - aero - g[:, 3:].detach()) / sig[3:]) ** 2).sum(1).mean()
    r = (y - torch.cat([f, td + aero], 1).detach() - g).reshape(B, L, 6)
    r = r - r.mean(1, keepdim=True)
    L_net = ((r / sig_w) ** 2).sum(2).mean()
    L_aphy = ((g / sig_w) ** 2).sum(1).mean()
    th = torch.stack([phys.p[k] for k in TRAIN])
    L_prior = (((th - th0_t) / scale_t) ** 2).sum()
    total = L_force + L_bp + L_aero + L_net + beta * L_aphy + lam * L_prior
    parts = {"force": L_force, "bp": L_bp, "aero": L_aero, "net": L_net, "aphy": L_aphy, "prior": L_prior}
    return total, {k: v.item() for k, v in parts.items()}


@torch.no_grad()
def window_row_loss(phys, net, V, sig_w, use_net=True, chunk=2048):
    """Per-row mean of the window-demeaned standardized squared residual on windows V, with or without the network."""
    out = torch.zeros(6, device=sig_w.device)
    n = 0
    for i in range(0, len(V["y"]), chunk):
        b = {k: v[i : i + chunk] for k, v in V.items()}
        B, L = b["y"].shape[:2]
        fl = lambda k: b[k].reshape(B * L, -1)
        yh = phys(fl("vb"), fl("w"), fl("u"))
        if use_net:
            yh = yh + net(fl("x"))
        r = (fl("y") - yh).reshape(B, L, 6)
        r = r - r.mean(1, keepdim=True)
        out += ((r / sig_w) ** 2).sum((0, 1))
        n += B * L
    return (out / n).cpu().numpy()


def train_pinn(
    tr: dict,
    va: dict,
    th0: Theta,
    sig,
    sig_w,
    sig_bp,
    beta: float,
    lam: float = 1e-3,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 60,
    batch: int = 64,
    patience: int = 8,
    seed: int = 0,
    device=None,
    x_clip: float = 3.0,
    out_bound: float = 3.0,
    hidden=(64, 64),
    row_gate: bool = True,
    verbose: bool = True,
    no_bp: bool = False,
    input_mode: str = "state",
    freeze_aero: bool = False,
):
    """Train one PINN member.

    tr / va: dicts of (W, 100, k) float32 window arrays. freeze_aero keeps m_r, m_p at their values in th0 (the tied
    airframe constant). Early stopping on the held-out L_net + L_force + L_aero. Returns (Theta, ResidualNet on cpu,
    history).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    phys = PhysLayer(th0).to(device)
    if freeze_aero:
        phys.p["m_r"].requires_grad_(False)
        phys.p["m_p"].requires_grad_(False)
    xs = tr["x"].reshape(-1, tr["x"].shape[-1])
    net = ResidualNet(xs.shape[1], hidden, 6, input_mode=input_mode, x_clip=x_clip, out_bound=out_bound)
    net.set_standardization(xs, sig_w)
    net.to(device)
    opt = torch.optim.Adam(
        [
            {"params": phys.parameters(), "lr": lr, "weight_decay": 0.0},
            {"params": net.parameters(), "lr": lr, "weight_decay": weight_decay},
        ]
    )
    T = {k: torch.as_tensor(v, device=device) for k, v in tr.items()}
    V = {k: torch.as_tensor(v, device=device) for k, v in va.items()}
    s = torch.as_tensor(sig, dtype=torch.float32, device=device)
    sw = torch.as_tensor(sig_w, dtype=torch.float32, device=device)
    sb = torch.as_tensor(sig_bp, dtype=torch.float32, device=device)
    th0_t = torch.tensor([float(getattr(th0, k)) for k in TRAIN], device=device)
    scale_t = th0_t.abs() + 0.1
    n = len(T["y"])
    best, best_state, wait = np.inf, None, 0
    hist = {"epoch": [], "train": [], "val": [], "val_parts": [], "theta": []}
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.as_tensor(rng.permutation(n), device=device)
        tot, nb = 0.0, 0
        phys.train()
        net.train()
        for i in range(0, n, batch):
            bt = {k: v[perm[i : i + batch]] for k, v in T.items()}
            loss, _ = losses(phys, net, bt, s, sw, sb, beta, th0_t, scale_t, lam, no_bp)
            opt.zero_grad()
            loss.backward()
            opt.step()
            phys.project()
            tot += loss.item()
            nb += 1
        phys.eval()
        net.eval()
        parts = {k: 0.0 for k in LOSS_TERMS}
        m = len(V["y"])
        with torch.no_grad():
            for i in range(0, m, 1024):
                bv = {k: v[i : i + 1024] for k, v in V.items()}
                _, pv = losses(phys, net, bv, s, sw, sb, beta, th0_t, scale_t, lam, no_bp)
                w_ = len(bv["y"]) / m
                for k in LOSS_TERMS:
                    parts[k] += pv[k] * w_
        val = parts["net"] + parts["force"] + parts["aero"]
        hist["epoch"].append(ep)
        hist["train"].append(tot / nb)
        hist["val"].append(val)
        hist["val_parts"].append(parts)
        hist["theta"].append({k: round(float(v.detach().cpu()), 4) for k, v in phys.p.items()})
        if verbose:
            rounded = {k: round(v, 3) for k, v in parts.items()}
            print(f"epoch {ep} train {tot / nb:.4f} val {val:.4f} {rounded} {time.time() - t0:.0f}s", flush=True)
        if val < best - 1e-4:
            best, wait = val, 0
            best_state = (copy.deepcopy(phys.state_dict()), copy.deepcopy(net.state_dict()))
        else:
            wait += 1
            if wait >= patience:
                break
    phys.load_state_dict(best_state[0])
    net.load_state_dict(best_state[1])
    phys.eval()
    net.eval()
    with_net, without = window_row_loss(phys, net, V, sw, True), window_row_loss(phys, net, V, sw, False)
    gate = (with_net < without) if row_gate else np.ones(6, bool)
    if row_gate and not gate.all():  # rows where the network does not help on held-out data output exactly zero
        lin = net.net[-1]
        with torch.no_grad():
            for k in np.flatnonzero(~gate):
                lin.weight[k].zero_()
                lin.bias[k].zero_()
    hist.update(
        {
            "best_val": best,
            "best_epoch": int(np.argmin(hist["val"])),
            "heldout_row_loss_net": with_net.round(4).tolist(),
            "heldout_row_loss_physics": without.round(4).tolist(),
            "row_gate": gate.astype(int).tolist(),
        }
    )
    return phys.theta(), net.cpu(), hist
