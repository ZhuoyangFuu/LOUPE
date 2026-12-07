"""Aerodynamic block: aero moment in the model, world-wind and aero-scale nuisance columns, saturation-aware input."""

import numpy as np, pandas as pd
from dataclasses import replace
from loupe.physics.phys_model import Theta, predict
from loupe.physics.nuisance_map import G_matrix, N_matrix
from loupe.physics.joint_solve import joint_solve
from loupe.parse.ulog import quat_to_R
from loupe.detect.pipeline import apply_u_source

TH = Theta(a1=10.0, d_x=1.1, d_y=1.2, d_z=1.5, b_r=8.5, b_p=9.6, b_y=0.5, m_r=-10.8, m_p=9.8)
SIG = np.array([0.04, 0.03, 0.08, 0.7, 1.3, 0.05])


def _rot_window(rng, L=100, W=6):
    """Windows with the body yawing (circling) and pitching, varying speed; returns u, vb, R."""
    t = np.linspace(0, 1, L)
    yaw = rng.uniform(-np.pi, np.pi, (W, 1)) + 1.5 * t[None]
    pitch = 0.15 * np.sin(4 * t)[None] + rng.normal(0, 0.05, (W, 1))
    q = np.stack(
        [
            np.cos(yaw / 2) * np.cos(pitch / 2),
            -np.sin(yaw / 2) * np.sin(pitch / 2),
            np.cos(yaw / 2) * np.sin(pitch / 2),
            np.sin(yaw / 2) * np.cos(pitch / 2),
        ],
        -1,
    )
    R = quat_to_R(q.reshape(-1, 4)).reshape(W, L, 3, 3)
    vb = np.stack([2 + 2 * t[None].repeat(W, 0), 0.5 * np.sin(3 * t)[None].repeat(W, 0), 0.1 * np.ones((W, L))], -1)
    u = np.clip(0.3 + 0.03 * rng.normal(size=(W, L, 4)), 0, 1)
    return u, vb, R


def test_predict_aero_moment_and_backward_compat():
    vb = np.array([[2.0, -1.0, 0.0]])
    w = np.zeros((1, 3))
    u = np.full((1, 4), 0.3)
    d = predict(vb, w, u, TH) - predict(vb, w, u, replace(TH, m_r=0.0, m_p=0.0))
    assert np.allclose(d, [[0, 0, 0, 10.8, 19.6, 0]])
    assert Theta(**{k: v for k, v in Theta().__dict__.items() if k not in ("m_r", "m_p")}).m_r == 0.0


def test_wind_columns_match_airspeed_model():
    """y_hat(vb - R^T W) - y_hat(vb) = N_W W exactly (the aero part is linear in airspeed)."""
    rng = np.random.default_rng(0)
    u, vb, R = _rot_window(rng, W=2)
    Wn = np.array([3.0, -2.0, 0.5])
    va = vb - np.einsum("wtkj,k->wtj", R, Wn)  # R^T W
    dy = predict(va, np.zeros_like(vb), u, TH) - predict(vb, np.zeros_like(vb), u, TH)
    N = N_matrix(u, TH, None, 0.17, aero=(vb, R))
    assert N.shape[-1] == 10
    assert np.allclose(np.einsum("wtij,j->wti", N[..., 7:], Wn), dy, atol=1e-9)
    assert np.allclose(N[..., 5, 6:], 0)  # no yaw entry in the aero block


def test_joint_solve_recovers_world_wind_and_aero_scale_not_rotor():
    rng = np.random.default_rng(2)
    u, vb, R = _rot_window(rng)
    N = N_matrix(u, TH, None, 0.17, aero=(vb, R))
    G = G_matrix(u, TH)
    nu = np.zeros(10)
    nu[6] = 0.2
    nu[7:] = [2.0, -3.0, 0.5]
    r = np.einsum("wtij,j->wti", N, nu) + rng.normal(0, 1, (6, 100, 6)) * SIG * 0.1
    out = joint_solve(r, N, G, SIG, mu=1.0, k_max=0.5, wind_max=10.0, s_bounds=(0.8, 1.25), w_max=3.0, c_max=0.05)
    assert out["s_anom"].max() < 0.02
    assert np.abs(out["nu"][:, 6] - 0.2).max() < 0.05 and np.abs(out["nu"][:, 7:9] - [2.0, -3.0]).max() < 0.5
    # without the aero block the same disturbance leaves a large residual
    out0 = joint_solve(r, N[..., :6], G, SIG, mu=1.0, s_bounds=(0.8, 1.25), w_max=3.0, c_max=0.05)
    assert out0["s_res"].mean() > 10 * out["s_res"].mean()


def test_saturation_aware_input():
    n = 50
    d = pd.DataFrame({f"u_{i}": np.full(n, 0.4) for i in range(4)})
    for i in range(4):
        d[f"u_pwm_{i}"] = 0.41
    d.loc[20:24, "u_2"] = 0.0
    d.loc[20:24, "u_pwm_2"] = 0.07
    e = apply_u_source(d, "sat", dilate=2)
    assert e["sat"].sum() == 9 and e.loc[22, "u_2"] == 0.07 and e.loc[0, "u_0"] == 0.4 and e.loc[18, "u_0"] == 0.41
    assert apply_u_source(d, "mixer") is d
