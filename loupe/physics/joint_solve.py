"""Joint nuisance + sparse per-rotor anomaly solve per window.

Per window (W windows of L samples, 6 rows each):

    (nu, delta) = argmin_{nu in box, delta in [-1,0]^4}
                  sum_t || (r_t - N_t nu - G_t delta) / sigma ||^2 + mu ||delta||_1
    lambda = 1 + delta

nu = (s-1, w_x, w_y, w_z, c_x, c_y). Only delta is penalized, so the solve prefers to explain the
residual as nuisance when it can.

Because delta <= 0, ||delta||_1 = -1^T delta is *linear*, so the whole problem is a small
box-constrained QP in x = [nu; delta] (10 unknowns):

    min_x  1/2 x^T H x - b^T x,   H = sum_t M_t^T M_t,  b = sum_t M_t^T r_t + (mu/2) [0_6; 1_4],
    M_t = [N_t, G_t] / sigma,  lo <= x <= hi.

An alternating scheme (nu in closed form, delta by coordinate descent) has the same fixed point but
converges slowly when the nuisance and rotor columns are nearly collinear (constant u). We solve the
QP exactly with a batched projected-Newton / active-set iteration (identical objective, same
constraints), with projected-gradient fallback steps for safety.

With the aero block (N has 10 columns, nuisance_map.N_matrix(aero=...)) nu gains (k, W_n, W_e, W_d), boxed by
|k| <= k_max and |W_j| <= wind_max; NU_DIM below is the default (6) and the solve reads the size from N.

Modes: ``'joint'`` (default), ``'sequential'`` (nu first with delta = 0, then delta on the remainder),
``'no_nuisance'`` (delta only).
"""

from __future__ import annotations

import numpy as np

NU_DIM, DELTA_DIM = 6, 4
X_DIM = NU_DIM + DELTA_DIM


def nu_bounds(s_bounds=(0.7, 1.5), w_max=10.0, c_max=0.1, k_max=None, wind_max=None, yaw_max=None, wz_max=None):
    """Box of the nuisance vector. ``wz_max``: box of the third external-force component (body z, or world down with
    the world-frame force columns); None = w_max."""
    wz = w_max if wz_max is None else wz_max
    lo = [s_bounds[0] - 1.0, -w_max, -w_max, -wz, -c_max, -c_max]
    hi = [s_bounds[1] - 1.0, w_max, w_max, wz, c_max, c_max]
    if k_max is not None:
        lo += [-k_max, -wind_max, -wind_max, -wind_max]
        hi += [k_max, wind_max, wind_max, wind_max]
    if yaw_max:
        lo += [-yaw_max]
        hi += [yaw_max]
    return np.array(lo), np.array(hi)


def _box_qp(H, b, lo, hi, iters=40, tol=1e-9):
    """Batched min 1/2 x^T H x - b^T x s.t. lo <= x <= hi. H: (W,n,n) PSD, b: (W,n), lo/hi: (n,).

    Projected Newton with active-set identification and a backtracking line search along the
    projected Newton direction (Bertsekas 1982). A relative ridge of 1e-9 keeps the solves finite when
    the nuisance and rotor columns are collinear (constant u); it also acts as a minimum-norm tie-break
    among equivalent explanations.
    """
    W, n, _ = H.shape
    eye = np.eye(n)
    scale = np.trace(H, axis1=1, axis2=2)[:, None, None] / n + 1e-30
    Hr = H + 1e-9 * scale * eye

    def f(x):
        return 0.5 * np.einsum("wi,wij,wj->w", x, Hr, x) - np.einsum("wi,wi->w", b, x)

    x = np.clip(np.zeros((W, n)), lo, hi)
    fx = f(x)
    alive = np.ones(W, bool)
    for _ in range(iters):
        grad = np.einsum("wij,wj->wi", Hr, x) - b
        active = ((x <= lo + 1e-12) & (grad > 0)) | ((x >= hi - 1e-12) & (grad < 0))
        # projected gradient norm as convergence test
        pg = np.where(active, 0.0, grad)
        alive &= np.abs(pg).max(1) > tol * (1.0 + np.abs(b).max(1))
        if not alive.any():
            break
        Hm = np.where(active[:, :, None], eye[None], Hr)
        bm = np.where(active, x, b)
        xn = np.linalg.solve(Hm, bm[..., None])[..., 0]
        d = xn - x
        alpha = np.ones(W)
        accepted = ~alive
        xbest = x.copy()
        fbest = fx.copy()
        for _k in range(16):
            xt = np.clip(x + alpha[:, None] * d, lo, hi)
            ft = f(xt)
            ok = (~accepted) & (ft < fx - 1e-12 * (1.0 + np.abs(fx)))
            xbest[ok] = xt[ok]
            fbest[ok] = ft[ok]
            accepted |= ok
            if accepted.all():
                break
            alpha[~accepted] *= 0.5
        alive &= accepted  # windows with no decrease along the projected Newton path are converged
        x, fx = xbest, fbest
    return x


def joint_solve(
    r,
    N,
    G,
    sigma,
    mu=0.1,
    outer_iters=30,
    s_bounds=(0.7, 1.5),
    w_max=10.0,
    c_max=0.1,
    mode="joint",
    nu_prior_scale=None,
    nu_prior_weight=0.0,
    nu_prior_mean=None,
    k_max=0.5,
    wind_max=10.0,
    yaw_max=None,
    wz_max=None,
):
    """Solve for all windows at once.

    r: (W,L,6) residual; N: (W,L,6,6); G: (W,L,6,4); sigma: (6,) healthy residual std.
    Returns dict with nu (W,6), delta (W,4), lam (W,4), r_final (W,L,6) standardized final residual,
    s_res (W,) mean squared standardized residual (= mean_t r^T Sigma^-1 r with diagonal Sigma),
    s_anom (W,) = ||1-lambda||_1, motor_idx (W,).
    """
    r = np.asarray(r, float)
    N = np.asarray(N, float)
    G = np.asarray(G, float)
    sigma = np.asarray(sigma, float)
    W, L, _ = r.shape
    NU_DIM = N.shape[-1]
    rs = r / sigma
    M = np.concatenate([N, G], axis=-1) / sigma[None, None, :, None]  # (W,L,6,10)
    H = np.einsum("wtij,wtik->wjk", M, M)
    b = np.einsum("wtij,wti->wj", M, rs)
    b[:, NU_DIM:] += mu / 2.0
    if nu_prior_scale is not None and nu_prior_weight > 0:
        # soft quadratic prior: weight * sum_k ((nu_k - mean_k)/scale_k)^2, in units of standardized residual squares
        # (weight = 100 means a 1-scale deviation costs as much as a 1-sigma residual over 100 samples)
        pw = nu_prior_weight / np.asarray(nu_prior_scale, float) ** 2
        H[:, :NU_DIM, :NU_DIM] += 2.0 * np.diag(pw)[None]  # objective is 1/2 x^T H x - b^T x  <=> sum of squares
        if nu_prior_mean is not None:
            b[:, :NU_DIM] += 2.0 * pw * np.asarray(nu_prior_mean, float)
    has_aero = NU_DIM - (1 if yaw_max else 0) > 6  # aero block (4 columns) and / or bounded yaw trim (1 column, last)
    lo_nu, hi_nu = nu_bounds(
        s_bounds, w_max, c_max, *((k_max, wind_max) if has_aero else (None, None)), yaw_max=yaw_max, wz_max=wz_max
    )
    lo = np.concatenate([lo_nu, -np.ones(DELTA_DIM)])
    hi = np.concatenate([hi_nu, np.zeros(DELTA_DIM)])
    nu = np.zeros((W, NU_DIM))
    delta = np.zeros((W, DELTA_DIM))
    if mode == "joint":
        x = _box_qp(H, b, lo, hi, iters=outer_iters)
        nu, delta = x[:, :NU_DIM], x[:, NU_DIM:]
    elif mode == "sequential":
        nu = _box_qp(H[:, :NU_DIM, :NU_DIM], b[:, :NU_DIM], lo_nu, hi_nu, iters=outer_iters)
        b2 = b[:, NU_DIM:] - np.einsum("wij,wj->wi", H[:, NU_DIM:, :NU_DIM], nu)
        delta = _box_qp(H[:, NU_DIM:, NU_DIM:], b2, lo[NU_DIM:], hi[NU_DIM:], iters=outer_iters)
    elif mode == "no_nuisance":
        delta = _box_qp(H[:, NU_DIM:, NU_DIM:], b[:, NU_DIM:], lo[NU_DIM:], hi[NU_DIM:], iters=outer_iters)
    else:
        raise ValueError(mode)
    x = np.concatenate([nu, delta], 1)
    r_final = rs - np.einsum("wtij,wj->wti", M, x)
    return {
        "nu": nu,
        "delta": delta,
        "lam": 1.0 + delta,
        "r_final": r_final,
        "s_res": (r_final**2).sum(-1).mean(-1),
        "s_anom": np.abs(delta).sum(-1),
        "motor_idx": np.argmin(1.0 + delta, axis=1),
    }


def select_mu(r, N, G, sigma, mu_grid=(0.01, 0.03, 0.1, 0.3, 1.0), p99_max=0.05, **kw):
    """Smallest mu whose 99th percentile of ||delta||_1 on healthy calibration windows is under p99_max."""
    stats = {}
    for mu in mu_grid:
        d = joint_solve(r, N, G, sigma, mu=mu, **kw)["s_anom"]
        stats[mu] = float(np.percentile(d, 99))
        if stats[mu] < p99_max:
            return mu, stats
    return max(mu_grid), stats
