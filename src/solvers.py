"""
Solvers for regularized optimal transport:
- QOT: quadratic regularization (Tsallis alpha=2)
- ThreeOT: 3/2 regularization (Tsallis alpha=3/2)
- EOT: entropic regularization (Sinkhorn)
- OT: unregularized (via POT library)

Also: closed-form OT and EOT for Gaussian marginals.
"""

import numpy as np
from scipy.linalg import sqrtm
import ot as pot


# ============================================================
# QOT solver (cyclic projection, Algorithm 1 of Lorenz & Mahler 2019)
# ============================================================

def qot_solve(C, a, b, eps, max_iter=10**6, err_th=5e-7, test_i=100):
    """Quadratic regularized OT. Returns (coupling, iterations)."""
    n, m = C.shape
    m1 = a.reshape(-1, 1)
    m2 = b.reshape(1, -1)
    alpha = np.zeros((n, 1))
    beta = np.zeros((1, m))
    iters = max_iter
    for i in range(max_iter):
        rho = -np.minimum(alpha + beta - C, 0)
        alpha = eps - np.sum(m2 * (rho + beta - C), axis=1, keepdims=True)
        beta = eps - np.sum(m1 * (rho + alpha - C), axis=0, keepdims=True)
        con = np.mean(alpha) - np.mean(beta)
        beta += con
        alpha -= con
        if i % test_i == 0:
            pi = np.outer(m1, m2) * np.maximum(alpha + beta - C, 0) / eps
            err = np.sum(np.abs(np.sum(pi, axis=1) - a))
            if err <= err_th:
                iters = i + 1
                break
    pi = np.outer(m1, m2) * np.maximum(alpha + beta - C, 0) / eps
    return pi, iters


# ============================================================
# ThreeOT solver (cyclic projection)
# ============================================================

def _solve_quad_weight(b, c, nu):
    n, m = b.shape
    b_m = 2 * np.sum(b * nu, axis=1, keepdims=True)
    c_m = np.sum(nu * b**2, axis=1, keepdims=True) - c
    diff_sq = b_m**2 - 4 * c_m
    ind_pos = np.where(diff_sq[:, 0] >= 0)[0]
    alpha = np.zeros([n, 1])
    alpha[ind_pos, 0] = (-b_m[ind_pos, 0] + np.sqrt(diff_sq[ind_pos, 0])) / 2
    mask = np.ones(n, dtype=bool)
    mask[ind_pos] = False
    alpha[mask, 0] = -np.mean(b[mask, :], axis=1)
    return alpha


def _solve_quad_weight_rev(b, c, nu):
    n, m = b.shape
    b_m = 2 * np.sum(b * nu, axis=0, keepdims=True)
    c_m = np.sum(nu * b**2, axis=0, keepdims=True) - c
    diff_sq = b_m**2 - 4 * c_m
    ind_pos = np.where(diff_sq[0, :] >= 0)[0]
    alpha = np.zeros([1, m])
    alpha[0, ind_pos] = (-b_m[0, ind_pos] + np.sqrt(diff_sq[0, ind_pos])) / 2
    mask = np.ones(m, dtype=bool)
    mask[ind_pos] = False
    alpha[0, mask] = -np.mean(b[:, mask], axis=0)
    return alpha


def three_solve(C, a, b, eps, max_iter=10**5, err_th=5e-7, test_i=100):
    """3/2 regularized OT. Returns (coupling, iterations)."""
    n, m = C.shape
    m1 = a.reshape(-1, 1)
    m2 = b.reshape(1, -1)
    alpha = np.zeros((n, 1))
    beta = np.zeros((1, m))
    iters = max_iter
    for i in range(max_iter):
        rho = -np.minimum(alpha + beta - C, 0)
        alpha = _solve_quad_weight(rho - C + beta, eps**2, m2)
        beta = _solve_quad_weight_rev(rho - C + alpha, eps**2, m1)
        con = np.mean(alpha) - np.mean(beta)
        beta += con
        alpha -= con
        if i % test_i == 0:
            pi = np.outer(m1, m2) * np.maximum(alpha + beta - C, 0)**2 / eps**2
            err = np.sum(np.abs(np.sum(pi, axis=1) - a))
            if err <= err_th:
                iters = i + 1
                break
    pi = np.outer(m1, m2) * np.maximum(alpha + beta - C, 0)**2 / eps**2
    return pi, iters


# ============================================================
# GD solver with annealing (for small eps)
# ============================================================

def gd_solve(C, a, eps, regularizer='qot', max_iter=10**5,
             eta_start=None, eta_end=None, err_th=5e-7):
    """Gradient descent with geometric annealing. Returns (coupling, iterations)."""
    n = len(a)
    if eta_start is None:
        eta_start = 10 * eps
    if eta_end is None:
        eta_end = eps / 2

    # Mass-1 initialization
    ab_flat = np.outer(a, a).ravel()
    c_flat = C.ravel()
    if regularizer == 'qot':
        mass_fn = lambda s: np.sum(ab_flat * np.maximum(2 * s - c_flat, 0)) / eps
    else:
        mass_fn = lambda s: np.sum(ab_flat * np.maximum(2 * s - c_flat, 0)**2) / eps**2
    s_lo, s_hi = 0.0, float(np.max(C))
    while mass_fn(s_hi) < 1.0:
        s_hi *= 2
    for _ in range(100):
        s_mid = (s_lo + s_hi) / 2
        if mass_fn(s_mid) < 1.0:
            s_lo = s_mid
        else:
            s_hi = s_mid
    s = (s_lo + s_hi) / 2
    alpha = np.full(n, s)
    beta = np.full(n, s)

    iters = max_iter
    for i in range(max_iter):
        t = i / max(max_iter - 1, 1)
        eta = eta_start * (eta_end / eta_start) ** t
        tau = eta * n

        s = alpha[:, None] + beta[None, :] - C
        if regularizer == 'qot':
            pi = np.outer(a, a) * np.maximum(s, 0) / eps
        else:
            pi = np.outer(a, a) * np.maximum(s, 0)**2 / eps**2

        alpha += tau * (a - pi.sum(axis=1))
        beta += tau * (a - pi.sum(axis=0))
        con = (np.mean(alpha) - np.mean(beta)) / 2
        alpha -= con
        beta += con

        if i % 1000 == 0 and i > 0:
            merr = np.sum(np.abs(pi.sum(axis=1) - a))
            if merr < err_th:
                iters = i + 1
                break

    s = alpha[:, None] + beta[None, :] - C
    if regularizer == 'qot':
        pi = np.outer(a, a) * np.maximum(s, 0) / eps
    else:
        pi = np.outer(a, a) * np.maximum(s, 0)**2 / eps**2
    return pi, iters


# ============================================================
# Sinkhorn (stabilized multiplicative)
# ============================================================

def sinkhorn_solve(C, a, b, eps, max_iter=10**5, err_th=5e-7, test_i=10, absorb_every=20):
    """Stabilized multiplicative Sinkhorn. Returns (coupling, iterations)."""
    n = len(a)
    f = np.zeros(n)
    g = np.zeros(n)
    u = np.ones(n)
    v = np.ones(n)
    K = np.exp(-(C - f[:, None] - g[None, :]) / eps)
    iters = max_iter
    for i in range(max_iter):
        v = b / (K.T @ u)
        u = a / (K @ v)
        if (i + 1) % absorb_every == 0:
            f += eps * np.log(np.maximum(u, 1e-300))
            g += eps * np.log(np.maximum(v, 1e-300))
            K = np.exp(-(C - f[:, None] - g[None, :]) / eps)
            u = np.ones(n)
            v = np.ones(n)
        if i % test_i == 0 and i > 0:
            pi = u[:, None] * K * v[None, :]
            err = np.sum(np.abs(pi.sum(axis=1) - a)) + np.sum(np.abs(pi.sum(axis=0) - b))
            if err < err_th:
                iters = i + 1
                break
    pi = u[:, None] * K * v[None, :]
    return pi, iters


# ============================================================
# Cost computation
# ============================================================

def compute_cost(pi, C, a, eps, regularizer):
    """Compute full regularized transport cost."""
    transport = np.sum(pi * C)
    ab = np.outer(a, a)
    if regularizer == 'ot':
        return transport
    elif regularizer == 'eot':
        mask = pi > 1e-300
        kl = np.sum(pi[mask] * np.log(pi[mask] / ab[mask]))
        return transport + eps * kl
    elif regularizer == 'qot':
        density = pi / ab
        return transport + (eps / 2.0) * np.sum(ab * density**2)
    elif regularizer == 'three':
        density = pi / ab
        return transport + eps * (2.0 / 3.0) * np.sum(ab * density**1.5)


def effective_support(pi, tau=1e-7):
    """Number of entries carrying (1-tau) of total mass."""
    flat = np.sort(pi.ravel())[::-1]
    cs = np.cumsum(flat)
    return int(np.searchsorted(cs, (1.0 - tau) * cs[-1]) + 1)


# ============================================================
# Gaussian closed forms
# ============================================================

def ot_gaussian(m1, m2, S1, S2):
    """Squared 2-Wasserstein distance between N(m1,S1) and N(m2,S2)."""
    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    S1, S2 = np.asarray(S1, dtype=float), np.asarray(S2, dtype=float)
    S1_half = np.real(sqrtm(S1))
    M = np.real(sqrtm(S1_half @ S2 @ S1_half))
    return np.linalg.norm(m1 - m2)**2 + np.trace(S1) + np.trace(S2) - 2 * np.trace(M)


def eot_gaussian(m1, m2, S1, S2, eps):
    """Entropic OT between N(m1,S1) and N(m2,S2).
    Formula from Mallasto, Gerolin, Minh (2021)."""
    m1, m2 = np.asarray(m1, dtype=float), np.asarray(m2, dtype=float)
    S1, S2 = np.asarray(S1, dtype=float), np.asarray(S2, dtype=float)
    d = len(m1)
    sigma2 = eps / 2.0
    S1_half = np.real(sqrtm(S1))
    inner = 4.0 * S1_half @ S2 @ S1_half + sigma2**2 * np.eye(d)
    D_sigma = np.real(sqrtm(inner))
    B2 = (np.trace(S1) + np.trace(S2) - np.trace(D_sigma)
           + d * sigma2 * (1.0 - np.log(2.0 * sigma2))
           + sigma2 * np.log(np.linalg.det(D_sigma + sigma2 * np.eye(d))))
    return np.linalg.norm(m1 - m2)**2 + B2
