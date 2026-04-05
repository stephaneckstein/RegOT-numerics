"""
Generate data for the torus example (Section A.1-A.2 of the paper).
Self-transport on the flat torus T^d with L^1 cost, for QOT and 3/2-OT.
Reproduces Figure 1 of the paper.

Usage: python generate_torus_data.py
Output: data/torus/*.npy
"""

import numpy as np
from scipy.special import gamma
import os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from solvers import qot_solve, three_solve

SAVE_DIR = os.path.join(os.path.dirname(__file__), 'data', 'torus')
os.makedirs(SAVE_DIR, exist_ok=True)

EPS = 0.5
P_H = 1
M_RESAMP = 30
N_SAMP_LIST = [10, 30, 100, 300, 1000, 3000]


def samp_mu(k, dim):
    return np.random.random_sample([k, dim])


def d_fun(x, y, p=1):
    """L^p distance on the flat torus [0,1)^d."""
    diff = x[:, None, :] - y[None, :, :]
    diff_var = np.repeat(diff[:, :, :, None], 3, axis=3)
    diff_var[:, :, :, 0] += np.ones_like(diff)
    diff_var[:, :, :, 1] -= np.ones_like(diff)
    diff_var = np.min(np.abs(diff_var), axis=3)
    if p == 1:
        return np.sum(diff_var, axis=2)
    else:
        return (np.sum(diff_var ** p, axis=2)) ** (1 / p)


def norm_eval(x, p=1):
    diff_x = np.repeat(x[:, :, None], 3, axis=2)
    diff_x[:, :, 0] += np.ones_like(x)
    diff_x[:, :, 1] -= np.ones_like(x)
    diff_x = np.min(np.abs(diff_x), axis=2)
    if p == 1:
        return np.sum(diff_x, axis=1)
    else:
        return (np.sum(diff_x ** p, axis=1)) ** (1 / p)


def eval_int(c, dim, k_iter=10**7, max_iter=10, p=1, exponent=2):
    val = 0
    for i in range(1, max_iter + 1):
        samp = samp_mu(k_iter, dim)
        val = ((i - 1) / i) * val + np.mean(np.maximum(2 * c - norm_eval(samp, p=p)**2, 0)**exponent) / i
    return val


def find_c(dim, eps, exponent=2, lb=0, ub=None, p=1, steps=20, k_iter=10**6, max_iter=10):
    if ub is None:
        ub = dim
    target = eps**exponent if exponent == 2 else eps
    lbv, ubv = lb, ub
    for ind in range(steps):
        mid_val = (lbv + ubv) / 2
        vm = eval_int(mid_val, dim, k_iter=k_iter, max_iter=max_iter, p=p, exponent=exponent)
        if target < vm:
            ubv = mid_val
        else:
            lbv = mid_val
    return (ubv + lbv) / 2


def get_num_val(dim, eps, method='qot', p=1, steps=20, k_iter=10**6, max_iter=10,
                n_samp=10**7, reps=100):
    exponent = 2 if method == 'three' else 1
    c_num = find_c(dim, eps, exponent=exponent, steps=steps, k_iter=k_iter, max_iter=max_iter)
    x = samp_mu(n_samp, dim)
    y = samp_mu(n_samp, dim)
    if method == 'qot':
        den_num = np.maximum(2 * c_num - norm_eval(x - y, p=p)**2, 0) / eps
        for r in range(reps - 1):
            den_num += np.maximum(2 * c_num - norm_eval(x - y, p=p)**2, 0) / eps
        den_num /= reps
        val = np.mean(norm_eval(x - y, p=p)**2 * den_num)
        val += eps / 2 * np.mean(den_num**2)
    elif method == 'three':
        den_num = np.maximum(2 * c_num - norm_eval(x - y, p=p)**2, 0)**2 / eps**2
        for r in range(reps - 1):
            den_num += np.maximum(2 * c_num - norm_eval(x - y, p=p)**2, 0)**2 / eps**2
        den_num /= reps
        val = np.mean(norm_eval(x - y, p=p)**2 * den_num)
        val += eps * (2 / 3) * np.mean(den_num**1.5)
    return val


def run_experiment(dim, method):
    print(f"\n{'='*60}")
    print(f"Torus: d={dim}, method={method}, eps={EPS}")
    print(f"{'='*60}")

    solver = qot_solve if method == 'qot' else three_solve
    prefix = 'quad' if method == 'qot' else 'three'

    # Population value
    print("Computing population value...")
    val_num = get_num_val(dim, EPS, method=method, k_iter=10**6, n_samp=10**6, reps=10)
    print(f"Population value: {val_num:.6f}")

    str_save = f'{prefix}{dim}_{EPS}_{P_H}_{M_RESAMP}'
    np.save(os.path.join(SAVE_DIR, f'{str_save}_valnum.npy'), val_num)

    div_av_list = []
    bias_list = []
    all_vals_list = []

    for n in N_SAMP_LIST:
        print(f"  n={n}...")
        vals_n = []
        ws = np.ones(n) / n
        for rep in range(M_RESAMP):
            x = samp_mu(n, dim)
            y = samp_mu(n, dim)
            d_mat = d_fun(x, y, p=P_H)**2
            pi, _ = solver(d_mat, ws, ws, EPS)
            cost = np.sum(pi * d_mat)
            den = pi / np.outer(ws, ws)
            if method == 'qot':
                cost += EPS / 2 * np.mean(den**2)
            else:
                cost += EPS * (2 / 3) * np.mean(den**1.5)
            vals_n.append(cost)
        vals_n = np.array(vals_n)
        np.save(os.path.join(SAVE_DIR, f'{str_save}_{n}.npy'), vals_n)
        all_vals_list.append(np.abs(vals_n - val_num))
        div_av_list.append(np.mean(np.abs(vals_n - val_num)))
        bias_list.append(np.abs(np.mean(vals_n - val_num)))

    ns = np.array(N_SAMP_LIST)
    vs = np.array(div_av_list)
    bs = np.array(bias_list)
    avlnp = np.array(all_vals_list)

    np.save(os.path.join(SAVE_DIR, f'{str_save}_ns.npy'), ns)
    np.save(os.path.join(SAVE_DIR, f'{str_save}_vs.npy'), vs)
    np.save(os.path.join(SAVE_DIR, f'{str_save}_bs.npy'), bs)
    np.save(os.path.join(SAVE_DIR, f'{str_save}_avlnp.npy'), avlnp)

    fit = np.polyfit(np.log(ns), np.log(vs), 1)
    print(f"  Slope: {fit[0]:.2f}")


if __name__ == "__main__":
    for dim in [1, 5, 10]:
        for method in ['three', 'qot']:
            run_experiment(dim, method)
    print("\nDone! Data saved to", SAVE_DIR)
