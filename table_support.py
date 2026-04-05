"""
Print Table 2: Effective support at multiple tau thresholds.

Usage: python table_support.py
Reads: data/gaussian/bias1_d{2,5,10}.pkl (for seeds/config)
Note: Recomputes couplings for a few (n, rep) pairs to evaluate support at multiple tau.
      If data/gaussian/cached_couplings.pkl exists, uses that for speed.
"""

import pickle, numpy as np, os, sys
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from solvers import (sinkhorn_solve, qot_solve, three_solve, gd_solve,
                     compute_cost, effective_support)
from configs import get_gaussian_config, MATCHED_EPS
import ot as pot

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'gaussian')
CACHE = os.path.join(DATA_DIR, 'cached_couplings.pkl')

GD_EPS_THRESHOLD = 0.05
TEST_NS = [100, 300, 1000]
M_REPS = 5
TAUS = [1e-18, 1e-9, 1e-5]


def solve_method(C, a, method, eps):
    if method == 'eot':
        return sinkhorn_solve(C, a, a, eps)[0]
    elif method == 'qot':
        if eps < GD_EPS_THRESHOLD:
            return gd_solve(C, a, eps, 'qot')[0]
        else:
            return qot_solve(C, a, a, eps)[0]
    elif method == 'three':
        if eps < GD_EPS_THRESHOLD:
            return gd_solve(C, a, eps, 'three')[0]
        else:
            return three_solve(C, a, a, eps)[0]


def get_or_compute_couplings():
    if os.path.exists(CACHE):
        with open(CACHE, 'rb') as f:
            return pickle.load(f)

    print("Computing couplings (this takes ~15 min)...")
    couplings = {}
    for dim in [2, 5, 10]:
        M1, M2, S1, S2 = get_gaussian_config(dim)
        eps_m = MATCHED_EPS[dim]
        for n in TEST_NS:
            for rep in range(M_REPS):
                np.random.seed(70000 + n * 100 + rep)
                X = np.random.multivariate_normal(M1, np.eye(dim), n)
                Y = np.random.multivariate_normal(M2, S2, n)
                C = cdist(X, Y, 'sqeuclidean')
                a = np.ones(n) / n
                key = (dim, n, rep)
                couplings[key] = {
                    'ot': pot.emd(a, a, C, numItermax=10**7),
                    'eot': solve_method(C, a, 'eot', eps_m['eot']),
                    'qot': solve_method(C, a, 'qot', eps_m['qot']),
                    'three': solve_method(C, a, 'three', eps_m['three']),
                }
            print(f"  d={dim} n={n} done")

    with open(CACHE, 'wb') as f:
        pickle.dump(couplings, f)
    return couplings


couplings = get_or_compute_couplings()

tau_labels = [f'1e-{int(-np.log10(t))}' for t in TAUS]
methods = ['ot', 'eot', 'qot', 'three']

for dim in [2, 5, 10]:
    print(f"d={dim}:")
    print(f"  {'n':>5s}", end="")
    for tl in tau_labels:
        print(f"  | {'OT':>5s} {'EOT':>5s} {'QOT':>5s} {'3/2':>5s}", end="")
    print()
    print(f"  {'-' * (7 + 27 * len(TAUS))}")

    for n in TEST_NS:
        print(f"  {n:5d}", end="")
        for tau in TAUS:
            fracs = {m: [] for m in methods}
            for rep in range(M_REPS):
                for m in methods:
                    pi = couplings[(dim, n, rep)][m]
                    fracs[m].append(effective_support(pi, tau) / (n * n))
            means = {m: np.mean(fracs[m]) for m in methods}
            print(f"  | {means['ot']:.3f} {means['eot']:.3f} {means['qot']:.3f} {means['three']:.3f}", end="")
        print()
    print()
