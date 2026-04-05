"""
Generate data for the Gaussian example (Section A.3 of the paper).
Compares OT, EOT, QOT, 3/2-OT between two Gaussians in d=2,5,10.

Usage: python generate_gaussian_data.py
Output: data/gaussian/bias1_d{2,5,10}.pkl
"""

import numpy as np
import pickle, time, os, sys
from scipy.spatial.distance import cdist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from solvers import (sinkhorn_solve, qot_solve, three_solve, gd_solve,
                     compute_cost, effective_support, ot_gaussian, eot_gaussian)
from configs import get_gaussian_config, MATCHED_EPS
import ot as pot

SAVE_DIR = os.path.join(os.path.dirname(__file__), 'data', 'gaussian')
os.makedirs(SAVE_DIR, exist_ok=True)

N_SAMPLES = [10, 30, 100, 300, 1000, 3000]
M_REPS = 30
M_REPS_LARGE = 15
SEED_BASE = 42
GD_EPS_THRESHOLD = 0.05


def solve_method(C, a, method, eps):
    if method == 'eot':
        pi, nit = sinkhorn_solve(C, a, a, eps)
        val = compute_cost(pi, C, a, eps, 'eot')
    elif method == 'qot':
        if eps < GD_EPS_THRESHOLD:
            pi, nit = gd_solve(C, a, eps, 'qot')
        else:
            pi, nit = qot_solve(C, a, a, eps)
        val = compute_cost(pi, C, a, eps, 'qot')
    elif method == 'three':
        if eps < GD_EPS_THRESHOLD:
            pi, nit = gd_solve(C, a, eps, 'three')
        else:
            pi, nit = three_solve(C, a, a, eps)
        val = compute_cost(pi, C, a, eps, 'three')
    return pi, val, nit


def main():
    methods = ['eot', 'qot', 'three']
    all_methods = ['ot'] + methods

    for dim in [2, 5, 10]:
        cache_file = os.path.join(SAVE_DIR, f'bias1_d{dim}.pkl')
        if os.path.exists(cache_file):
            print(f"d={dim}: already cached, skipping")
            continue

        M1, M2, S1, S2 = get_gaussian_config(dim)
        ot_pop = ot_gaussian(M1, M2, S1, S2)
        eps_m = MATCHED_EPS[dim]

        print(f"\n{'='*60}")
        print(f"d={dim}, OT(P,Q)={ot_pop:.4f}, eps={eps_m}")
        print(f"{'='*60}")

        # Population references
        pop_refs = {'ot': ot_pop}
        pop_refs['eot'] = eot_gaussian(M1, M2, S1, S2, eps_m['eot'])
        print(f"EOT pop (analytical): {pop_refs['eot']:.4f}")

        n_ref = 20000
        a_ref = np.ones(n_ref) / n_ref
        for method in ['qot', 'three']:
            eps = eps_m[method]
            np.random.seed(99999)
            X = np.random.multivariate_normal(M1, S1, n_ref)
            Y = np.random.multivariate_normal(M2, S2, n_ref)
            C_ref = cdist(X, Y, 'sqeuclidean')
            _, val_ref, nit_ref = solve_method(C_ref, a_ref, method, eps)
            pop_refs[method] = val_ref
            print(f"{method} pop (N={n_ref} proxy): {val_ref:.4f}, iters={nit_ref}")
            del X, Y, C_ref

        # Convergence experiment
        print("\nRunning convergence...")
        values = {m: np.zeros((len(N_SAMPLES), M_REPS)) for m in all_methods}
        supports = {m: np.zeros((len(N_SAMPLES), M_REPS)) for m in all_methods}
        eff_supports = {m: np.zeros((len(N_SAMPLES), M_REPS)) for m in all_methods}
        iters_log = {m: np.zeros((len(N_SAMPLES), M_REPS)) for m in all_methods}

        for ni, n in enumerate(N_SAMPLES):
            t0 = time.time()
            m_reps_n = M_REPS_LARGE if n >= 3000 else M_REPS
            for rep in range(m_reps_n):
                np.random.seed(SEED_BASE + n * 1000 + rep)
                X = np.random.multivariate_normal(M1, S1, n)
                Y = np.random.multivariate_normal(M2, S2, n)
                C = cdist(X, Y, 'sqeuclidean')
                a = np.ones(n) / n

                pi_ot = pot.emd(a, a, C, numItermax=10**7)
                values['ot'][ni, rep] = np.sum(pi_ot * C)
                supports['ot'][ni, rep] = np.sum(pi_ot > 0)
                eff_supports['ot'][ni, rep] = effective_support(pi_ot)

                for m in methods:
                    pi, val, nit = solve_method(C, a, m, eps_m[m])
                    values[m][ni, rep] = val
                    supports[m][ni, rep] = np.sum(pi > 0)
                    eff_supports[m][ni, rep] = effective_support(pi)
                    iters_log[m][ni, rep] = nit

            elapsed = time.time() - t0
            for m in all_methods:
                v = values[m][ni, :m_reps_n]
                merr = np.mean(np.abs(v - pop_refs[m]))
                ef = np.mean(eff_supports[m][ni, :m_reps_n] / (n * n))
                print(f"  n={n:4d} {m:6s}: |err|={merr:.4f} eff_supp={ef:.4f}")
            print(f"  ({elapsed:.1f}s)")

            data = {
                'dim': dim, 'eps_matched': eps_m, 'pop_refs': pop_refs,
                'n_samples': N_SAMPLES[:ni + 1],
                'values': {m: values[m][:ni + 1] for m in all_methods},
                'supports': {m: supports[m][:ni + 1] for m in all_methods},
                'eff_supports': {m: eff_supports[m][:ni + 1] for m in all_methods},
                'iters': {m: iters_log[m][:ni + 1] for m in all_methods},
                'm_reps': M_REPS, 'm_reps_large': M_REPS_LARGE,
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(data, f)

        print(f"d={dim} complete!")


if __name__ == "__main__":
    main()
