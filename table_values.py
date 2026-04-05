"""
Print Table 1: Mean regularized transport costs at matched bias ~ 1.

Usage: python table_values.py
Reads: data/gaussian/bias1_d{2,5,10}.pkl
"""

import pickle, numpy as np, os, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from solvers import ot_gaussian, eot_gaussian
from configs import get_gaussian_config, MATCHED_EPS

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'gaussian')

for dim in [2, 5, 10]:
    fname = os.path.join(DATA_DIR, f'bias1_d{dim}.pkl')
    if not os.path.exists(fname):
        print(f"d={dim}: data not found, skipping")
        continue
    with open(fname, 'rb') as f:
        data = pickle.load(f)

    M1, M2, S1, S2 = get_gaussian_config(dim)
    ot_pop = ot_gaussian(M1, M2, S1, S2)
    eot_pop = eot_gaussian(M1, M2, S1, S2, MATCHED_EPS[dim]['eot'])

    ns = data['n_samples']
    values = data['values']
    eps_m = MATCHED_EPS[dim]

    print(f"d={dim}, eps1={eps_m['eot']}, eps2={eps_m['qot']}, eps3={eps_m['three']}")
    print(f"  {'n':>5s}  {'OT':>7s}  {'EOT':>7s}  {'QOT':>7s}  {'3/2-OT':>7s}")
    print(f"  {'-'*42}")
    for ni in range(len(ns)):
        n = ns[ni]
        nreps = max(int(np.sum(values['ot'][ni, :] != 0)), 1)
        mv = {m: np.mean(values[m][ni, :nreps]) for m in ['ot', 'eot', 'qot', 'three']}
        print(f"  {n:5d}  {mv['ot']:7.2f}  {mv['eot']:7.2f}  {mv['qot']:7.2f}  {mv['three']:7.2f}")
    print(f"  {'inf':>5s}  {ot_pop:7.2f}  {eot_pop:7.2f}  {'---':>7s}  {'---':>7s}")
    print()
