"""
Generate Figure 1: Convergence on the torus (existing paper figure).

Usage: python figure_torus.py
Reads: data/torus/
Output: figures/torus_convergence.png (or individual panels)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'torus')
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rc('text', usetex=True)
plt.rcParams.update({
    'font.size': 12, 'text.usetex': True,
    'text.latex.preamble': r'\usepackage{amsfonts, amsmath, amssymb, amsthm}',
})

EPS = 0.5
P_H = 1
M_RESAMP = 30
N_SAMP_LIST = [10, 30, 100, 300, 1000, 3000]

for method, prefix in [('three', 'three'), ('qot', 'quad')]:
    for dim in [1, 5, 10]:
        str_save = f'{prefix}{dim}_{EPS}_{P_H}_{M_RESAMP}'
        try:
            val_num = np.load(os.path.join(DATA_DIR, f'{str_save}_valnum.npy'))
            avlnp = np.load(os.path.join(DATA_DIR, f'{str_save}_avlnp.npy'))
            vs = np.load(os.path.join(DATA_DIR, f'{str_save}_vs.npy'))
            ns = np.load(os.path.join(DATA_DIR, f'{str_save}_ns.npy'))
        except FileNotFoundError:
            print(f"Skipping {str_save} (data not found)")
            continue

        lns = np.log(ns)
        lvs = np.log(vs)
        fit = np.polyfit(lns, lvs, 1)
        yspol = np.polyval(fit, lns)

        fig, ax = plt.subplots(figsize=(8, 6))
        for k in range(M_RESAMP):
            ax.loglog(N_SAMP_LIST, avlnp[:, k], '*', alpha=0.5, color='gray')
        ax.loglog(N_SAMP_LIST, vs, '.', markersize=9, mew=5,
                  label=r'Average value for each $n$', color='black')
        ax.loglog(np.exp(lns), np.exp(yspol),
                  label=f'Best linear fit, slope={np.round(fit[0], 2)}', color='blue')
        ax.set_title(rf'$d = {dim}$', fontsize=17)
        ax.set_xlabel(r'$n$', fontsize=17)
        ax.legend()
        fig.tight_layout()
        fname = os.path.join(FIG_DIR, f'{prefix}{dim}_{EPS}.png')
        fig.savefig(fname, format='png', dpi=320)
        plt.close(fig)
        print(f"Saved {fname} (slope={fit[0]:.2f})")
