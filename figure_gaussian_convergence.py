"""
Generate Figure 2: Convergence for Gaussian example (4 methods x 3 dimensions).

Usage: python figure_gaussian_convergence.py
Reads: data/gaussian/bias1_d{2,5,10}.pkl
Output: figures/gauss_conv_{method}_d{dim}.png (12 panels)
"""

import pickle, numpy as np, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'gaussian')
FIG_DIR = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rc('text', usetex=True)
plt.rcParams.update({
    'font.size': 12, 'text.usetex': True,
    'text.latex.preamble': r'\usepackage{amsfonts, amsmath, amssymb, amsthm}',
})

METHODS = ['ot', 'eot', 'qot', 'three']
LABELS = {'ot': 'OT', 'eot': 'EOT', 'qot': 'QOT', 'three': r'$\frac{3}{2}$-OT'}
COLORS = {'ot': 'tab:green', 'eot': 'tab:red', 'qot': 'tab:blue', 'three': 'tab:orange'}

for dim in [2, 5, 10]:
    fname = os.path.join(DATA_DIR, f'bias1_d{dim}.pkl')
    if not os.path.exists(fname):
        print(f"Skipping d={dim} (data not found)")
        continue
    with open(fname, 'rb') as f:
        data = pickle.load(f)

    n_samples = data['n_samples']
    values = data['values']
    pop = data['pop_refs']

    for m in METHODS:
        errors = np.abs(values[m] - pop[m])
        n_reps_per = np.array([max(int(np.sum(values[m][ni, :] != 0)), 1)
                               for ni in range(len(n_samples))])
        mean_errors = np.array([np.mean(errors[ni, :n_reps_per[ni]])
                                for ni in range(len(n_samples))])

        lns = np.log(np.array(n_samples, dtype=float))
        fit = np.polyfit(lns, np.log(mean_errors), 1)
        yfit = np.exp(np.polyval(fit, lns))

        fig, ax = plt.subplots(figsize=(8, 6))
        for rep in range(values[m].shape[1]):
            if values[m][0, rep] != 0:
                ax.loglog(n_samples, errors[:, rep], '*', alpha=0.5, color='gray', markersize=5)
        ax.loglog(n_samples, mean_errors, '.', markersize=9, mew=5,
                  label=r'Average value for each $n$', color='black')
        ax.loglog(n_samples, yfit,
                  label=f'Best linear fit, slope={fit[0]:.2f}', color=COLORS[m], linewidth=1.5)

        title = f'{LABELS[m]}, $d = {dim}$'
        ax.set_title(title, fontsize=17)
        ax.set_xlabel(r'$n$', fontsize=17)
        ax.legend()
        fig.tight_layout()
        out = os.path.join(FIG_DIR, f'gauss_conv_{m}_d{dim}.png')
        fig.savefig(out, format='png', dpi=320)
        plt.close(fig)
        print(f"Saved {os.path.basename(out)} (slope={fit[0]:.2f})")
