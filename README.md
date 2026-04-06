# Numerical Experiments for "Sparse Regularized Optimal Transport Without Curse of Dimensionality"

Code and data to reproduce all numerical experiments in the Appendix of the paper https://arxiv.org/pdf/2505.04721

## Requirements

```
pip install numpy scipy matplotlib pot
```

LaTeX is required for figure text rendering (`usetex=True`).

## Structure

```
src/
    solvers.py     # All OT solvers (QOT, 3/2-OT, EOT, OT) and Gaussian closed forms
    configs.py     # Gaussian distribution parameters and matched epsilon values
data/
    torus/         # Precomputed data for the torus example (Section A.1-A.2)
    gaussian/      # Precomputed data for the Gaussian example (Section A.3)
figures/           # Generated figures (created by figure scripts)
```

## Reproducing the data

**Torus example** (Section A.1-A.2, Figure 1):
```bash
python generate_torus_data.py
```
This takes several hours (Monte Carlo population values + 30 reps × 6 sample sizes × 6 configurations). Precomputed data is included in `data/torus/`.

**Gaussian example** (Section A.3, Tables 1-2):
```bash
python generate_gaussian_data.py
```
This takes ~12 hours on a 48-core workstation. Precomputed data is included in `data/gaussian/`.

## Reproducing the figures and tables

**Figure 1** (torus convergence, 2×3 grid):
```bash
python figure_torus.py
```

Additional Figure (Gaussian convergence (approximate as no analytical values are available for all cases), 4×3 grid):
```bash
python figure_gaussian_convergence.py
```

**Table 1** (mean transport costs):
```bash
python table_values.py
```

**Table 2** (effective support at multiple thresholds):
```bash
python table_support.py
```
Note: Table 2 requires recomputing couplings on first run, which are excluded on git due to size. The cache is saved to `data/gaussian/cached_couplings.pkl` for subsequent runs.

*Note on AI use*: While initial algorithms and experiments were coded without AI use, we used Claude code to iterate on different solver implementations, experimental setups and visualization methods.
