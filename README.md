# Numerical Experiments for "Sparse Regularized Optimal Transport Without Curse of Dimensionality"

Code and data to reproduce all numerical experiments in the paper.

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

**Gaussian example** (Section A.3, Tables 1-2, Figure 2):
```bash
python generate_gaussian_data.py
```
This takes ~12 hours on a 48-core workstation (the QOT solver at small epsilon for d=10 is the bottleneck). Precomputed data is included in `data/gaussian/`.

## Reproducing the figures and tables

**Figure 1** (torus convergence, 2×3 grid):
```bash
python figure_torus.py
```

**Figure 2** (Gaussian convergence, 4×3 grid):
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
Note: Table 2 requires recomputing couplings (~15 min) on first run. The cache is saved to `data/gaussian/cached_couplings.pkl` for subsequent runs.

## Methods

Four methods are compared, all using the squared Euclidean cost c(x,y) = ||x-y||^2:

- **OT**: Unregularized optimal transport (network simplex via POT library)
- **EOT**: Entropic OT (stabilized Sinkhorn with periodic absorption)
- **QOT**: Quadratically regularized OT (Tsallis divergence with phi(x) = (x^2-1)/2)
- **3/2-OT**: Regularized by phi(x) = (2/3)(x^{3/2}-1), called 3/2-OT since the conjugate is cubic

For moderate epsilon, QOT and 3/2-OT use the cyclic projection algorithm (Algorithm 1 of Lorenz & Mahler, 2019). For small epsilon (< 0.05), they use gradient descent with geometric annealing of the step size (Algorithm 2, with convergence proved by Gonzalez-Sanz, Nutz & Riveros Valdevenito, 2025).

## Gaussian configurations

- P = N(0, I_d) for all dimensions
- Q = N(m_2, Sigma_2) with non-diagonal Sigma_2
- Dimensions d = 2, 5, 10
- Regularization parameters matched so that the empirical bias ROT_eps(P_n,Q_n) - OT(P_n,Q_n) is approximately 1 at n = 1000
