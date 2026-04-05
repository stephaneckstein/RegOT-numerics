"""Gaussian distribution configurations for d=2, 5, 10."""

import numpy as np


def get_gaussian_config(dim):
    """Returns (M1, M2, S1, S2) for the Gaussian example in dimension d."""
    M1 = np.zeros(dim)
    S1 = np.eye(dim)
    if dim == 2:
        M2 = np.array([2., 1.])
        S2 = np.array([[2., 0.5], [0.5, 1.]])
    elif dim == 5:
        M2 = np.array([2., 1., 0.5, -0.5, -1.])
        A = np.array([[1.4, 0.3, 0, 0, 0],
                      [0.3, 1.2, 0.2, 0, 0],
                      [0, 0.2, 1.0, 0.1, 0],
                      [0, 0, 0.1, 0.9, 0.2],
                      [0, 0, 0, 0.2, 0.7]])
        S2 = A @ A.T
    elif dim == 10:
        M2 = np.array([2.0, 1.0, 0.5, -0.5, -1.0, 0.8, -0.3, 0.6, -0.7, 1.2])
        L = np.eye(dim)
        for i in range(dim):
            L[i, i] = 1.0 + 0.5 * np.sin(i)
            for j in range(i):
                L[i, j] = 0.2 * np.exp(-0.5 * (i - j))
        S2 = L @ L.T
    else:
        raise ValueError(f"No config for d={dim}")
    return M1, M2, S1, S2


# Matched eps for bias ~ 1 at n=1000
MATCHED_EPS = {
    2:  {'eot': 0.30,  'qot': 0.15,   'three': 0.30},
    5:  {'eot': 0.16,  'qot': 0.015,  'three': 0.10},
    10: {'eot': 0.16,  'qot': 0.005,  'three': 0.06},
}
