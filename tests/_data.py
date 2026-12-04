"""Synthetic data shared by the tests."""
import numpy as np


def skewed_network(T=600, n=6, seed=0):
    """VAR(1) with a chain 0 -> 1 -> 2 plus extra links, driven by skewed (exponential) noise."""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n))
    A[1, 0], A[2, 1], A[3, 2], A[4, 3], A[5, 1] = 0.5, 0.5, 0.4, 0.4, 0.3
    X = np.zeros((T + 50, n))
    for t in range(1, T + 50):
        X[t] = A @ X[t - 1] + rng.exponential(1.0, n) - 1.0
    return X[50:], A
