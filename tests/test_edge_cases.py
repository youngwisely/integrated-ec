import numpy as np
from scipy import sparse

import iec
from iec.weights import weight_sensitivity


def test_bootstrap_keeps_a_dropped_region_missing():
    rng = np.random.default_rng(0)
    n, people = 8, 6
    vs = [rng.standard_normal((n, n)) * 0.1 for _ in range(people)]
    fs = [np.abs(rng.standard_normal((n, n))) * (rng.random((n, n)) > 0.7) for _ in range(people)]
    for v, f in zip(vs, fs):
        np.fill_diagonal(v, 0.0)
        np.fill_diagonal(f, 0.0)
        v[:, 7] = v[7, :] = 0.0         # region 7 has no edge, so it has no level in any draw
        f[:, 7] = f[7, :] = 0.0
    V, F = np.mean(vs, 0), np.mean(fs, 0)
    out = weight_sensitivity(V, F, people=(vs, fs), n_boot=5, p=1.0, zero=(0,))
    lo = np.array(out['bootstrap_rank_interval'][next(iter(out['bootstrap_rank_interval']))])
    assert np.all(np.isnan(lo[:, 7]))                     # never given a middle rank
    assert all(c[7] == 5 for c in out['bootstrap_dropped'].values())


def test_sparse_matrices_are_accepted():
    rng = np.random.default_rng(0)
    C = rng.standard_normal((10, 10)) * (rng.random((10, 10)) > 0.6)
    np.fill_diagonal(C, 0.0)
    S = sparse.csr_matrix(C)
    a, b = iec.nulls.pair_shuffle(S, seed=1), iec.nulls.pair_shuffle(C, seed=1)
    assert np.allclose(a, b)
