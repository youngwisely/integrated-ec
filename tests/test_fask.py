import numpy as np

from _data import skewed_network
from iec import fask, fask_frequencies, subsamples
from iec.fask import adjacency_search, corr


def _instant(T=800, seed=1):
    # x0 -> x1 -> x2 instantaneous, skewed noise; x3 independent
    rng = np.random.default_rng(seed)
    e = rng.exponential(1.0, (T, 4)) - 1.0
    x0 = e[:, 0]
    x1 = 0.8 * x0 + e[:, 1]
    x2 = 0.8 * x1 + e[:, 2]
    return np.column_stack([x0, x1, x2, e[:, 3]])


def test_graph_shape_and_orientation():
    X = _instant()
    g, cyc = fask(X)
    assert g.shape == (4, 4) and g.dtype == np.uint8 and cyc == []
    assert g[1, 0] == 1 and g[2, 1] == 1  # rows targets: 0 -> 1, 1 -> 2
    assert g[:, 3].sum() == 0 and g[3].sum() == 0  # the independent column stays isolated


def test_adjacency_symmetric_and_chain():
    A = adjacency_search(_instant())
    assert (A == A.T).all() and not A.diagonal().any()
    assert A[0, 1] and A[1, 2] and not A[0, 3]
    assert not A[0, 2]  # screened off by x1


def test_corr_matches_numpy():
    X = np.random.default_rng(0).standard_normal((50, 4))
    assert np.allclose(corr(X), np.corrcoef(X.T))


def test_subsamples_half_length_sorted():
    s = subsamples(101, 5, 3)
    assert len(s) == 5 and all(len(a) == 51 and (np.diff(a) > 0).all() for a in s)
    assert all((a == b).all() for a, b in zip(s, subsamples(101, 5, 3)))


def test_frequencies():
    X = _instant()
    f = fask_frequencies(X, n_sub=6, seed=0, workers=1)
    assert f['orient'].shape == (4, 4) and f['adj'].shape == (4, 4)
    assert (f['adj'] == f['adj'].T).all()
    assert (0 <= f['orient']).all() and (f['orient'] <= 1).all()
    assert f['orient'][1, 0] > f['orient'][0, 1]


def test_rejects_bad_input():
    X = _instant()
    X[0, 0] = np.nan
    try:
        fask(X)
    except ValueError:
        return
    raise AssertionError('NaN accepted')
