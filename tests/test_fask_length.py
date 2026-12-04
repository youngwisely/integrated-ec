"""FASK's test sample size (n in fask and fask_frequencies): each subsample's own rows by default, the bar on partial
correlation held at a given length, the guards, the refusals of fask_frequencies, and the density in the output."""
import sys
import warnings

import numpy as np

from _data import skewed_network
from iec import estimate as E
from iec import fask_frequencies

F = sys.modules['iec.fask']  # the module (iec.fask is also the function)


def _raises(f, *words):
    try:
        f()
    except ValueError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError('no ValueError')


def _pair(T, rho=0.25, seed=3):
    """Two regions with partial correlation rho (the third and fourth independent), skewed noise."""
    rng = np.random.default_rng(seed)
    e = rng.exponential(1.0, (T, 4)) - 1.0
    x0 = e[:, 0]
    x1 = rho / np.sqrt(1 - rho ** 2) * x0 + e[:, 1]
    return np.column_stack([x0, x1, e[:, 2], e[:, 3]])


def test_own_rows_is_the_default():
    X = skewed_network(T=700, n=6)[0]
    for backend in ('python', 'auto'):
        a = F.adjacency_search(X, backend=backend)
        assert (a == F.adjacency_search(X, backend=backend, n=len(X))).all()
        g = F.fask(X, backend=backend)[0]
        assert (g == F.fask(X, backend=backend, n=len(X))[0]).all()


def test_compiled_search_takes_the_same_n():
    if F._backend('auto') != 'numba':
        return
    X = skewed_network(T=500, n=8, seed=4)[0]
    for n in (None, 300, 1200):
        assert (F.adjacency_search(X, backend='python', n=n) == F.adjacency_search(X, backend='auto', n=n)).all()


def test_n_must_be_an_integer_of_at_least_10():
    X = skewed_network(T=300, n=6)[0]
    for bad in (5, 1200.0, True, '1200'):
        _raises(lambda: F.fask(X, n=bad), 'integer of at least 10')


def test_q99_needs_100_entries():
    A = np.zeros((360, 360))
    idx = np.random.default_rng(0).choice(np.flatnonzero(~np.eye(360, dtype=bool)), 150, replace=False)
    A.flat[idx] = 1.0
    assert E.q99(A) == 1.0          # 150 entries, under 1% of the matrix: a 99th percentile all the same
    A.flat[idx[99:]] = 0.0
    assert E.q99(A) == 0.0          # 99 entries: too few


def test_bar_is_held_at_a_given_length():
    # rho 0.25 clears the bar at 1,200 rows (about 0.14) but not the bar at 300 rows (about 0.28)
    X = _pair(300)
    assert not F.adjacency_search(X)[0, 1]
    assert F.adjacency_search(X, n=1200)[0, 1]
    assert not F.adjacency_search(X, n=1200)[0, 2]  # an independent pair stays out
    long = _pair(2400)
    assert F.adjacency_search(long)[0, 1] and F.adjacency_search(long, n=1200)[0, 1]


def test_frequencies_take_n():
    X = skewed_network(T=800, n=6, seed=2)[0]
    a = fask_frequencies(X, n_sub=6, seed=1)
    b = fask_frequencies(X, n_sub=6, seed=1, n=400)  # 400 = each subsample's own rows
    assert np.array_equal(a['orient'], b['orient'])
    c = fask_frequencies(X, n_sub=6, seed=1, n=1200)
    assert c['orient'].sum() >= a['orient'].sum()


def test_frequencies_refuse_subsamples_with_too_few_frames():
    X = np.random.default_rng(0).standard_normal((30, 20))
    _raises(lambda: fask_frequencies(X, n_sub=2), 'FASK subsamples of 15 frames for 20 regions', 'Schaefer 200')
    X = np.random.default_rng(0).standard_normal((40, 20))
    _raises(lambda: fask_frequencies(X, n_sub=2), 'FASK subsamples of 20 frames for 20 regions')


def test_frequencies_refuse_a_keyword_fask_does_not_take():
    X = skewed_network(T=300, n=6)[0]
    for bad in ('no_such_option', 'n_sub_frames'):
        try:
            fask_frequencies(X, n_sub=2, **{bad: 1})
        except TypeError as e:
            assert bad in str(e), str(e)
        else:
            raise AssertionError('no TypeError for ' + bad)


def test_iec_person_records_the_fask_density():
    X = skewed_network(T=2400, n=6, seed=5)[0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = E.iec_person(X, runs=[1200, 1200], n_sub=4, seed=7)
    off = ~np.eye(6, dtype=bool)
    assert a['fask_density'] == float((a['fask'][off] != 0).mean())


def test_q99_refuses_a_quantile_outside_0_and_1():
    A = np.random.default_rng(2).random((20, 20))
    _raises(lambda: E.q99(A, 1.0), 'quantile between 0 and 1')
