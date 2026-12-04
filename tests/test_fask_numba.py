"""The compiled adjacency search (iec._fas_numba) against the numpy reference in iec.fask: the same graphs, FASK
graphs, edge shares, test counts and errors over a grid of sizes, scan lengths, alphas, depths and both search modes,
and the normal tail against scipy.special.ndtr bit for bit; the switch, the fallbacks and the recorded backend.
Without numba only the tests that need no compiled search run."""
import contextlib
import os
import sys
import warnings

import numpy as np
from scipy.special import ndtr

import iec
from iec import estimate as E

F = sys.modules['iec.fask']  # the module (iec.fask is also the function)
try:
    from iec import _fas_numba as M
except ImportError:
    M = None


@contextlib.contextmanager
def _switch(on):
    """COMPILED_SEARCH_ON set to on, with backend='auto' resolved afresh, and both restored after."""
    saved = F.COMPILED_SEARCH_ON, F._AUTO
    F.COMPILED_SEARCH_ON, F._AUTO = on, None
    try:
        yield
    finally:
        F.COMPILED_SEARCH_ON, F._AUTO = saved


@contextlib.contextmanager
def _patched(obj, name, value):
    saved = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, saved)


def _raises(exc, f, *words):
    try:
        f()
    except exc as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError(f'{exc.__name__} not raised')


def _numba_missing():
    if M is None:
        print('skip: numba is not installed')
        return True
    return False


def _not_exact():
    """True, with a note, where the compiled search cannot run: numba missing, or a build the probe finds inexact."""
    if _numba_missing():
        return True
    if not M._arith()[3]:
        print('skip: the probe finds this build inexact, so backend=\'numba\' refuses')
        return True
    return False


def _var_series(p, T, seed, collinear=0.0):
    """A sparse VAR(1) with sparse instantaneous mixing, driven by skewed (exponential) noise. collinear > 0 makes the
    last column the first plus noise of that size."""
    rng = np.random.default_rng(seed)
    A = np.where(rng.random((p, p)) < min(1.0, 3.0 / p), rng.uniform(0.2, 0.5, (p, p)) * rng.choice([-1, 1], (p, p)),
                 0.0)
    np.fill_diagonal(A, 0.3)
    A *= 0.8 / max(np.abs(np.linalg.eigvals(A)).max(), 1e-9)
    B = np.eye(p) + np.tril(np.where(rng.random((p, p)) < min(1.0, 2.0 / p), rng.uniform(0.3, 0.8, (p, p)), 0.0), -1)
    X = np.zeros((T + 50, p))
    for t in range(1, T + 50):
        X[t] = A @ X[t - 1] + B @ (rng.exponential(1.0, p) - 1.0)
    X = X[50:]
    if collinear:
        X[:, -1] = X[:, 0] + collinear * rng.standard_normal(T)
    return X


def _both(X, **kw):
    """The adjacency search on both backends, past the public input checks (edge inputs such as a constant column
    or more regions than frames reach the search engine itself): (result or error type, info) for each."""
    out = []
    for backend in ('numba', 'python'):
        info = dict(tests=0, near_alpha=0)
        try:
            res = F._adjacency_search(X, info=info, backend=backend, **kw)
        except (np.linalg.LinAlgError, FloatingPointError) as e:
            res = type(e)
        out.append((res, info))
    return out


def _same(a, b):
    (ra, ia), (rb, ib) = a, b
    if isinstance(ra, np.ndarray) and isinstance(rb, np.ndarray):
        return np.array_equal(ra, rb) and ia == ib
    return ra is rb and ia == ib


def test_ndtr_port_matches_scipy_to_the_bit():
    if _numba_missing():
        return
    fused = M._arith()[1]
    rng = np.random.default_rng(0)
    z = np.concatenate([np.linspace(-40, 40, 1_600_001),
                        np.linspace(4.0, 6.0, 400_001),           # near alpha 1e-6 (z about 4.89)
                        np.linspace(1.5, 2.5, 200_001),           # near alpha 0.05 and 1e-3
                        rng.normal(0, 3, 400_000),
                        [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-300, -1e-300, np.sqrt(2), -np.sqrt(2),
                         np.nextafter(np.sqrt(2), 0), np.nextafter(np.sqrt(2), 9), 8 * np.sqrt(2), 37.5, 38.5]])
    a, b = M.ndtr_array(z, fused), ndtr(z)
    assert np.array_equal(a.view(np.int64), b.view(np.int64)), int((a.view(np.int64) != b.view(np.int64)).sum())


def test_pvalue_matches_fisher_p_to_the_bit():
    if _not_exact():
        return
    fused = M._arith()[1]
    r = np.concatenate([np.linspace(-1, 1, 200_001), np.random.default_rng(1).uniform(0, 0.3, 200_000),
                        [1.0, -1.0, np.nextafter(1.0, 2.0), np.nan]])
    for n, k in ((60, 0), (60, 3), (600, 1), (1200, 5), (4, 1)):
        with np.errstate(all='ignore'):
            ref = F.fisher_p(r, n, k)
        got = M.pvalue_array(r, n, k, fused)
        assert np.array_equal(got.view(np.int64), ref.view(np.int64)), (n, k)


def test_arithmetic_is_matched():
    if _not_exact():
        return
    assert M._arith()[3], 'a probe of numpy or scipy arithmetic was not matched; auto falls back to the reference'


def test_band_brackets_the_cut_off():
    if _numba_missing():
        return
    fused = M._arith()[1]
    for n in (30, 100, 600, 1200):
        for k in (1, 2, 5):
            for alpha in (1e-6, 1e-3, 0.05):
                lo, hi = M._band(n, k, alpha, fused)
                assert 0 < lo < hi < 1
                assert M._pvalue(lo, n, k, fused) > alpha * (1 + 1e-5)
                assert M._pvalue(hi, n, k, fused) < alpha * (1 - 1e-5)
                r = np.linspace(0, 1, 20001)
                p = M.pvalue_array(r, n, k, fused)
                assert (p[r < lo] > alpha).all() and (p[(r > hi) & (r <= 1)] <= alpha).all()
    assert M._band(5, 2, 1e-6, fused) == (-1.0, 2.0)  # n - 3 - k < 1: every test gets its p-value
    assert M._band(600, 1, 0.5, fused) == (-1.0, 2.0)


def _reference_pvalues(R, n, a, N, K):
    """The p-values inside iec.fask._tests (after it sets p = 0 where b is in S), read by wrapping fisher_p."""
    seen = []
    fisher_p = F.fisher_p

    def keep(*args):
        p = fisher_p(*args)
        seen.append(p)
        return p
    F.fisher_p = keep
    try:
        F._tests(R, n, a, N, K, 0.5, None)
    except FloatingPointError:
        pass
    finally:
        F.fisher_p = fisher_p
    return np.concatenate(seen)


def test_pvalues_of_the_search_match_the_reference_to_the_bit():
    """Every p-value the compiled search computes (the solve, the residuals, the Fisher Z p-value) against the
    reference's own, for conditioning sets of 1 to 6 areas, on synthetic and HCP data."""
    if _not_exact():
        return
    ex = iec.datasets.load_hcp_example()
    H = E.zscore(np.vstack(ex['runs']))[F.subsamples(2400, 1, 2)[0]]
    rng = np.random.default_rng(7)
    for X in (_var_series(90, 600, 2), _var_series(40, 200, 3, collinear=1e-3), H):
        R, n = F.corr(X), len(X)
        for d in range(1, 7):
            for _ in range(4):
                a = int(rng.integers(len(R)))
                size = int(rng.integers(d + 1, min(60, len(R) - 1)))
                N = np.sort(rng.choice(np.delete(np.arange(len(R)), a), size, replace=False))
                K = np.array([np.sort(rng.choice(N, d, replace=False)) for _ in range(30)])
                ref = _reference_pvalues(R, n, a, N, K)
                got = M.pvalues(R, n, a, N, K)
                assert np.array_equal(got.view(np.int64), ref.view(np.int64)), (d, int((got != ref).sum()))


def test_shortcut_changes_nothing():
    if _numba_missing():
        return
    for seed, (p, T) in enumerate(((12, 60), (40, 200), (90, 600))):
        X = _var_series(p, T, seed)
        R = F.corr(X)
        for alpha in (1e-6, 1e-3, 0.05):
            for stable in (False, True):
                i1, i2 = dict(tests=0, near_alpha=0), dict(tests=0, near_alpha=0)
                a = M.adjacency_search(R, T, alpha, stable, 1000, i1, shortcut=True)
                b = M.adjacency_search(R, T, alpha, stable, 1000, i2, shortcut=False)
                assert np.array_equal(a, b) and i1 == i2


def test_grid_of_searches_and_fask_graphs_equal():
    if _not_exact():
        return
    cases = 0
    for seed in (0, 1, 2):
        for p in (5, 12, 40, 90):
            for T in (60, 200, 1200):
                if p == 90 and T == 1200 and seed:  # the largest size once
                    continue
                X = _var_series(p, T, seed)
                for alpha in (1e-6, 1e-3, 0.05):
                    for stable in (False, True):
                        for max_depth in (1, 2, 1000):
                            a, b = _both(X, alpha=alpha, stable=stable, max_depth=max_depth)
                            assert _same(a, b), (seed, p, T, alpha, stable, max_depth)
                            cases += 1
                    for stable in (False, True):
                        out = []
                        for backend in ('numba', 'python'):
                            info = {}
                            # past the input checks: T < p in the grid
                            g, _ = F._fask(X, alpha=alpha, stable=stable, info=info, backend=backend)
                            out.append((g, info))
                        (g1, i1), (g2, i2) = out
                        assert np.array_equal(g1, g2) and np.array_equal(i1['G0'], i2['G0']), (seed, p, T, alpha)
                        assert i1['tests'] == i2['tests'] and i1['near_alpha'] == i2['near_alpha']
                        assert (i1['backend'], i2['backend']) == ('numba', 'python')
    assert cases > 500


def test_tests_that_sit_on_the_cut_off():
    """alpha set to p-values the reference computes at depth 1, so that tests sit exactly on the cut-off (p > alpha
    is False) or one step either side of it."""
    if _not_exact():
        return
    ex = iec.datasets.load_hcp_example()
    H = E.zscore(np.vstack(ex['runs']))[F.subsamples(2400, 1, 3)[0]][:600, :120]
    for X, alpha0 in ((_var_series(40, 200, 0), 1e-3), (_var_series(90, 600, 1), 1e-6), (H, 1e-6)):
        R, n = F.corr(X), len(X)
        with np.errstate(all='ignore'):
            G = F.fisher_p(R, n, 0) <= alpha0
        np.fill_diagonal(G, False)
        ps = []
        for a in range(len(R)):
            N = np.flatnonzero(G[a])
            if len(N) >= 2:
                ps.append(_reference_pvalues(R, n, a, N, N[:, None]).ravel())
        ps = np.concatenate(ps)
        ps = ps[ps > 0]
        tied = 0
        for q in ps[np.argsort(np.abs(np.log(ps / alpha0)))[:6]]:
            for alpha in (q, np.nextafter(q, 0), np.nextafter(q, 1)):
                for stable in (False, True):
                    a, b = _both(X, alpha=alpha, stable=stable, max_depth=1)
                    assert _same(a, b), alpha
                    tied += a[1]['near_alpha'] > 0
        assert tied > 0  # some runs met a test on the cut-off
        with np.errstate(all='ignore'):
            P = F.fisher_p(R, n, 0)
        iu = np.triu_indices(len(P), 1)
        for q in np.sort(P[iu])[[len(iu[0]) // 3, len(iu[0]) // 2]]:  # a marginal p as alpha: that pair is kept
            a, b = _both(X, alpha=q, max_depth=2)
            assert _same(a, b)


def test_columns_close_to_collinear():
    if _not_exact():
        return
    for seed in (0, 1):
        for noise in (1e-2, 1e-4, 1e-6, 1e-9):
            for p, T in ((12, 200), (40, 1200)):
                X = _var_series(p, T, seed, collinear=noise)
                for stable in (False, True):
                    a, b = _both(X, alpha=1e-3, stable=stable)
                    assert _same(a, b), (seed, noise, p, T, stable)


def test_search_errors_equal():
    if _not_exact():
        return
    X = _var_series(12, 200, 0)
    X[:, 5] = X[:, 2]  # an exact copy: a zero residual gives a NaN p-value
    a, b = _both(X, alpha=1e-3)
    assert a[0] is FloatingPointError and _same(a, b)
    # an exactly singular R[S, S] (a zero diagonal entry), through a stand-in for corr
    R0 = F.corr(_var_series(6, 300, 1))
    R0[3, 3] = 0.0
    corr = F.corr
    try:
        F.corr = lambda X: R0.copy()
        a, b = _both(np.zeros((300, 6)), alpha=0.5)
    finally:
        F.corr = corr
    assert a[0] is np.linalg.LinAlgError and _same(a, b)


def test_a_constant_column_in_the_search():
    if _not_exact():
        return
    X = _var_series(8, 200, 3)
    X[:, 4] = 1.0  # corr has a NaN row; the marginal pass drops it, as in the reference
    with np.errstate(all='ignore'):
        a, b = _both(X, alpha=1e-3)
    assert _same(a, b)


def test_frequencies_on_both_backends_and_workers():
    if _not_exact():
        return
    X = _var_series(40, 400, 4)
    f = [iec.fask_frequencies(X, n_sub=6, seed=1, backend=b) for b in ('numba', 'python')]
    assert np.array_equal(f[0]['adj'], f[1]['adj']) and np.array_equal(f[0]['orient'], f[1]['orient'])
    assert (f[0]['backend'], f[1]['backend']) == ('numba', 'python')
    g = iec.fask_frequencies(X, n_sub=6, seed=1, workers=2, backend='numba')
    assert np.array_equal(g['orient'], f[1]['orient']) and g['backend'] == 'numba'  # resolved once, sent along


def test_golden_example_on_each_backend():
    if _not_exact():
        return
    g = np.load(os.path.join(os.path.dirname(__file__), 'golden_paper_example.npz'))
    X, _ = iec.datasets.load_example()
    for backend in ('numba', 'python'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')  # the paper preset on the 12-region example
            out = iec.iec_person(X, n_sub=20, seed=0, backend=backend)
        assert np.array_equal(out['fask'], g['fask']) and out['fask_backend'] == backend


def test_subsamples_of_an_hcp_person():
    if _not_exact():
        return
    ex = iec.datasets.load_hcp_example()
    X = E.zscore(np.vstack(ex['runs']))
    for k, rows in enumerate(F.subsamples(len(X), 2, 0)):
        Xs = X[rows] if k == 0 else X[rows][:600]  # one 1,200-frame subsample and a 600-frame one
        a, b = _both(Xs)
        assert isinstance(a[0], np.ndarray) and _same(a, b)
        info1, info2 = {}, {}
        g1, _ = iec.fask(Xs, info=info1, backend='numba')
        g2, _ = iec.fask(Xs, info=info2, backend='python')
        assert np.array_equal(g1, g2) and info1['tests'] == info2['tests']


def test_a_compile_failure_falls_back_with_one_warning():
    if _numba_missing():
        return
    X = _var_series(8, 200, 5)
    ref = F.adjacency_search(X, alpha=1e-3, backend='python')

    def no_symbol():
        raise ValueError('no function dgesv in scipy.linalg.cython_lapack')

    def no_cache():
        raise RuntimeError('cannot cache function: no locator available')
    for name, broken in (('_dgesv_address', no_symbol), ('ready', no_cache)):
        with _patched(M, '_ARITH', None), _patched(M, '_COMPILED', False), _patched(M, name, broken):
            with _switch(True), warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                assert F._backend('auto') == 'python'
                info = {}
                iec.fask(X, alpha=1e-3, info=info)
                assert np.array_equal(info['G0'], ref) and info['backend'] == 'python'
                assert len(w) == 1 and 'numpy reference' in str(w[0].message), [str(x.message) for x in w]
            _raises(Exception, lambda: F._backend('numba'))  # asked for: the error shows


def test_the_backend_is_recorded():
    X = _var_series(8, 300, 6)
    auto = F._backend('auto')  # 'numba' on an exact build with numba, else 'python'
    info = {}
    iec.fask(X, alpha=1e-3, info=info)
    assert info['backend'] == auto
    f = iec.fask_frequencies(X, n_sub=2, seed=0)
    assert f['backend'] == auto and set(f) == {'adj', 'orient', 'backend'}
    assert iec.fask_frequencies(X, n_sub=2, seed=0, backend='python')['backend'] == 'python'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = E.iec_person(X, n_sub=2, backend='python')
    assert out['fask_backend'] == 'python'
    if M is None or not M._arith()[3]:
        return
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        o2 = E.iec_person(X, n_sub=2, backend='numba')
    assert o2['fask_backend'] == 'numba' and np.array_equal(o2['fask'], out['fask'])
    info = {}  # the compiled search adds to counters that are not there yet
    A = M.adjacency_search(F.corr(X), len(X), 1e-3, info=info)
    assert info['tests'] > 0 and 'near_alpha' in info and np.array_equal(A, F.adjacency_search(X, alpha=1e-3))


def test_backend_choice_without_numba():
    X = _var_series(8, 200, 5)
    ref = F.adjacency_search(X, alpha=1e-3, backend='python')
    _raises(ValueError, lambda: F.adjacency_search(X, backend='fast'), 'backend')
    saved = sys.modules.get('iec._fas_numba')
    sys.modules['iec._fas_numba'] = None  # as if numba could not be imported
    try:
        for on in (False, True):
            with _switch(on), warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always')
                assert F._backend('auto') == 'python'
                assert np.array_equal(F.adjacency_search(X, alpha=1e-3), ref)  # auto runs the reference
                assert not w, [str(x.message) for x in w]  # numba not installed: no warning
                if on:
                    _raises(ImportError, lambda: F.adjacency_search(X, backend='numba'), 'numba')
                else:
                    _raises(ValueError, lambda: F.adjacency_search(X, backend='numba'), 'switched off')
    finally:
        if saved is None:
            del sys.modules['iec._fas_numba']
        else:
            sys.modules['iec._fas_numba'] = saved


def test_switching_the_compiled_search():
    """Switched off, 'auto' runs the reference everywhere and 'numba' refuses; switched on (as shipped), 'auto' runs
    the compiled search on an exact build and so does 'numba'."""
    assert F.COMPILED_SEARCH_ON is True
    X = _var_series(8, 200, 5)
    with _switch(False):
        assert F._backend('auto') == 'python' and F._backend('python') == 'python'
        for f in (lambda: F._backend('numba'), lambda: iec.fask(X, backend='numba'),
                  lambda: iec.fask_frequencies(X, n_sub=2, backend='numba'),
                  lambda: E.iec_person(X, n_sub=2, backend='numba')):
            _raises(ValueError, f, 'switched off', "backend at 'auto'")
    if M is None:
        return
    with _switch(True):
        assert F._backend('auto') == ('numba' if M.ready() else 'python')
        if M.ready():
            assert F._backend('numba') == 'numba'


def test_an_inexact_build_falls_back_and_numba_refuses():
    if _numba_missing():
        return
    X = _var_series(8, 200, 5)
    fused_dot, fused_ndtr, solve1, exact = M._arith()
    with _patched(M, '_ARITH', (fused_dot, fused_ndtr, solve1, False)):
        with _switch(True):
            assert F._backend('auto') == 'python'
            for f in (lambda: F._backend('numba'), lambda: iec.fask(X, alpha=1e-3, backend='numba'),
                      lambda: iec.fask_frequencies(X, n_sub=2, backend='numba'),
                      lambda: E.iec_person(X, n_sub=2, backend='numba')):
                _raises(ValueError, f, 'to the bit', "backend='python' runs the reference")
        with _switch(False):
            _raises(ValueError, lambda: F._backend('numba'), 'switched off')
    # the probe of whole tests sees a solve that differs from the reference's by one step in the last bit
    chunk_p = F._chunk_p

    def off(*args):
        p, inS = chunk_p(*args)
        return np.where(p > 0, np.nextafter(p, 2.0), p), inS
    with _patched(M, '_ARITH', None), _patched(F, '_chunk_p', off):
        assert M._arith()[3] is False
        with _switch(True):
            assert F._backend('auto') == 'python'
    assert M._arith()[3] is exact  # the build's own probe is back
