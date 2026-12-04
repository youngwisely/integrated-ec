import numpy as np

from iec import PAPER_ALPHA, fit_var


def test_recovers_coefficients():
    rng = np.random.default_rng(0)
    A = np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.0, 0.5, 0.0]])
    X = np.zeros((5000, 3))
    for t in range(1, 5000):
        X[t] = A @ X[t - 1] + rng.standard_normal(3)
    M, R = fit_var(X, lam=1.0)
    assert np.abs(M - A).max() < 0.05
    assert R.shape == (4999, 3)


def test_diagonal_handling():
    X = np.random.default_rng(1).standard_normal((200, 4))
    M, _ = fit_var(X)
    Mk, _ = fit_var(X, keep_diag=True)
    assert (np.diag(M) == 0).all() and np.diag(Mk).any()
    assert np.allclose(M, Mk - np.diag(np.diag(Mk)))


def test_ridge_shrinks():
    X = np.random.default_rng(2).standard_normal((100, 4))
    X[1:] += 0.5 * X[:-1]
    small, _ = fit_var(X, lam=1.0)
    big, _ = fit_var(X, lam=1e6)
    assert np.abs(big).max() < np.abs(small).max()


def test_paper_default_is_lambda_500_at_2400_frames():
    X = np.random.default_rng(3).standard_normal((2400, 6))
    M, _, info = fit_var(X, return_ridge=True)
    assert info['method'] == 'paper' and abs(info['lam'] - 500.0) < 1e-9
    assert abs(PAPER_ALPHA - 500.0 / 2399.0) < 1e-15
    assert np.allclose(M, fit_var(X, lam=500.0)[0])
    _, _, short = fit_var(X[:1200], return_ridge=True)
    assert abs(short['lam'] - PAPER_ALPHA * 1199) < 1e-9  # the same shrinkage per time point


def test_alpha_given_scales_with_length():
    X = np.random.default_rng(4).standard_normal((501, 5))
    _, _, info = fit_var(X, ridge=0.1, return_ridge=True)
    assert abs(info['lam'] - 50.0) < 1e-12 and info['method'] == 'alpha given'


def _brute(Z, Y, lam, own_free):
    n = Z.shape[1]
    A = np.zeros((n, n))
    for i in range(n):
        P = lam * np.eye(n)
        if own_free:
            P[i, i] = 0.0
        A[i] = np.linalg.solve(Z.T @ Z + P, Z.T @ Y[:, i])
    return A


def test_shrinkage_targets():
    from iec.var import _design, _fit
    rng = np.random.default_rng(7)
    X = rng.standard_normal((150, 6)).cumsum(0) * 0.1 + rng.standard_normal((150, 6))
    Z, Y = _design(X)
    lam = 12.0
    assert np.allclose(_fit(Z, Y, lam, 'zero'), _brute(Z, Y, lam, False))
    assert np.allclose(_fit(Z, Y, lam, 'free_diagonal'), _brute(Z, Y, lam, True))


def test_runs_drop_the_join_and_helpers():
    from iec.var import _design, whiteness, zero_model_r2
    X = np.random.default_rng(8).standard_normal((100, 3))
    Z, Y = _design(X, [60, 40])
    assert len(Z) == 98 and np.allclose(Z[59], X[60]) and np.allclose(Y[59], X[61])  # run 2 starts at frame 60
    assert zero_model_r2(X).shape == (3,)
    assert 0 <= whiteness(np.random.default_rng(9).standard_normal((500, 4))) < 0.15


def test_r2_per_region_is_zero_for_the_mean_predictor():
    from iec.var import r2_per_region
    Y = np.random.default_rng(10).standard_normal((80, 4)) * [1.0, 2.0, 0.5, 3.0] + [0.0, 5.0, -1.0, 2.0]
    assert np.allclose(r2_per_region(Y, np.broadcast_to(Y.mean(0), Y.shape)), 0.0, atol=1e-12)
    assert np.allclose(r2_per_region(Y, Y), 1.0)


def test_default_is_the_plain_ridge_fit():
    rng0, rng1 = np.random.default_rng(0), np.random.default_rng(1)
    X = rng0.standard_normal((300, 6)).cumsum(0) * 0.1 + rng1.standard_normal((300, 6))
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    Z, Y = X[:-1], X[1:]
    ref = np.linalg.solve(Z.T @ Z + PAPER_ALPHA * len(Z) * np.eye(6), Z.T @ Y).T
    ref = ref - np.diag(np.diag(ref))
    A, R, info = fit_var(X, return_ridge=True)
    assert np.allclose(A, ref, rtol=0, atol=1e-12)
    assert R.shape == (299, 6) and info['method'] == 'paper'


def test_design_pairs_frames_within_each_run():
    from iec.var import _design
    X = np.arange(30.0).reshape(15, 2)
    Z, Y = _design(X, [9, 6])
    assert np.array_equal(Y[:, 0], np.r_[np.arange(1, 9), np.arange(10, 15)] * 2.0)
    assert np.array_equal(Z[:, 0] + 2, Y[:, 0])


def test_fit_var_takes_only_its_keywords():
    import inspect
    assert tuple(inspect.signature(fit_var).parameters) == ('X', 'lam', 'keep_diag', 'ridge', 'shrink', 'runs',
                                                             'return_ridge')
    X = np.random.default_rng(11).standard_normal((120, 4))
    a = fit_var(X, ridge=1.0, shrink='free_diagonal')[0]   # a numeric ridge and the free diagonal need nothing else
    assert a.shape == (4, 4) and np.all(np.isfinite(a))
    try:
        fit_var(X, no_such_option=1)
    except TypeError as e:
        assert 'no_such_option' in str(e)
    else:
        raise AssertionError('an unknown keyword should raise TypeError')
