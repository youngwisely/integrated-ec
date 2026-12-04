import numpy as np

import iec
from iec.estimate import residual_shape
from iec.var import fit_var
from iec.weights import diagnostics


def _runs(seed, lengths, n=10):
    rng = np.random.default_rng(seed)
    out = []
    for T in lengths:
        X = np.zeros((T, n))
        for t in range(1, T):
            X[t] = 0.3 * np.roll(X[t - 1], 1) + rng.exponential(1.0, n) - 1.0
        out.append(X)
    return out


def test_skew_check_runs_from_iec_persons_output():
    X = np.vstack(_runs(2, (400, 400)))
    M, R, _ = fit_var(X, ridge=0.42, runs=[400, 400], return_ridge=True)
    from_r = diagnostics(X, 0.72, runs=[400, 400], residuals=R)
    from_shape = diagnostics(X, 0.72, runs=[400, 400], residuals=residual_shape(R))
    assert np.isclose(from_r['residual_skew_median'], from_shape['residual_skew_median'])
    assert np.isclose(from_r['residual_skew_fraction'], from_shape['residual_skew_fraction'])
    out = iec.iec_person(X, n_sub=3, runs=[400, 400])
    v = iec.check_input(X, 0.72, runs=[400, 400], var=out['var'], fask=out['fask'],
                           residuals=out['residual_shape'])
    assert 'residual_skew_median' in v['diagnostics']
