"""Ridge VAR(1) for iEC: x(t) = M1 x(t-1) + e(t), rows targets and columns sources.

The ridge penalty, and how to choose it.

A whole-cortex VAR has hundreds of regressors (all regions at t-1) for a few thousand time points, so ordinary least
squares is unstable and a ridge penalty lambda is added: M1 = X0 XL' (XL XL' + lambda I)^-1. The VAR is fit on parcel
series as iec.parcel_series gives them, with each run demeaned. On that scale XL XL' / N (N lag pairs) is the regions'
covariance matrix, so the same lambda shrinks a short scan more than a long one. The toolbox therefore states the
penalty per lag pair, alpha = lambda / N. alpha is added to every eigenvalue of the covariance matrix, and the same
alpha keeps the shrinkage per lag pair the same at any scan length.

How much to shrink (`ridge`):
- **Default, 'paper'.** alpha = 500 / 2399 (about 0.21), the paper's lambda = 500 at its 2,400 frames. The published
  mixing weights were fitted with this setting, so it is the one to use, and the one to compare with the paper.
- **Your own value.** A number is taken as alpha. `lam=` sets lambda directly.

What to shrink towards (`shrink`):
- 'zero' (default, the paper's): every coefficient towards 0, including each region's own lag.
- 'free_diagonal': the self-terms are not penalised, only the edges.
BOLD at a TR of 0.72 s has lag-1 autocorrelations near 0.9. Shrinking the self-terms towards 0 lets correlated
neighbours absorb part of each region's own past, so the target can change the edges.

`runs` (lengths of the runs joined in X) keeps lag pairs from crossing a join. The paper fitted each person's two runs
joined as one series (2,399 lag pairs, one across the join); the shipped maps keep the runs apart (2,398), and we
recommend the same. The 'paper' alpha is the same either way."""
import warnings

import numpy as np

PAPER_ALPHA = 500.0 / 2399.0  # lambda 500 over the 2,399 lag pairs of a 2,400-frame series
SHRINK = ('zero', 'free_diagonal')


def _check_options(ridge=None, shrink='zero'):
    """Raise ValueError naming the valid choices when ridge or shrink is not one of them."""
    if isinstance(ridge, str) and ridge != 'paper':
        raise ValueError(f"ridge is 'paper' or a number (alpha), got {ridge!r}")
    if not isinstance(shrink, str) or shrink not in SHRINK:
        raise ValueError(f'shrink is one of {SHRINK}, got {shrink!r}')


def run_edges(runs, T):
    """(start, stop) of each run in a series of T frames; runs=None is one run. Raises ValueError when runs is not a
    list of whole, non-negative frame counts or when they do not add up to T. A run of 0 frames gives an empty span;
    check_series refuses it by its number."""
    if runs is None:
        edges = np.array([0, T])
    else:
        try:
            lengths = [float(r) for r in runs]
        except (TypeError, ValueError):
            raise ValueError(f'runs must be a list of run lengths in frames, got {runs!r}') from None
        if not all(np.isfinite(r) and r >= 0 and r == int(r) for r in lengths):
            raise ValueError(f'runs must be whole, non-negative frame counts, got {list(runs)}')
        edges = np.cumsum([0] + [int(r) for r in lengths])
    if edges[-1] != T:
        raise ValueError(f'runs add up to {edges[-1]}, the series has {T} frames')
    return [(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _regions(idx, limit=20):
    """Region indices for an error message, cut after `limit`."""
    idx = [int(i) for i in idx]
    return str(idx[:limit])[:-1] + (f', ... ({len(idx)} in all)]' if len(idx) > limit else ']')


def check_series(X, runs=None, what='X', min_run=2):
    """X as a float array, after the checks every estimator needs: a dense 2-D time x regions array, every region
    finite and changing over time (in every run when `runs` is given, since each run may be z-scored on its own).
    The error names the regions at fault. A series with fewer frames than regions is refused: it may be regions x
    time, and fewer frames than regions cannot be estimated either way. One with as many frames as regions gets a
    warning. A run shorter than min_run frames (2 by default) is refused by its number. The VAR fit alone passes
    min_run=1, since a one-frame run adds no lag pair and z-scores nothing."""
    if hasattr(X, 'toarray') and hasattr(X, 'nnz'):
        raise TypeError(f'{what} is a scipy.sparse matrix; pass a dense array ({what}.toarray())')
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError(f'{what} must be a 2-D time x regions array, got shape {X.shape}')
    edges = run_edges(runs, len(X))
    for i, (a, b) in enumerate(edges):
        if b - a < min_run:
            run = f'run {i} of {what}' if len(edges) > 1 else what
            raise ValueError(f'{run} has {b - a} frame{"" if b - a == 1 else "s"}, and a run needs at least '
                             f'{min_run}')
    if X.shape[0] < X.shape[1]:
        raise ValueError(f'{what} has {X.shape[0]} frames for {X.shape[1]} regions; it may be transposed (regions x '
                         f'time): if so, pass {what}.T. Fewer frames than regions cannot be estimated either way')
    bad = np.flatnonzero(~np.isfinite(X).all(0))
    if bad.size:
        raise ValueError(f'regions {_regions(bad)} of {what} hold NaN or inf; drop or repair them')
    flat = np.zeros(X.shape[1], bool)
    for a, b in edges:
        if b - a > 1:
            flat |= np.ptp(X[a:b], axis=0) == 0
    if flat.any():
        raise ValueError(f'regions {_regions(np.flatnonzero(flat))} of {what} are constant over time'
                         f'{" in at least one run" if runs is not None and len(runs) > 1 else ""} (signal dropout); '
                         'drop them, and their rows and columns from any map you compare with')
    if X.shape[0] == X.shape[1]:
        warnings.warn(f'{what} has {X.shape[0]} frames for {X.shape[1]} regions; is it regions x time? '
                      f'If so, pass {what}.T', stacklevel=3)
    return X


def check_moments(C0, C1, n, what='moments'):
    """(C0, C1, n) of one session as (float array, float array, float), checked: C0 and C1 are the lag-0 and lag-1
    moments of a VAR(1), p x p arrays of the same shape holding finite values, and n is the positive number of lag pairs
    behind them. what: the name the error messages use. Raises ValueError otherwise."""
    if np.iscomplexobj(C0) or np.iscomplexobj(C1):
        raise ValueError(f'{what}: C0 and C1 must be real')
    C0, C1 = np.asarray(C0, dtype=float), np.asarray(C1, dtype=float)
    if C0.ndim != 2 or C0.shape[0] != C0.shape[1] or C1.shape != C0.shape:
        raise ValueError(f'{what}: C0 and C1 must be p x p arrays of the same shape, got {C0.shape} and {C1.shape}')
    if not (np.isfinite(C0).all() and np.isfinite(C1).all()):
        raise ValueError(f'{what}: C0 or C1 holds NaN or inf')
    try:
        n = float(n)
    except (TypeError, ValueError):
        raise ValueError(f'{what}: n must be a positive number of lag pairs, got {n!r}') from None
    if not np.isfinite(n) or n <= 0:
        raise ValueError(f'{what}: n must be a positive number of lag pairs, got {n}')
    return C0, C1, n


def check_sessions(moments):
    """(sessions, p): moments, a list over people of a list over sessions of (C0, C1, n), with each session checked by
    check_moments, and the region count they share. Raises ValueError, naming the person and session, on anything but
    a non-empty list, a person with no session, a bare (C0, C1, n) where a list of sessions belongs, or two region
    counts."""
    if isinstance(moments, np.ndarray) or not hasattr(moments, '__len__') or not len(moments):
        raise ValueError('moments must be a non-empty list over people, each a list over sessions of (C0, C1, n)')
    out, p = [], None
    for i, person in enumerate(moments):
        if isinstance(person, tuple) and len(person) == 3 and np.ndim(person[2]) == 0:
            raise ValueError(f'person {i}: give a list over sessions of (C0, C1, n), even for one session')
        if not hasattr(person, '__len__'):
            raise ValueError(f'person {i}: expected a list over sessions of (C0, C1, n), got {type(person).__name__}')
        if not len(person):
            raise ValueError(f'person {i} has no session')
        ss = []
        for j, m in enumerate(person):
            if not hasattr(m, '__len__'):
                raise ValueError(f'person {i}, session {j}: expected (C0, C1, n), got {type(m).__name__}')
            if len(m) != 3:
                raise ValueError(f'person {i}, session {j}: expected (C0, C1, n), got {len(m)} items')
            C0, C1, n = check_moments(*m, what=f'person {i}, session {j}')
            if p is None:
                p = len(C0)
            elif len(C0) != p:
                raise ValueError(f'person {i}, session {j} has {len(C0)} regions, person 0 has {p}')
            ss.append((C0, C1, n))
        out.append(ss)
    return out, p


def check_mask(mask, p):
    """mask as a boolean array, after checking that it is one and that it is p x p; raises ValueError otherwise. A
    float or integer array of zeros and ones is refused, not converted."""
    mask = np.asarray(mask)
    if mask.dtype != bool:
        raise ValueError(f'mask must be a boolean array, got dtype {mask.dtype}')
    if mask.shape != (p, p):
        raise ValueError(f'mask is {mask.shape}, the moments have {p} regions')
    return mask


def _design(X, runs=None):
    """Lag pairs, never across a join between runs: predictors Z = x(t-1) and targets Y = x(t), returned as (Z, Y)."""
    X = np.asarray(X, dtype=float)
    spans = [(a, b) for a, b in run_edges(runs, len(X)) if b - a > 1]
    if not spans:
        raise ValueError('every run is shorter than 2 frames')
    return np.vstack([X[a:b - 1] for a, b in spans]), np.vstack([X[a + 1:b] for a, b in spans])


def _fit(Z, Y, lam, shrink='zero', G=None, C=None):
    """Coefficients A (rows targets) for one lambda and shrinkage target. G = Z'Z and C = Z'Y may be passed in when
    many lambdas share one design."""
    n = Z.shape[1]
    G = Z.T @ Z if G is None else G
    C = Z.T @ Y if C is None else C
    M = G + lam * np.eye(n)
    if shrink == 'zero':
        return np.linalg.solve(M, C).T  # = (X0 XL') / (XL XL' + lam I), as in the paper's MATLAB code
    if shrink == 'free_diagonal':
        # target i drops the penalty on its own lag: (M - lam e_i e_i')^-1 by Sherman-Morrison, for all i at once
        B = np.linalg.inv(M)
        BC = B @ C
        s = lam * np.diag(BC) / (1.0 - lam * np.diag(B))
        return (BC + B * s[None, :]).T
    raise ValueError(f'shrink is one of {SHRINK}, got {shrink!r}')


def r2_per_region(Y, Yhat):
    """Out-of-sample R2 per region against the test segment's mean (Nozari et al. 2024, Eq. 3)."""
    return 1.0 - ((Y - Yhat) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def zero_model_r2(X, runs=None):
    """R2 per region of the zero model x(t) = x(t-1), the baseline any VAR must beat."""
    Z, Y = _design(X, runs)
    return r2_per_region(Y, Z)


def whiteness(R):
    """Median over regions of the absolute lag-1 autocorrelation of the residuals (0 for white residuals)."""
    R = R - R.mean(0)
    return float(np.median(np.abs((R[1:] * R[:-1]).sum(0) / (R * R).sum(0))))


def resolve_ridge(X, ridge='paper', lam=None, runs=None, shrink='zero'):
    """lambda for this series from `lam`, or from `ridge` ('paper' or a number taken as alpha)."""
    N = len(_design(X, runs)[0])
    if lam is not None:
        return {'alpha': float(lam) / N, 'lam': float(lam), 'method': 'lambda given', 'shrink': shrink}
    if isinstance(ridge, str) and ridge == 'paper':
        return {'alpha': PAPER_ALPHA, 'lam': PAPER_ALPHA * N, 'method': 'paper', 'shrink': shrink}
    if isinstance(ridge, str):
        raise ValueError(f"ridge is 'paper' or a number (alpha), got {ridge!r}")
    return {'alpha': float(ridge), 'lam': float(ridge) * N, 'method': 'alpha given', 'shrink': shrink}


def fit_var(X, lam=None, keep_diag=False, ridge='paper', shrink='zero', runs=None, return_ridge=False):
    """X is time x regions, on the scale the VAR is fit on (iec_person passes each run demeaned, see the module
    docstring). Returns M1 (n x n) and the residuals R (lag pairs x n), plus the ridge used when return_ridge is True.
    See the module docstring for `lam`, `ridge`, `shrink` and `runs`. X must be finite with no constant region (see
    check_series). A ridge or shrink that is not one of the choices above raises ValueError naming them."""
    _check_options(ridge if lam is None else None, shrink)
    return _fit_var(check_series(X, runs, min_run=1), lam, keep_diag, ridge, shrink, runs, return_ridge)


def _fit_var(X, lam=None, keep_diag=False, ridge='paper', shrink='zero', runs=None, return_ridge=False):
    """fit_var without the input checks, for callers that have made them."""
    info = resolve_ridge(X, ridge, lam, runs, shrink)
    Z, Y = _design(X, runs)
    A = _fit(Z, Y, info['lam'], shrink)
    R = Y - Z @ A.T
    if not keep_diag:
        A = A - np.diag(np.diag(A))
    return (A, R, info) if return_ridge else (A, R)
