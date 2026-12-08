"""FASK (Sanchez-Romero et al. 2019) in numpy. It gives the same graph as Tetrad 7.6.3 run through causal-cmd
1.12.0 with the paper's flags (Fisher Z adjacency search at alpha 1e-6, left-right rule 2, skew-edge threshold 0.3,
delta 0, no two-cycle stage). No Tetrad code is used.

Graphs are p x p with rows as targets: directed[t, s] = 1 for s --> t, (rows targets, columns sources).

Speed comes from three things:
- every independence test is a partial correlation read from the full-sample correlation matrix; for a vertex a and
  a conditioning set S one batched solve against R[S, S] gives the tests of a against all its neighbours;
- at each depth all tests over the adjacency sets frozen at the start of the depth are run in one batch, and the
  serial walk then only checks which independent sets are still inside the live neighbour set (deletions only shrink
  it, so this gives exactly the live-update search Tetrad runs);
- the left-right scores for all pairs come from three masked matrix products.
`fask_frequencies` runs subsamples in separate processes.

backend='numba' runs the adjacency search compiled with numba (iec._fas_numba), repeating the arithmetic of the numpy
code here, which is the reference. backend='auto' (the default) runs the compiled search where numba is installed and
this build repeats the reference's arithmetic to the bit, and the reference elsewhere (see COMPILED_SEARCH_ON)."""
import importlib
import itertools
import os
import sys
import threading
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager

import numpy as np
from scipy.special import ndtr

from .var import check_series


def subsamples(T, n_sub, seed):
    """n_sub sorted random half-length row subsets (without replacement) of T rows."""
    rng = np.random.default_rng(seed)
    m = int(np.ceil(T / 2))
    return [np.sort(rng.choice(T, m, replace=False)) for _ in range(n_sub)]


CHUNK = 2_000_000  # floats per batch of conditioning sets
PACK = 8  # independence flags are stored as packed bits, 8 neighbours per byte


def corr(X):
    """Full-sample correlation matrix (n - 1 denominators, which cancel)."""
    Xc = X - X.mean(0)
    C = Xc.T @ Xc / (len(X) - 1)
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def fisher_p(r, n, k):
    """Two-sided Fisher Z p-value of a partial correlation r given k conditioning variables."""
    a = np.abs(r)
    with np.errstate(divide='ignore', invalid='ignore'):  # |r| = 1 on the diagonal
        z = np.sqrt(n - 3 - k) * 0.5 * (np.log(1 + a) - np.log(1 - a))
    return 2 * (1 - ndtr(z))


def _tests(R, n, a, N, K, alpha, info):
    """Independence of a with each b in N given each row S of K (global indices). Returns bool (m, len(N)), False
    where b is in S."""
    m, d = K.shape
    out = np.zeros((m, len(N)), bool)
    step = max(1, CHUNK // ((len(N) + 1) * d))
    for s in range(0, m, step):
        p, inS = _chunk_p(R, n, a, N, K[s:s + step])
        if np.isnan(p).any():
            raise FloatingPointError('NaN p-value in the adjacency search')
        out[s:s + step] = p > alpha
        if info is not None:
            info['tests'] += int((~inS).sum())
            info['near_alpha'] += int((np.abs(p[~inS] / alpha - 1) < 1e-9).sum())
    return out


def _chunk_p(R, n, a, N, Ks):
    """(p, inS): the p-values of a against each b in N given each row S of Ks, 0 where b is in S (inS)."""
    d = Ks.shape[1]
    V = np.concatenate([[a], N])
    RSS = R[Ks[:, :, None], Ks[:, None, :]]
    RSV = R[Ks][:, :, V]
    W = np.linalg.solve(RSS, RSV)  # an exactly singular R[S, S] raises; Tetrad also aborts there
    raa = R[a, a] - np.einsum('md,md->m', RSV[:, :, 0], W[:, :, 0])
    rbb = R[N, N] - np.einsum('mdv,mdv->mv', RSV[:, :, 1:], W[:, :, 1:])
    rab = R[a, N] - np.einsum('md,mdv->mv', RSV[:, :, 0], W[:, :, 1:])
    inS = (Ks[:, :, None] == N[None, None, :]).any(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        p = fisher_p(rab / np.sqrt(raa[:, None] * rbb), n, d)
    p[inS] = 0.0
    return p, inS


BACKENDS = ('auto', 'numba', 'python')

COMPILED_SEARCH_ON = True
# The one switch for the compiled adjacency search (iec._fas_numba). While True, backend='auto' runs the compiled
# search wherever numba imports, compiles and passes the arithmetic probe, and the numpy reference elsewhere. While
# False, backend='auto' runs the reference everywhere and backend='numba' refuses. Either way backend='numba' refuses
# on a build whose arithmetic the probe finds it cannot repeat to the bit.

_AUTO = None  # backend='auto' as resolved in this process, once the switch is on


def _compiled():
    """(module, exact): iec._fas_numba imported, its search compiled and its arithmetic probed (see
    iec._fas_numba.ready)."""
    module = importlib.import_module(__package__ + '._fas_numba')
    return module, module.ready()


def _backend(backend, exact_only=True):
    """'numba' or 'python' for a backend argument (see COMPILED_SEARCH_ON). 'auto' falls back to the numpy
    reference when numba is not installed, when the compiled search fails to import, compile or probe (with one
    warning) and when the probe finds this build's arithmetic not repeated to the bit. exact_only=False lets
    backend='numba' run where the switch is off or the probe fails."""
    global _AUTO
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    if backend == 'python':
        return 'python'
    if backend == 'auto':
        if not COMPILED_SEARCH_ON:
            return 'python'
        if _AUTO is None:
            try:
                _AUTO = 'numba' if _compiled()[1] else 'python'
            except ModuleNotFoundError:  # numba is not installed
                _AUTO = 'python'
            except Exception as e:
                _AUTO = 'python'
                warnings.warn(f'the compiled adjacency search could not start ({type(e).__name__}: {e}); FASK runs '
                              'the numpy reference', RuntimeWarning, stacklevel=3)
        return _AUTO
    if exact_only and not COMPILED_SEARCH_ON:
        raise ValueError("backend='numba' runs the compiled adjacency search, which is switched off in this build; "
                         "leave backend at 'auto' for the numpy reference")
    try:
        _, exact = _compiled()
    except ImportError as e:
        raise ImportError("backend='numba' needs numba (pip install numba); backend='python' runs without "
                          'it') from e
    if exact_only and not exact:
        raise ValueError("the compiled adjacency search cannot repeat this numpy and scipy build's arithmetic to the "
                         "bit, so a test within rounding of alpha may be decided differently; backend='python' runs "
                         'the reference')
    return 'numba'


def adjacency_search(X, alpha=1e-6, stable=False, max_depth=1000, info=None, backend='auto', n=None):
    """Fast adjacency search with the Fisher Z test. Returns the undirected graph as a symmetric bool matrix.
    stable=False reproduces Tetrad 7.6.3, where deletions made during a depth shrink the neighbour sets of later
    pairs at that depth. stable=True freezes the neighbour sets per depth (PC-stable). backend: 'auto' (the default)
    runs the compiled search where numba is installed and passes the exactness probe, otherwise the numpy reference.
    'python' runs the reference and 'numba' the compiled search (it needs numba). X must be finite with no constant
    region (see iec.var.check_series). n: the sample size the tests are scored at (see fask)."""
    return _adjacency_search(check_series(X), alpha, stable, max_depth, info, backend, True, _test_n(n))


def _adjacency_search(X, alpha=1e-6, stable=False, max_depth=1000, info=None, backend='auto', exact_only=True,
                      n=None):
    """adjacency_search without the input checks, for callers that have made them."""
    n = X.shape[0] if n is None else n
    if _backend(backend, exact_only) == 'numba':
        return importlib.import_module(__package__ + '._fas_numba').adjacency_search(
            corr(X), n, alpha, stable, max_depth, info)
    p = X.shape[1]
    R = corr(X)
    A = fisher_p(R, n, 0) <= alpha  # marginal pass (depth 0 repeats it and removes nothing)
    np.fill_diagonal(A, False)
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p)]
    d = 1
    while d <= max_depth and (A.sum(1) > d).any():
        A0 = A.copy()
        nbrs = [np.flatnonzero(A0[a]) for a in range(p)]
        found = {}  # a -> (K rows with some independence, their tests as packed bits, column of each neighbour)
        for a in range(p):
            N = nbrs[a]
            if len(N) - 1 < d:
                continue
            Ks, Is = [], []
            for K in _subsets(N, d, max(1, CHUNK // ((len(N) + 1) * d))):  # bounded memory at any depth
                I = _tests(R, n, a, N, K, alpha, info)
                keep = I.any(1)
                if keep.any():
                    Ks.append(K[keep])
                    Is.append(np.packbits(I[keep], axis=1))
            if Ks:
                found[a] = (np.concatenate(Ks), np.concatenate(Is), {b: c for c, b in enumerate(N)})

        def deletes(a, b):
            if a not in found:
                return False
            K, I, col = found[a]
            c = col[b]
            hit = (I[:, c // PACK] >> (PACK - 1 - c % PACK)) & 1 == 1
            if not hit.any():
                return False
            if stable:
                return True
            return A[a][K[hit]].all(1).any()  # an independent set still inside the live adj(a)

        for x, y in pairs:
            if A[x, y] and (deletes(x, y) or deletes(y, x)):
                A[x, y] = A[y, x] = False
        d += 1
    return A


def _subsets(N, d, size):
    """The d-subsets of N in lexicographic order, in arrays of at most `size` rows."""
    it = itertools.combinations(N, d)
    while True:
        block = np.array(list(itertools.islice(it, size)), dtype=np.intp).reshape(-1, d)
        if not len(block):
            return
        yield block


def _skew(D):
    m = D - D.mean(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.mean(m ** 3, 0) / np.mean(m ** 2, 0) ** 1.5


def pair_scores(X, delta=0.0):
    """Rule-2 left-right score lr[i, j] (i < j used; > 0 means i --> j) and the skew-edge statistic
    |ce(x, y | x > 0) - ce(x, y | y > 0)| for all pairs, plus the zero-difference screen. ce is the correlation
    without re-centring over the rows where the conditioning column is positive, on standardised data."""
    n = len(X)
    D = (X - X.mean(0)) / np.sqrt(((X - X.mean(0)) ** 2).sum(0) / (n - 1))
    P = (D > 0).astype(float)
    S1 = P.T @ D            # [i, j]: sum of D_j over rows with D_i > 0
    S2 = P.T @ D ** 2       # [i, j]: sum of D_j^2 over rows with D_i > 0
    Sxy = (P * D).T @ D     # [i, j]: sum of D_i D_j over rows with D_i > 0
    cnt = P.sum(0)
    with np.errstate(invalid='ignore', divide='ignore'):
        ce = Sxy / np.sqrt(np.diag(S2)[:, None] * S2)   # ce[i, j] = ce(x_i, x_j | x_i > 0)
        diff = ce - ce.T                                # diff[i, j] = ce(.|x_i > 0) - ce(.|x_j > 0)
        # Pearson correlation inside each subset, for the zero-difference screen
        sx = np.diag(S1)[:, None]
        cov = Sxy - sx * S1 / cnt[:, None]
        vx = np.diag(S2)[:, None] - sx ** 2 / cnt[:, None]
        vy = S2 - S1 ** 2 / cnt[:, None]
        pc = cov / np.sqrt(vx * vy)                     # pc[i, j] = corr(x_i, x_j | x_i > 0)
        zv = (np.arctanh(pc) - np.arctanh(pc.T)) / np.sqrt(1 / (cnt[:, None] - 3) + 1 / (cnt[None, :] - 3))
    sk = np.sign(_skew(D))
    lr = diff * sk[:, None] * sk[None, :]
    r = corr(X)
    lr = np.where(r < delta, -lr, lr)  # strict, as in the spec
    return lr, np.abs(diff), zv, r


def fask(X, alpha=1e-6, skew_threshold=0.3, delta=0.0, two_cycle_threshold=0.0, stable=False, info=None,
         backend='auto', n=None):
    """FASK on a time x regions array. Returns (directed, two_cycles): directed p x p uint8 with rows targets, and
    the list of two-cycle pairs (always empty with two_cycle_threshold 0, the paper's setting).
    info, if a dict, collects the adjacency graph G0, test counts and backend, the adjacency search that ran ('numba'
    or 'python'). backend: the adjacency search's (see "from iec.fask import adjacency_search").
    X must be finite with no constant region (see iec.var.check_series).

    n: the sample size the independence tests are scored at. None (the default) uses X's own rows, as Tetrad does.
    With fewer rows a pair then needs a stronger partial correlation to stay adjacent, so a shorter scan keeps fewer
    pairs. A number keeps the bar on partial correlation where it is with n rows at any length of X: n = 1200, the
    paper's subsamples (half its 2,400 frames), keeps the paper's bar. The correlations always come from X's rows."""
    return _fask(check_series(X), alpha, skew_threshold, delta, two_cycle_threshold, stable, info, backend,
                 True, _test_n(n))


def _test_n(n):
    """n for the Fisher Z tests: None, or an integer of at least 10. Raises ValueError otherwise."""
    if n is None:
        return None
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 10:
        raise ValueError(f'n is the sample size the tests are scored at: None or an integer of at least 10, got {n!r}')
    return int(n)


def _fask(X, alpha=1e-6, skew_threshold=0.3, delta=0.0, two_cycle_threshold=0.0, stable=False, info=None,
          backend='auto', exact_only=True, n=None):
    """fask without the input checks, for callers that have made them (a subsample keeps its rows' checks)."""
    X = np.asarray(X, dtype=float)
    if np.isnan(X).any():
        raise ValueError('NaN in the data')
    if (X.std(0) == 0).any():
        raise ValueError('a constant column (Tetrad aborts with an undefined p-value)')
    if two_cycle_threshold > 0:
        raise NotImplementedError('the two-cycle stage is not ported (it never runs at threshold 0)')
    backend = _backend(backend, exact_only)
    if info is not None:
        info.update(tests=0, near_alpha=0, backend=backend)
    G0 = _adjacency_search(X, alpha, stable, info=info, backend=backend, exact_only=exact_only, n=_test_n(n))
    lr, sdiff, zv, _ = pair_scores(X, delta)
    p = X.shape[1]
    iu = np.triu(np.ones((p, p), bool), 1)
    cand = iu & (G0 | (sdiff > skew_threshold)) & ~(np.abs(zv) <= two_cycle_threshold)
    directed = np.zeros((p, p), np.uint8)
    i, j = np.nonzero(cand & (lr > 0))
    directed[j, i] = 1  # i --> j
    i, j = np.nonzero(cand & (lr < 0))
    directed[i, j] = 1  # j --> i
    if info is not None:
        info['G0'] = G0
    return directed, []


_R = None


def _init(R):
    global _R
    _R = R


def _one(args):
    rows, kw = args
    return _fask(_R[rows], **kw)[0]


_FASK_OPTIONS = ('alpha', 'skew_threshold', 'delta', 'two_cycle_threshold', 'stable', 'backend', 'n')


def fask_frequencies(R, n_sub=100, seed=0, workers=1, **kw):
    """FASK on n_sub random half-length subsamples of R (time x regions), the rows drawn by subsamples(T, n_sub, seed).
    Returns dict(adj, orient) of edge shares, rows targets, and backend, the adjacency search that ran ('numba' or
    'python'). R must be finite with no constant region (see iec.var.check_series).

    workers > 1 runs the subsamples in that many new processes, with the same result as workers=1. The new processes
    start without re-running the calling script, so a script needs no if __name__ == "__main__": guard for them.
    kw goes to fask (alpha, skew_threshold, delta, two_cycle_threshold, stable, backend, n); the processes all run the
    backend chosen here. Each subsample needs more rows than regions, so ceil(T/2) <= regions raises ValueError."""
    unknown = sorted(set(kw) - set(_FASK_OPTIONS))
    if unknown:
        raise TypeError(f'fask_frequencies got unexpected keyword arguments {unknown}; fask takes {_FASK_OPTIONS}')
    R = check_series(R, what='R')
    m = int(np.ceil(R.shape[0] / 2))
    if m <= R.shape[1]:
        raise ValueError(f'FASK subsamples of {m} frames for {R.shape[1]} regions: each subsample holds half the frames '
                         'and needs more frames than regions. Use more runs, or a map with fewer regions (the coarsest '
                         'shipped map is Schaefer 200)')
    return _fask_frequencies(R, n_sub, seed, workers, **kw)


_MAIN_LOCK = threading.Lock()


@contextmanager
def _script_hidden():
    """Hide the calling script from the processes started inside this block.

    On macOS and Windows (and under forkserver) a new process re-imports the script that started Python, found from
    __main__'s __file__ or __spec__, before it runs anything. A script without an if __name__ == "__main__": guard
    then re-runs its own body in every worker; under Python 3.9 the parent waits for ever. The workers here need
    nothing from the script (their functions live in this module), so __file__ and __spec__ are taken off __main__
    while they start and put back after."""
    with _MAIN_LOCK:  # two threads must not interleave the save and the restore
        main = sys.modules.get('__main__')
        saved = {k: main.__dict__[k] for k in ('__file__', '__spec__') if main is not None and k in main.__dict__}
        try:
            if main is not None:
                main.__dict__.pop('__file__', None)
                if '__spec__' in saved:
                    main.__spec__ = None
            yield
        finally:
            if main is not None:
                main.__dict__.update(saved)


def _fask_frequencies(R, n_sub=100, seed=0, workers=1, **kw):
    """fask_frequencies without the input checks, for callers that have made them."""
    R = np.asarray(R, dtype=float)
    kw = dict(kw, backend=_backend(kw.get('backend', 'auto'), kw.get('exact_only', True)))
    jobs = [(a, kw) for a in subsamples(R.shape[0], n_sub, seed)]
    if workers <= 1:
        _init(R)
        out = [_one(j) for j in jobs]
    else:
        try:
            with _script_hidden(), ProcessPoolExecutor(min(workers, os.cpu_count() or 1), initializer=_init,
                                                       initargs=(R,)) as ex:
                out = list(ex.map(_one, jobs))
        except BrokenProcessPool as e:
            raise RuntimeError('workers > 1 starts new processes, and they stopped; use workers=1') from e
    orient = np.mean(out, 0)
    adj = np.mean([(o + o.T) > 0 for o in out], 0)
    return dict(adj=adj, orient=orient, backend=kw['backend'])
