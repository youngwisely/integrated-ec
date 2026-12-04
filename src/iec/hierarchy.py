"""Hierarchy levels from an EC matrix, and how far each region's rank moves across several matrices.

Rows are targets and columns are sources (EC[t, s] is s -> t).

Levels from difference equations are defined only up to a constant, so something has to fix it: V1 is fixed at 0, as
the paper reads the hierarchy. `hierarchy_levels` follows the paper's MATLAB readout (with BCT threshold_absolute /
threshold_proportional):
1. keep the round((n^2 - n) * p) strongest |EC| off-diagonal entries (signed values kept);
2. one equation per kept edge, EC[t, s] = h[t] - h[s], with h fixed at 0 for the V1 rows `zero`;
3. least squares; winsorize the estimates at their 99th percentile (MATLAB prctile, i.e. numpy 'hazen');
4. rescale the estimates to [0, 10]; the V1 rows are then set to 0, as the MATLAB code does.
The published resting hierarchy is this readout with p = 0.15 and zero=(0, 180) on MMP-360: references [1, 181] in
MATLAB numbering, both V1s. The V1 rows come from zero=, or from atlas= for a shipped atlas (iec.datasets.list_maps();
each map's sidecar records its rows, meta['reference_rows']['rows']). With neither, a 360-region matrix is taken to
be HCP-MMP1.0 in key order (rows 0 and 180, with a warning), and a matrix of any other size is refused.
Regions with no path in the kept-edge graph to a V1 row have no level and are returned as NaN (the rescaling
runs over the rest), and a V1 row with no kept edge raises.

The matrix must be square and finite: code an absent edge as 0, not NaN.

Levels from signed EC count a negative (suppressive) output like an input, so a region that suppresses higher regions
rises.

`band_report` reads the levels of several matrices (for example the mixes `weight_sensitivity` builds at
neighbouring weights) and says how far each region's rank moves."""
import warnings

import numpy as np
from scipy import stats


def keep_strongest(ec, p):
    n = ec.shape[0]
    a = np.abs(ec).astype(float)
    np.fill_diagonal(a, 0.0)
    flat = a.ravel(order='F')
    ind = np.flatnonzero(flat)
    order = np.argsort(-flat[ind], kind='stable')
    keep = ind[order[: int(round((n * n - n) * p))]]
    mask = np.zeros(n * n, dtype=bool)
    mask[keep] = True
    return mask.reshape((n, n), order='F')


def _square(ec):
    """ec as a float array, after checking that it is a finite square matrix (scipy.sparse is converted)."""
    if hasattr(ec, 'toarray'):
        ec = ec.toarray()
    ec = np.asarray(ec, dtype=float)
    if ec.ndim != 2 or ec.shape[0] != ec.shape[1]:
        raise ValueError('ec must be a square n x n matrix, got shape %s' % (ec.shape,))
    bad = ~np.isfinite(ec)
    if bad.any():
        first = tuple(int(i) for i in np.argwhere(bad)[0])
        raise ValueError('ec has %d non-finite entries (the first at row, column %s); set absent edges to 0'
                         % (int(bad.sum()), first))
    return ec


def _edge_components(src, tgt, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(src)), (src, tgt)), shape=(n, n)), directed=False)[1]


_GLASSER_ROWS = (0, 180)
_NO_ROWS_WARNING = ("No V1 rows given: rows 0 and 180 are taken as the two V1s, as in the HCP-MMP1.0 (Glasser) atlas "
                    "in key order. For another 360-region atlas or row order, pass zero= with the V1 rows, or atlas= "
                    "with a shipped atlas's name (iec.datasets.list_maps()).")


def _check_rows(zero, n):
    zero = np.atleast_1d(np.asarray(zero))
    if zero.size == 0 or zero.ndim != 1 or zero.dtype.kind not in 'iu':
        raise ValueError('zero= must be one or more integer row indices, got %r' % (zero.tolist(),))
    if np.any(zero < 0) or np.any(zero >= n):
        raise ValueError('zero= rows %s out of range for %d regions; pass the V1 rows of your matrix (rows 0 and 180 '
                         'are for 360-region Glasser arrays)' % (zero.tolist(), n))
    return zero


def reference_rows(n, zero=None, atlas=None, names=None, warn=True):
    """The V1 rows that hierarchy_levels fixes at 0, for a matrix of n regions (see hierarchy_levels). Returns a tuple
    of ints."""
    if atlas is not None:
        from . import datasets
        h = datasets.fetch_hierarchy(atlas)
        if len(h['names']) != n:
            raise ValueError('the %s map has %d regions and this matrix %d: pass the atlas your matrix is on, or zero= '
                             'with its V1 rows' % (atlas, len(h['names']), n))
        rows = tuple(int(r) for r in h['meta']['reference_rows']['rows'])
        if zero is not None and sorted(int(r) for r in _check_rows(zero, n)) != sorted(rows):
            raise ValueError('zero=%s differs from the V1 rows of the %s map %s: pass one of them'
                             % (_check_rows(zero, n).tolist(), atlas, list(rows)))
        _check_names(names, h, atlas, rows)
        return rows
    if zero is not None:
        if names is not None:
            raise ValueError("names= is checked against a shipped atlas's map, so it needs atlas= as well (zero=, if "
                             "also given, must then be that map's V1 rows). With your own V1 rows in zero=, leave "
                             "names out.")
        return tuple(int(r) for r in _check_rows(zero, n))
    if n != 360:
        raise ValueError("hierarchy_levels fixes V1 at the bottom, so it needs the V1 rows of your matrix. This matrix "
                         "has %d regions, not the 360 of HCP-MMP1.0: pass zero= with the V1 rows (for example one per "
                         "hemisphere), or atlas= with a shipped atlas's name ('schaefer200', 'schaefer400', "
                         "'gordon333')." % n)
    if names is not None:
        from . import datasets
        _check_names(names, datasets.fetch_hierarchy('mmp360'), 'mmp360', _GLASSER_ROWS)
    elif warn:
        import warnings
        warnings.warn(_NO_ROWS_WARNING, UserWarning, stacklevel=3)
    return _GLASSER_ROWS


def _check_names(names, h, atlas, rows):
    if names is None:
        return
    mine, theirs = [str(x) for x in np.asarray(names).ravel().tolist()], [str(x) for x in h['names'].tolist()]
    if mine != theirs:
        bad = [(i, theirs[i], mine[i]) for i in range(min(len(mine), len(theirs))) if mine[i] != theirs[i]]
        raise ValueError("names do not match the %s map's row order (%d against %d regions; first mismatches as (row, "
                         "map, yours): %s). V1 is read at rows %s of that order: put your rows in it (HCP-MMP1.0 runs "
                         "right hemisphere first), or pass zero= with your own V1 rows."
                         % (atlas, len(mine), len(theirs), bad[:5], list(rows)))


def hierarchy_levels(ec, p=0.15, zero=None, atlas=None, names=None, gauge=None):
    """Levels of each region, with V1 fixed at 0 (see the module docstring); the published readout on MMP-360 is
    hierarchy_levels(M, zero=(0, 180)), or atlas='mmp360'.

    zero: the V1 rows of ec. atlas: a shipped atlas ('mmp360', 'schaefer200', 'schaefer400', 'gordon333'), whose
    V1 rows are read from its map; zero=, when also given, must name the same rows. With neither, a 360-region matrix
    is taken to be HCP-MMP1.0 in key order (rows 0 and 180) and a warning says so; any other size raises. names:
    your regions' names in the order of ec; with atlas= (or the 360-region assumption) they must equal the map's
    names entry by entry, which catches a hemisphere-swapped matrix; with zero= alone it is refused, since there is
    no map to check it against. p=1 keeps every nonzero off-diagonal edge. ec
    must be a finite square matrix, and the rows in `zero` must lie in 0..n-1."""
    ec = _square(ec)
    if gauge not in (None, 'pinned'):
        raise ValueError("hierarchy_levels reads the hierarchy the paper's way, with V1 fixed at 0, and has no other "
                         "readout; leave gauge out.")
    rows = reference_rows(ec.shape[0], zero, atlas, names)
    return _pinned_levels(ec, p, rows)


_SPARSE = ("%s, so nothing ties the other levels to it. This happens when that V1 row is weakly connected in this "
           "matrix, as in a sparse matrix (one person's estimate, a group of few people) or a single component read "
           "alone. Keep a larger share of connections with p= (now %g), or read the hierarchy from a larger group.")


class _V1Unread(ValueError):
    """A V1 row the kept connections do not tie to the other regions."""


def _pinned_levels(ec, p, zero):
    """The paper's readout of a checked square matrix ec with the rows `zero` fixed at 0."""
    n = ec.shape[0]
    zero = _check_rows(zero, n)
    mask = keep_strongest(ec, p)
    src, tgt = np.nonzero(mask.T)
    comp = _edge_components(src, tgt, n)
    degree = np.bincount(src, minlength=n) + np.bincount(tgt, minlength=n)
    if np.any(degree[zero] == 0):
        raise _V1Unread(_SPARSE % ('V1 (rows %s) has none of the strongest %g%% of connections'
                                    % (zero[degree[zero] == 0].tolist(), 100 * p), p))
    reached = np.isin(comp, comp[zero])
    if not np.setdiff1d(np.flatnonzero(reached), zero).size:
        raise _V1Unread(_SPARSE % ('V1 (rows %s) reaches no other region through the strongest %g%% of connections'
                                    % (zero.tolist(), 100 * p), p))
    if not reached.all():
        # regions with no path to a reference get no level; solve on the rest only
        h = np.full(n, np.nan)
        keep = reached[src]
        src, tgt = src[keep], tgt[keep]
        free = np.setdiff1d(np.flatnonzero(reached), zero)
        h[zero] = 0.0
    else:
        h = np.zeros(n)
        free = np.setdiff1d(np.arange(n), zero)
    X = np.zeros((len(src), n))
    X[np.arange(len(src)), tgt] = 1.0
    X[np.arange(len(src)), src] = -1.0
    est = np.linalg.lstsq(X[:, free], ec[tgt, src], rcond=None)[0]
    est = np.minimum(est, np.percentile(est, 99, method='hazen'))
    h[free] = (est - est.min()) / (est.max() - est.min()) * 10.0
    return h


LEVEL_COLUMNS = ('level', 'level_published')


def compare_levels(levels, atlas='mmp360', zero=None, p=None, column=None, names=None):
    """Spearman correlation of your levels with a shipped resting hierarchy read the same way.

    Levels read with different V1 rows or a different share of kept connections are different maps of one matrix,
    so this function compares only levels read with the map's own V1 rows and share: pass the zero= and p= your
    levels were read with. It refuses when either is not given or differs from the map's
    (meta['reference_rows']['rows'] and meta['threshold_p']).

    levels: one value per region of `atlas`, in the shipped map's row order (NaN where a region has no level).
    column: the shipped column to compare with; None takes 'level'. On mmp360, 'level_published' (the paper's own
    map, equal to 'level') can be named too. names, when
    given, must equal the map's region names entry by entry.

    Returns {'spearman', 'n', 'column', 'atlas'}; n counts the regions finite in both."""
    from . import datasets
    h = datasets.fetch_hierarchy(atlas)
    meta = h['meta']
    rows = sorted(int(r) for r in meta['reference_rows']['rows'])
    if zero is None or p is None:
        raise ValueError('pass the zero= and p= your levels were read with; the %s map is read with V1 at rows %s and '
                         'p=%g' % (atlas, rows, meta['threshold_p']))
    mine = sorted(int(r) for r in np.atleast_1d(np.asarray(zero)).ravel().tolist())
    if mine != rows or not np.isclose(float(p), float(meta['threshold_p']), rtol=0, atol=1e-12):
        raise ValueError('your levels were read with V1 at rows %s and p=%g, the %s map with V1 at rows %s and p=%g: '
                         'these are different maps and are not compared. Read your levels with '
                         'hierarchy_levels(M, atlas=%r)' % (mine, float(p), atlas, rows, meta['threshold_p'], atlas))
    if column is None:
        column = 'level'
    if column not in LEVEL_COLUMNS or column not in h:
        raise ValueError('column must be one of %s on the %s map; got %r'
                         % ([c for c in LEVEL_COLUMNS if c in h], atlas, column))
    lv = np.asarray(levels, dtype=float).ravel()
    ref = np.asarray(h[column], dtype=float)
    if lv.size != ref.size:
        raise ValueError('levels has %d entries and the %s map %d regions' % (lv.size, atlas, ref.size))
    if names is not None:
        mine, theirs = [str(x) for x in np.asarray(names).ravel().tolist()], [str(x) for x in h['names'].tolist()]
        if mine != theirs:
            bad = [i for i in range(min(len(mine), len(theirs))) if mine[i] != theirs[i]]
            raise ValueError("names do not match the %s map's (%d against %d regions; first mismatched rows %s)"
                             % (atlas, len(mine), len(theirs), bad[:5]))
    ok = np.isfinite(lv) & np.isfinite(ref)
    if ok.sum() < 3 or np.ptp(lv[ok]) == 0:
        raise ValueError('levels has too few finite, varying entries to compare')
    return {'spearman': float(stats.spearmanr(lv[ok], ref[ok])[0]), 'n': int(ok.sum()), 'column': column,
            'atlas': atlas}


def band_report(ecs, reference=None, flag=None, p=0.15, zero=None, atlas=None, names=None):
    """ecs: dict label -> EC matrix (for example a mix at each of several weights). reference: optional levels to
    compare with (for example the published map). Returns dict with the levels and ranks of each matrix, the Spearman
    correlation of each with the first and with the reference, each region's rank range across them, and the regions
    whose range exceeds `flag` (default: 10% of the regions). 'dropped' lists the regions that have a level in some
    matrices and none (NaN) in others; they are the least stable kind and are flagged too. Needs at least two
    matrices. p, zero, atlas and names are as in hierarchy_levels; the V1 rows are found once for all the matrices."""
    keys = list(ecs)
    if len(keys) < 2:
        raise ValueError('band_report needs at least two matrices to compare, got %s' % (keys,))
    mats = {a: _square(ecs[a]) for a in keys}
    rows = reference_rows(mats[keys[0]].shape[0], zero, atlas, names)
    return _band({a: _pinned_levels(mats[a], p, rows) for a in keys}, reference, flag)


def _band(levels, reference=None, flag=None):
    """band_report's summary of levels already read (dict label -> levels)."""
    keys = list(levels)

    def ranks_of(h):
        r = np.full(len(h), np.nan)
        ok = np.isfinite(h)
        r[ok] = stats.rankdata(h[ok])
        return r

    def rho(x, y):
        ok = np.isfinite(x) & np.isfinite(y)
        return float(stats.spearmanr(x[ok], y[ok])[0])

    ranks = {a: ranks_of(levels[a]) for a in keys}
    R = np.array([ranks[a] for a in keys])
    with warnings.catch_warnings():       # a region with no level in any matrix keeps a NaN range, without a warning
        warnings.simplefilter('ignore', RuntimeWarning)
        rng = np.nanmax(R, 0) - np.nanmin(R, 0) if np.isfinite(R).any() else np.zeros(R.shape[1])
    n = R.shape[1]
    missing = np.isnan(R)
    dropped = np.flatnonzero(missing.any(0) & ~missing.all(0))
    flag = 0.1 * n if flag is None else flag
    out = {'alphas': keys, 'labels': keys, 'levels': levels, 'ranks': ranks, 'rank_range': rng,
           'dropped': dropped.tolist(),
           'flagged': np.union1d(np.flatnonzero(np.nan_to_num(rng) > flag), dropped).astype(int).tolist(),
           'spearman_to_first': {a: rho(levels[keys[0]], levels[a]) for a in keys}}
    if reference is not None:
        ref = np.asarray(reference, dtype=float)
        out['spearman_to_reference'] = {a: rho(ref, levels[a]) for a in keys}
    return out
