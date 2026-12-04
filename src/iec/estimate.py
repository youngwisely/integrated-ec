"""iEC for one person: ridge VAR(1) and FASK frequencies, each scaled to max |.| = 0.1, mixed as G (w_VAR VAR + w_FASK FASK).

Rows are targets and columns are sources (EC[t, s] is s -> t).
Recipes hold the mixing weights. "hcp_rest_mmp360" holds the published resting weights: the published iEC equals
2.0987 VAR + 5.0713 FASK on the max-scaled matrices, so G = 7.1700 and w = (0.2927, 0.7073).

This is the paper's construction. The VAR is fit on each run demeaned, not rescaled, with ridge 'paper' (alpha
500/2399, about 0.21, everything shrunk to zero). FASK runs on the series z-scored (per run when runs is given). Each
matrix is scaled by its maximum and the two are mixed with the published weights. The group hierarchy then comes from
the published readout (iec.hierarchy_levels(M, zero=(0, 180))).

The construction expects parcel series on the paper's scale, as iec.parcel_series builds them: every grayordinate
z-scored within its run, then averaged in the parcel. Series made another way, z-scored per region or in percent signal
change, change the VAR's direction, because z-scoring reweights each coupling by the ratio of the two regions' SDs.
Build them the same way."""
import warnings

import numpy as np
from scipy import stats

from .fask import _backend, _fask_frequencies
from .var import _design, _fit_var, run_edges, check_series

RECIPES = {
    'hcp_rest_mmp360': {'b': (2.0987, 5.0713), 'var_ridge': 'paper', 'n_sub': 100, 'fask_threshold': 0.1,
                        'source': 'published resting iEC, MMP-360, HCP REST1 LR+RL, TR 0.72 (Oh et al. 2026)',
                        # the reference ranges are measured on 220 HCP young adults at rest (MSMAll, paper
                        # ridge, cortex only)
                        'reference': {'tr': 0.72, 'frames_min': 1200, 'regions': 360,
                                     'range': {'var_max_over_q99': [2.8502680598024046, 5.32339571376996],
                                               'fask_max_over_q99': [1.0100295305252076, 1.1560948014259336],
                                               'fask_saturated_fraction': [0.0, 0.011527834213734257],
                                               'residual_skew_median': [0.03229440392851277, 0.04909470946412811],
                                               # the filtering check: the same 220 people, REST1 LR and RL, runs
                                               # kept apart
                                               'hf_power_share': [0.28086680647146794, 0.6245232420652106],
                                               'f99_hz': [0.6666666666666666, 0.6840277777777778],
                                               'lag1_autocorr': [0.30192392013056313, 0.7188499485836203],
                                               # the series' scale (median within-run SD of a region, the scale
                                               # iec.parcel_series gives)
                                               'series_sd_median': [0.29684376725596806, 0.45461070378074425]},
                                     # other TRs: the same 220 people decimated to every k-th frame within each run
                                     # (k 2-4), each block measured by the rule of the base range. FASK's max over
                                     # its 99th percentile has no finite range there (too few of a person's edges
                                     # survive for a 99th percentile), so it is None.
                                     'by_tr': {
                                         1.44: {'tr': 1.44, 'frames_min': 600, 'regions': 360,
                                                'hierarchy_vs_base': 0.93,  # 0.9329695001217244
                                                'range': {'var_max_over_q99': [2.646026975061556, 4.99856093928546],
                                                          'fask_max_over_q99': None,
                                                          'fask_saturated_fraction': [0.0, 0.004645418779562119],
                                                          'residual_skew_median': [0.04687635163182741,
                                                                                   0.08263634916490833],
                                                          'hf_power_share': [0.24422937005755224, 0.523298308086369],
                                                          'f99_hz': [0.33564814814814814, 0.34259259259259256],
                                                          'lag1_autocorr': [0.26535097614710956, 0.6461599077998674],
                                                          'series_sd_median': [0.29647688876389816,
                                                                               0.4561083091720347]}},
                                         # hierarchy_vs_base: Spearman of the group hierarchy built from the decimated
                                         # data with the one at 0.72 s, both read as hierarchy_levels reads them (V1
                                         # fixed at 0). check_input reports it as what the TR alone does; it flags
                                         # nothing.
                                         2.16: {'tr': 2.16, 'frames_min': 400, 'regions': 360,
                                                'hierarchy_vs_base': 0.89,  # 0.8916310564139451
                                                'range': {'var_max_over_q99': [2.245559928460202, 4.190751569153892],
                                                          'fask_max_over_q99': None,
                                                          'fask_saturated_fraction': [0.0, 0.0028848172975966596],
                                                          'residual_skew_median': [0.05823034526588822,
                                                                                   0.1118887853930021],
                                                          'hf_power_share': [0.21360077899137353, 0.4319506545664491],
                                                          'f99_hz': [0.22453703703703703, 0.22916666666666666],
                                                          'lag1_autocorr': [0.21536938134043795, 0.5647281153566573],
                                                          'series_sd_median': [0.2981866396211563,
                                                                               0.45480770524217523]}},
                                         2.88: {'tr': 2.88, 'frames_min': 300, 'regions': 360,
                                                'hierarchy_vs_base': 0.87,  # 0.8692052803695935
                                                'range': {'var_max_over_q99': [1.9927292115625372, 3.504414605055944],
                                                          'fask_max_over_q99': None,
                                                          'fask_saturated_fraction': [0.0, 0.002098395457490707],
                                                          'residual_skew_median': [0.06790157562188172,
                                                                                   0.11430637305709336],
                                                          'hf_power_share': [0.16873623195354231, 0.3329160825887974],
                                                          'f99_hz': [0.16898148148148148, 0.1722337962962963],
                                                          'lag1_autocorr': [0.16045771739008247, 0.491951826293365],
                                                          'series_sd_median': [0.2970300692371255, 0.4555151879103669]}},
                                     }}},
                        # frames_total is left out of the range: every reference person had exactly 2400 frames, so
                        # its range would flag any other scan length; run length is checked by frames_min instead.
}


def recipe(name):
    """The named recipe as a dict, with G (the sum of b) and w (b / G) added."""
    r = dict(RECIPES[name])
    b = np.asarray(r['b'], dtype=float)
    r['G'], r['w'] = float(b.sum()), tuple(b / b.sum())
    return r


def zscore(X):
    return (X - X.mean(0)) / X.std(0, ddof=1)  # MATLAB zscore divides by n - 1


PAPER_SHAPE = (2400, 360)  # the paper's input: HCP REST1 LR and RL joined (2 x 1,200 frames), MMP-360 cortex

# Region counts of the other shipped maps (Schaefer 200 and 400, Gordon 333), which ship group hierarchies.
_SHIPPED_GROUP_REGIONS = (200, 333, 400)


def refuse_transposed(X, what='X'):
    """Raise ValueError when X, one person's time x regions series, has fewer rows than columns: it may be transposed,
    and with fewer frames than regions it cannot be estimated either way. Any other shape passes, 1-D included;
    check_series refuses those."""
    shape = np.shape(X)
    if len(shape) == 2 and shape[0] < shape[1]:
        raise ValueError(f'{what} has {shape[0]} rows (frames) for {shape[1]} columns (regions); it may be transposed '
                         f'(regions x time), and if so pass {what}.T. Fewer frames than regions cannot be estimated '
                         'either way')


def _outside_warning(flags, n_regions, where):
    """The one warning for an input that differs from the reference data, naming each difference."""
    note = ''
    if n_regions in _SHIPPED_GROUP_REGIONS:
        note = ' On this atlas, read the group hierarchy; per-person results there are untested.'
    warnings.warn(f'{where}: the input differs from the reference data: {"; ".join(flags)}.{note} The result lists '
                  "these under 'notes'; iec.check_input(X, tr) gives more detail", stacklevel=3)


def q99(A, q=0.99):
    """The q-quantile of the nonzero off-diagonal |A|, or 0 when fewer entries are nonzero than both 1% of the
    off-diagonal entries and 1 / (1 - q), the count a quantile needs to lie below the largest (100 for the 99th
    percentile)."""
    A = np.asarray(A, dtype=float)
    a = np.abs(A[~np.eye(A.shape[0], dtype=bool)])
    nz = a[a > 0]
    if not 0 < q < 1:
        raise ValueError(f'q is a quantile between 0 and 1, got {q!r}')
    return float(np.quantile(nz, q)) if nz.size and nz.size >= min(0.01 * a.size, round(1 / (1 - q))) else 0.0


def fask_density(F):
    """The share of off-diagonal entries a FASK matrix keeps (nonzero)."""
    F = np.asarray(F)
    return float((F[~np.eye(F.shape[0], dtype=bool)] != 0).mean())


def scale(A):
    """Scale a component before mixing: 0.1 at its largest |entry|, as the paper does. A component with NaN or inf
    entries raises ValueError (it would otherwise enter the mix unscaled)."""
    A = np.asarray(A, dtype=float)
    if not np.all(np.isfinite(A)):
        raise ValueError(f'the component has {int(np.sum(~np.isfinite(A)))} NaN or inf entries; it cannot be scaled')
    m = np.max(np.abs(A))
    return A / m * 0.1 if m > 0 else A.copy()


def combine(mats, w, G):
    """G x sum_i w_i scale(mats_i). The weights were fitted for the VAR and FASK of iec_person, so other matrices may
    need other weights."""
    w = np.atleast_1d(np.asarray(w, dtype=float))
    if w.size == 1 and len(mats) == 2:
        w = np.array([w[0], 1 - w[0]])
    names = ('VAR', 'FASK') if len(mats) == 2 else [f'component {i}' for i in range(len(mats))]
    for name, m in zip(names, mats):
        if not np.all(np.isfinite(np.asarray(m, dtype=float))):
            raise ValueError(f'the {name} component has NaN or inf entries; it cannot be scaled')
    return G * sum(wi * scale(m) for wi, m in zip(w, mats))


def group_components(vars_, fasks, presence=0.1):
    """The paper's group construction from per-person components, as in the paper's code: the mean VAR over
    people, and the mean FASK frequency with edges found in fewer than `presence` of people set to 0. Per-person FASK
    frequencies are expected already thresholded (iec_person sets those below the recipe's fask_threshold to 0).
    Raises ValueError unless there is one VAR and one FASK per person, all square, finite and of one size."""
    vars_, fasks = list(vars_), list(fasks)
    if any(isinstance(m, dict) for m in vars_ + fasks):
        raise ValueError("pass each person's out['var'] and out['fask'], not the iec_person dict "
                         '(or give iec_group the list of dicts)')
    if len(vars_) != len(fasks) or not vars_:
        raise ValueError(f'vars_ and fasks must have one entry per person (got {len(vars_)} and {len(fasks)})')
    Vs = [np.asarray(v, dtype=float) for v in vars_]
    Fs = [np.asarray(f, dtype=float) for f in fasks]
    shape = Vs[0].shape
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError(f"person 0's var is {shape}, not a square regions x regions matrix")
    for kind, mats in (('var', Vs), ('fask', Fs)):
        for k, m in enumerate(mats):
            if m.shape != shape:
                raise ValueError(f"person {k}'s {kind} is {m.shape}, person 0's var is {shape}")
            if not np.all(np.isfinite(m)):
                raise ValueError(f"person {k}'s {kind} has NaN or inf entries")
    V = np.mean(Vs, axis=0)
    Fs = np.asarray(Fs)
    F = Fs.mean(0)
    return V, np.where((Fs > 0).mean(0) < presence, 0.0, F)


def iec_group(vars_, fasks=None, recipe_name='hcp_rest_mmp360', presence=0.1):
    """Group iEC as published: group components (group_components), each scaled once (the paper scales the group,
    not each person), mixed with the recipe's weights. vars_, fasks: per-person 'var' and 'fask' from iec_person, each
    person run with their own seed. Or pass the list of iec_person outputs as vars_ and leave fasks out; then a
    warning says when two people share a seed and a frame count, since their FASK subsamples are then the same.

    Returns dict(iec, var, fask, recipe, G, w, n_people, notes, fask_density). 'notes' lists how the input differs
    from the reference data (HCP resting state, MMP-360): a region count other than 360 and, when iec_person outputs
    are passed, everything they listed; one warning says so when it is not empty."""
    r = recipe(recipe_name)
    if fasks is None:
        outs = list(vars_)
        if not all(isinstance(o, dict) for o in outs):
            raise ValueError('without fasks, vars_ must be the list of iec_person outputs')
        seen = {}
        for k, o in enumerate(outs):
            key = (o.get('seed'), o.get('n_frames'))
            if key[0] is not None and key in seen:
                warnings.warn(f'people {seen[key]} and {k} share seed {key[0]} and {key[1]} frames, so their FASK '
                              'subsamples are the same; give each person their own seed', stacklevel=2)
                break
            seen.setdefault(key, k)
        vars_, fasks = [o['var'] for o in outs], [o['fask'] for o in outs]
        flags = list(dict.fromkeys(f for o in outs for f in o.get('notes', ())))
    else:
        flags = []
    V, F = group_components(vars_, fasks, presence)
    n = V.shape[1]
    if n != r['reference']['regions'] and not any(f.startswith(f'{n} regions') for f in flags):
        flags.insert(0, f"{n} regions, not MMP-360's {r['reference']['regions']}")
    if flags:
        _outside_warning(flags, n, 'iec_group')
    return {'iec': combine([V, F], r['w'], r['G']), 'var': V, 'fask': F, 'recipe': recipe_name, 'G': r['G'],
            'w': r['w'], 'n_people': len(vars_), 'notes': flags, 'fask_density': fask_density(F)}


def residual_shape(R):
    """Skew and excess kurtosis of each region's VAR residuals: FASK orients by skewness, so these say how far one
    person's arrows can be trusted."""
    return {'skew': stats.skew(R, axis=0), 'excess_kurtosis': stats.kurtosis(R, axis=0)}


def iec_person(X, recipe_name='hcp_rest_mmp360', workers=1, seed=0, n_sub=None, runs=None, backend='auto'):
    """X: time x regions for one person (runs concatenated). Returns dict(iec, var, fask, residual_shape, var_ridge,
    recipe, G, w, seed, n_sub, n_frames, notes, fask_backend, fask_density). var_ridge records the alpha, lambda and
    target of the VAR's ridge, fask_backend is the FASK adjacency search that ran ('numba' or 'python'), and
    fask_density is the share of off-diagonal entries FASK keeps.

    This is the paper's construction. It expects parcel series on the paper's scale, as iec.parcel_series builds them:
    every grayordinate z-scored within its run, then averaged in the parcel. Series made another way, z-scored per
    region or in percent signal change, change the VAR's direction, because z-scoring reweights each coupling by the
    ratio of the two regions' SDs. Build them the same way.

    The VAR is fit on each run demeaned, with its scale left alone and the recipe's ridge (see iec.var). FASK runs on
    the series z-scored (per run when runs is given). runs: lengths of the runs joined in X, so that no lag pair
    crosses a join. The paper fitted each person's two runs joined as one series, so one lag pair crossed the join.
    The shipped maps pass runs=, and we recommend the same. With runs unset, X counts as one run. n_sub: the number of
    FASK subsamples (default the recipe's, 100).

    X must be a dense 2-D array with every region finite and changing over time, or a ValueError names the regions at
    fault. X with fewer frames than regions is refused (it may be regions x time, so pass X.T). FASK's subsamples hold
    half the frames, and when they hold no more frames than regions, iec_person refuses: use more runs, or a map with
    fewer regions (the coarsest shipped map is Schaefer 200). A warning says when the lag pairs are not more than the
    regions, and when runs is not given and X is longer than one reference run (the recipe's frames_min), since lag
    pairs would then cross the joins of joined runs. The paper's own input, 2,400 frames x 360 regions (two HCP runs
    joined), gets no such warning.

    'notes' in the output lists, in short strings, how the input differs from the reference data (HCP resting state,
    MMP-360, TR 0.72 s), and is empty when it does not: a region count other than 360, runs shorter than frames_min.
    One warning says so when the list is not empty.

    seed: sets the FASK subsamples. Give each person their own (for example from their ID), or every person with the
    same scan length gets the same draws and the subsampling noise is shared across the group. workers > 1 runs the
    FASK subsamples in that many new processes (see iec.fask_frequencies: on macOS and Windows the calling script
    needs an if __name__ == "__main__": guard).

    backend: FASK's adjacency search. 'auto' (the default) runs the compiled search where numba is installed and
    passes the exactness probe, otherwise the numpy reference. 'python' runs the reference and 'numba' the compiled
    search (see "from iec.fask import adjacency_search")."""
    fask_backend = _backend(backend)  # refuse before the fit
    r = recipe(recipe_name)
    if n_sub:
        r['n_sub'] = n_sub
    refuse_transposed(X)
    X = check_series(X, runs)
    n, m = X.shape[1], int(np.ceil(len(X) / 2))
    if m <= n:
        raise ValueError(f'FASK subsamples of {m} frames for {n} regions: each subsample holds half the frames and '
                         'needs more frames than regions. Use more runs, or a map with fewer regions (the coarsest '
                         'shipped map is Schaefer 200)')
    frames_min, n_valid = r['reference']['frames_min'], r['reference']['regions']
    if runs is None and len(X) > frames_min and X.shape != PAPER_SHAPE:
        warnings.warn(f'X has {len(X)} frames and runs is not given, so X is treated as one run. If it joins several '
                      'runs, lag pairs cross the joins, so pass their lengths as runs=[...]', stacklevel=2)
    spans = run_edges(runs, len(X))
    Xf = zscore(X) if runs is None else np.vstack([zscore(X[a:b]) for a, b in spans])  # FASK's input
    Xv = np.vstack([X[a:b] - X[a:b].mean(0) for a, b in spans])                       # the VAR's input
    N = len(_design(Xv, runs)[0])
    if N <= n:
        warnings.warn(f'{N} lag pairs for {n} regions: too few for the VAR to be well determined. More runs or people '
                      'help, and the coarsest shipped map is Schaefer 200', stacklevel=2)
    M1, R, ridge_used = _fit_var(Xv, ridge=r['var_ridge'], runs=runs, return_ridge=True)
    f = _fask_frequencies(Xf, n_sub=r['n_sub'], seed=seed, workers=workers, backend=fask_backend)['orient']
    f = np.where(f < r['fask_threshold'], 0.0, f)
    flags = []
    if n != n_valid:
        flags.append(f"{n} regions, not MMP-360's {n_valid}")
    short = [int(b - a) for a, b in spans if b - a < frames_min]
    if short:
        flags.append(f'runs of {", ".join(map(str, short))} frames, under the {frames_min}-frame reference runs at '
                     f"TR {r['reference']['tr']:g} s (check_input compares at your TR)")
    if flags:
        _outside_warning(flags, n, 'iec_person')
    return {'iec': combine([M1, f], r['w'], r['G']), 'var': M1, 'fask': f, 'residual_shape': residual_shape(R),
            'var_ridge': ridge_used, 'recipe': recipe_name, 'G': r['G'], 'w': r['w'], 'seed': seed,
            'n_sub': r['n_sub'], 'n_frames': len(X), 'notes': flags, 'fask_backend': fask_backend,
            'fask_density': fask_density(f)}
