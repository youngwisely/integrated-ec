"""Estimation guards: FASK on too few rows, input checks at every entry point, the FASK pair scores, the recipe mix,
the shipped maps, and quiet defaults."""
import os
import warnings

import numpy as np

import iec
from iec import datasets
from iec.estimate import combine, iec_person
from iec.fask import adjacency_search, fask, pair_scores
from iec.var import check_series


def _messages(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = f()
    return out, [str(x.message) for x in w]


def _raises(f, *words, kind=ValueError):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            f()
    except kind as e:
        assert all(w in str(e) for w in words), str(e)
    else:
        raise AssertionError(f'no {kind.__name__}')


def _X(T=300, n=8, seed=0):
    return np.random.default_rng(seed).exponential(1.0, (T, n))


def test_check_series_refuses_a_run_shorter_than_two_frames():
    X = _X(100, 5)
    _raises(lambda: check_series(X, runs=[50, 1, 49]), 'run 1 of X', '1 frame', 'at least 2')
    _raises(lambda: iec_person(X, n_sub=2, runs=[99, 1]), 'run 1 of X', '1 frame')
    check_series(X, runs=[50, 1, 49], min_run=1)   # the VAR fit alone takes it: no lag pair, nothing z-scored
    iec.fit_var(X, runs=[50, 1, 49])


def test_fask_and_adjacency_search_check_their_input():
    X = _X(200, 5)
    X[3, 1] = np.inf
    for f in (lambda: fask(X), lambda: adjacency_search(X), lambda: iec.fask(X)):
        _raises(f, 'regions [1]', 'NaN or inf')
    Y = _X(200, 5)
    Y[:, 3] = 1.0
    _raises(lambda: fask(Y), 'regions [3]', 'constant')
    _raises(lambda: adjacency_search(_X(4, 5)), 'transposed')


def test_pair_scores_are_antisymmetric_and_flip_under_negative_correlation():
    rng = np.random.default_rng(2)
    e = rng.exponential(1.0, (3000, 2)) - 1.0
    x = e[:, 0]
    y = 0.7 * x + e[:, 1]                       # x --> y, skewed noise
    lr, sdiff, _, r = pair_scores(np.column_stack([x, y]))
    assert np.allclose(lr, -lr.T, equal_nan=True) and np.allclose(sdiff, sdiff.T, equal_nan=True)
    assert r[0, 1] > 0 and lr[0, 1] > 0           # > 0 means 0 --> 1
    g, _ = fask(np.column_stack([x, y]), alpha=1e-3)
    assert g[1, 0] == 1 and g[0, 1] == 0
    # y' = -0.7 x + e: negatively correlated, still x --> y'
    yn = -0.7 * x + e[:, 1]
    lr_n, _, _, rn = pair_scores(np.column_stack([x, yn]))
    assert rn[0, 1] < 0 and lr_n[0, 1] > 0
    g, _ = fask(np.column_stack([x, yn]), alpha=1e-3)
    assert g[1, 0] == 1 and g[0, 1] == 0


def test_combine_gives_the_recipe_mix_without_a_warning():
    X = _X()
    out, _ = _messages(lambda: iec_person(X, n_sub=2))
    M, msgs = _messages(lambda: combine([out['var'], out['fask']], out['w'], out['G']))
    assert msgs == [], msgs
    assert np.array_equal(M, out['iec'])


def test_every_shipped_map_loads_quietly():
    for atlas in ('mmp360', 'schaefer200', 'schaefer400', 'gordon333'):
        h, msgs = _messages(lambda: datasets.fetch_hierarchy(atlas))
        assert h['meta']['atlas'] == atlas and msgs == [], (atlas, msgs)


def test_an_atlas_that_does_not_ship_is_refused():
    for f in (lambda: datasets.fetch_hierarchy('schaefer1000'),
              lambda: datasets.fetch_centroids('schaefer1000'),
              lambda: datasets.fetch_group_iec('schaefer1000', data_dir=os.devnull, download=False)):
        try:
            f()
        except ValueError as e:
            assert 'available' in str(e) and 'schaefer200' in str(e), str(e)
        else:
            raise AssertionError('an atlas that does not ship was fetched')
    assert 'schaefer1000' not in [m['atlas'] for m in datasets.list_maps()]


def test_fask_subsamples_with_too_few_rows_refuse_and_enough_rows_run():
    for T, n in ((150, 100), (200, 100), (199, 100)):   # half of 200 is 100 rows, as many as regions
        _raises(lambda: iec_person(_X(T, n), n_sub=2), f'{int(np.ceil(T / 2))} frames for {n} regions', 'more runs',
                'Schaefer 200')
    out, msgs = _messages(lambda: iec_person(_X(202, 100), n_sub=2))  # 101 rows per subsample: runs, no refusal
    assert out['fask'].shape == (100, 100)
    assert not any('lag pairs for' in m for m in msgs), msgs


def test_the_paper_settings_are_quiet():
    import iec.estimate as E
    X = _X(T=300, n=8)
    for kw in ({}, {'runs': [150, 150]}):
        _, msgs = _messages(lambda: iec_person(X, n_sub=3, **kw))
        assert not any("the paper's settings" in m for m in msgs), (kw, msgs)
    # on the paper's own input shape the defaults stay quiet, runs joined or kept apart (fits planted for speed)
    T, n = E.PAPER_SHAPE
    rng = np.random.default_rng(0)
    saved = E._fit_var, E._fask_frequencies
    try:
        E._fit_var = lambda Z, **kw: (np.zeros((n, n)), rng.standard_normal((T - 1, n)), {'alpha': 0.42})
        E._fask_frequencies = lambda Z, **kw: {'orient': np.zeros((n, n))}
        _, msgs = _messages(lambda: iec_person(rng.standard_normal((T, n))))
        assert not any("the paper's settings" in m for m in msgs), msgs
        _, msgs = _messages(lambda: iec_person(rng.standard_normal((T, n)), runs=[1200, 1200]))
        assert not any("the paper's settings" in m for m in msgs), msgs
    finally:
        E._fit_var, E._fask_frequencies = saved


def test_unknown_ridge_and_shrinkage_raise_naming_the_choices():
    from iec.var import _fit_var
    X = _X(T=200, n=6)
    ridge, shrink = "ridge is 'paper' or a number", "shrink is one of"
    for name, f in ((ridge, lambda: iec.fit_var(X, ridge='gcv')),
                    (shrink, lambda: iec.fit_var(X, shrink='random_walk')),
                    (ridge, lambda: _fit_var(X, ridge='gcv'))):
        try:
            f()
        except ValueError as e:
            assert str(e).startswith(name), str(e)
        else:
            raise AssertionError(f'{name} ran')
    assert not hasattr(iec, 'choose_ridge')
