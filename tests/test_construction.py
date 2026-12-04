"""The paper's construction: reference outputs, the VAR's input, the refusals and the output keys."""
import inspect
import os
import warnings

import numpy as np

import iec
from iec.estimate import iec_person
from iec.var import PAPER_ALPHA, fit_var

REF = os.path.join(os.path.dirname(__file__), 'construction_reference.npz')
RUNS = {'one': None, 'runs': [250, 250]}

PERSON_KEYS = {'G', 'fask', 'fask_backend', 'fask_density', 'iec', 'n_frames', 'n_sub', 'notes', 'recipe',
               'residual_shape', 'seed', 'var', 'var_ridge', 'w'}
GROUP_KEYS = {'G', 'fask', 'fask_density', 'iec', 'n_people', 'notes', 'recipe', 'var', 'w'}


def _quiet(f):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return f()


def _raises(f, *words, exc=ValueError):
    try:
        _quiet(f)
    except exc as e:
        assert all(w in str(e) for w in words), str(e)
    else:
        raise AssertionError('no ' + exc.__name__)


def test_fask_repeats_its_reference_outputs():
    g = np.load(REF)
    for tag, runs in RUNS.items():
        out = _quiet(lambda: iec_person(g['X'], n_sub=10, seed=3, runs=runs))
        assert np.array_equal(out['fask'], g[f'default_{tag}_fask']), tag


def test_vars_are_fit_on_each_run_demeaned():
    X = np.load(REF)['X']
    out = _quiet(lambda: iec_person(X, n_sub=2, seed=0))
    assert np.allclose(out['var'], fit_var(X - X.mean(0))[0], rtol=0, atol=1e-12)
    assert abs(out['var_ridge']['alpha'] - 500.0 / 2399.0) < 1e-15 and PAPER_ALPHA == 500.0 / 2399.0
    runs = [250, 250]
    D = np.vstack([X[:250] - X[:250].mean(0), X[250:] - X[250:].mean(0)])
    out = _quiet(lambda: iec_person(X, n_sub=2, seed=0, runs=runs))
    assert np.allclose(out['var'], fit_var(D, runs=runs)[0], rtol=0, atol=1e-12)
    # an offset per run changes nothing, a rescaled run does
    Y = np.vstack([X[:250] + 7.0, X[250:] - 3.0])
    assert np.allclose(_quiet(lambda: iec_person(Y, n_sub=2, seed=0, runs=runs))['var'], out['var'], atol=1e-12)
    Y = np.vstack([X[:250], 2.0 * X[250:]])
    assert not np.allclose(_quiet(lambda: iec_person(Y, n_sub=2, seed=0, runs=runs))['var'], out['var'])


def test_iec_person_refuses_subsamples_with_too_few_frames():
    # each FASK subsample holds half the frames: 30 frames give subsamples of 15 for 20 regions
    X = np.random.default_rng(0).standard_normal((30, 20))
    _raises(lambda: iec_person(X, n_sub=2), 'FASK subsamples of 15 frames for 20 regions', 'Schaefer 200')
    X = np.random.default_rng(0).standard_normal((40, 20))   # subsamples of 20 frames for 20 regions
    _raises(lambda: iec_person(X, n_sub=2), 'FASK subsamples of 20 frames for 20 regions')


def test_iec_person_and_iec_group_take_only_their_keywords():
    assert tuple(inspect.signature(iec_person).parameters) == ('X', 'recipe_name', 'workers', 'seed', 'n_sub', 'runs',
                                                                'backend')
    assert tuple(inspect.signature(iec.iec_group).parameters) == ('vars_', 'fasks', 'recipe_name', 'presence')
    X = np.load(REF)['X']
    one = _quiet(lambda: iec_person(X, n_sub=2))
    for k in ('ridge', 'shrink', 'weights', 'no_such_option'):
        _raises(lambda: iec_person(X, n_sub=2, **{k: None}), k, exc=TypeError)
    for k in ('shrink', 'weights', 'no_such_option'):
        _raises(lambda: iec.iec_group([one, one], **{k: None}), k, exc=TypeError)


def test_output_keys():
    X = np.load(REF)['X']
    one = _quiet(lambda: iec_person(X, n_sub=2))
    assert set(one) == PERSON_KEYS, sorted(set(one) ^ PERSON_KEYS)
    group = _quiet(lambda: iec.iec_group([one, one]))
    assert set(group) == GROUP_KEYS, sorted(set(group) ^ GROUP_KEYS)


def test_golden_example_is_the_paper_construction():
    g = np.load(os.path.join(os.path.dirname(__file__), 'golden_paper_example.npz'))
    X, _ = iec.datasets.load_example()
    out = _quiet(lambda: iec_person(X, n_sub=20, seed=0))
    assert np.array_equal(out['fask'], g['fask'])
    assert np.allclose(out['var'], fit_var(X - X.mean(0))[0], rtol=0, atol=1e-12)
    assert np.allclose(out['var'], g['var'], rtol=0, atol=1e-12)
