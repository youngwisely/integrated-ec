"""Input checks and recorded settings of iec_person, iec_group, fit_var, fask_frequencies and the CIFTI loaders."""
import os
import tempfile
import warnings

import importlib

import numpy as np

from iec.estimate import combine, group_components, iec_group, iec_person, scale
from iec.fask import fask_frequencies
from iec.var import fit_var

fask_mod = importlib.import_module('iec.fask')


def _raises(exc, f, *words):
    try:
        f()
    except exc as e:
        msg = str(e)
        assert all(w in msg for w in words), msg
        return
    raise AssertionError(f'{exc.__name__} not raised')


def _warns(f, word):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = f()
    assert any(word in str(x.message) for x in w), [str(x.message) for x in w]
    return out


def _X(T=300, n=8, seed=0):
    return np.random.default_rng(seed).exponential(1.0, (T, n))


def test_constant_and_nonfinite_regions_are_named():
    X = _X()
    X[:, 5] = 0
    for f in (lambda: iec_person(X, n_sub=2), lambda: fit_var(X), lambda: fask_frequencies(X, n_sub=2)):
        _raises(ValueError, f, '[5]', 'constant')
    X = _X()
    X[3, 2], X[7, 6] = np.nan, np.inf
    for f in (lambda: iec_person(X, n_sub=2), lambda: fit_var(X), lambda: fask_frequencies(X, n_sub=2)):
        _raises(ValueError, f, '[2, 6]', 'NaN or inf')


def test_region_constant_in_one_run_is_named_when_runs_are_given():
    X = _X()
    X[:150, 4] = 1.0
    _raises(ValueError, lambda: iec_person(X, n_sub=2, runs=[150, 150]), '[4]', 'one run')


def test_shape_and_sparse_input():
    import scipy.sparse as sp
    _raises(ValueError, lambda: iec_person(np.ones(10)), '2-D')
    _raises(TypeError, lambda: iec_person(sp.csr_matrix(_X())), 'toarray')
    _raises(TypeError, lambda: fit_var(sp.csr_matrix(_X())), 'toarray')


def test_transposed_input_is_refused_and_short_input_warns():
    _raises(ValueError, lambda: iec_person(_X(T=60, n=100), n_sub=2), 'transposed', 'regions x time')
    _raises(ValueError, lambda: fit_var(_X(T=60, n=100)), 'transposed', '.T')
    _raises(ValueError, lambda: iec_person(_X(T=150, n=100), n_sub=2), 'FASK subsamples', 'Schaefer 200')


def test_iec_group_rejects_malformed_input():
    e = np.eye(3)
    _raises(ValueError, lambda: iec_group([e] * 5, [e] * 3), 'got 5 and 3')
    _raises(ValueError, lambda: iec_group([], []), 'got 0 and 0')
    _raises(ValueError, lambda: iec_group([e, np.eye(4)], [e, e]), "person 1's var")
    _raises(ValueError, lambda: group_components([{'var': e}], [e]), "out['var']")
    bad = e.copy()
    bad[0, 1] = np.nan
    _raises(ValueError, lambda: iec_group([e, bad], [e, e]), "person 1's var", 'NaN')


def test_scale_refuses_nonfinite_components():
    A = np.random.default_rng(0).standard_normal((5, 5))
    A[0, 1] = np.nan
    _raises(ValueError, lambda: scale(A), 'NaN or inf')
    _raises(ValueError, lambda: combine([np.eye(5), A], (0.3, 0.7), 7.0), 'FASK')


def test_broken_worker_pool_says_how_to_fix_it():
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, *a):
            raise BrokenProcessPool('a child process terminated abruptly')

    import sys
    main = sys.modules['__main__']
    before = {k: main.__dict__[k] for k in ('__file__', '__spec__') if k in main.__dict__}
    real = fask_mod.ProcessPoolExecutor
    fask_mod.ProcessPoolExecutor = Broken
    try:
        _raises(RuntimeError, lambda: fask_frequencies(_X(), n_sub=2, workers=2), 'stopped', 'workers=1')
    finally:
        fask_mod.ProcessPoolExecutor = real
    after = {k: main.__dict__[k] for k in ('__file__', '__spec__') if k in main.__dict__}
    assert after.keys() == before.keys() and all(after[k] is before[k] for k in before)   # the script is put back


def test_loaders_refuse_nifti_and_swapped_arguments():
    try:
        import nibabel as nib
    except ImportError:
        print('skip: nibabel not installed')
        return
    from iec.prepare import load_dlabel, load_dtseries
    from test_prepare import _cifti_pair
    with tempfile.TemporaryDirectory() as tmp:
        v = os.path.join(tmp, 'v.nii.gz')
        nib.Nifti1Image(np.zeros((2, 2, 2, 3), 'f4'), np.eye(4)).to_filename(v)
        _raises(ValueError, lambda: load_dtseries(v), 'not a CIFTI', 'parcellate the data yourself')
        dl, dt = _cifti_pair(tmp)
        _raises(ValueError, lambda: load_dtseries(dl), 'not a CIFTI dtseries')
        _raises(ValueError, lambda: load_dlabel(dt), 'not a CIFTI dlabel')


def test_parcel_hemispheres_from_the_brain_structure():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    from iec.prepare import parcel_hemispheres
    from test_prepare import _cifti_pair
    with tempfile.TemporaryDirectory() as tmp:
        dl, _ = _cifti_pair(tmp)
        keys, hemi = parcel_hemispheres(dl)
    assert keys.tolist() == [1, 2, 3, 4] and hemi.tolist() == ['L', 'L', 'R', 'R']


def test_parcel_series_warns_about_nonfinite_grayordinates():
    from iec.prepare import parcel_series
    X = np.random.default_rng(1).standard_normal((40, 6))
    X[5, 4] = np.nan
    P, keys = _warns(lambda: parcel_series(X, [1, 1, 2, 2, 3, 3]), 'parcels [3]')
    assert np.isnan(P[:, 2]).all() and np.isfinite(P[:, :2]).all()


def test_output_records_seed_n_sub_and_frames():
    out = iec_person(_X(), n_sub=3, seed=7)
    assert out['seed'] == 7 and out['n_sub'] == 3 and out['n_frames'] == 300


def test_runs_are_demeaned_one_by_one():
    rng = np.random.default_rng(3)
    X = rng.exponential(1.0, (400, 6))
    Y = np.vstack([X[:200], X[200:] + 1.0])  # run 2 shifted only
    a = iec_person(X, n_sub=3, runs=[200, 200])
    b = iec_person(Y, n_sub=3, runs=[200, 200])
    assert np.allclose(a['var'], b['var']) and np.allclose(a['iec'], b['iec'])


def test_iec_group_takes_person_dicts():
    outs = [iec_person(_X(seed=s), n_sub=3, seed=s) for s in range(3)]
    vs, fs = [o['var'] for o in outs], [o['fask'] for o in outs]
    assert np.allclose(iec_group(outs)['iec'], iec_group(vs, fs)['iec'])
    shared = [iec_person(_X(seed=s), n_sub=3) for s in range(2)]
    _warns(lambda: iec_group(shared), 'share seed 0')
