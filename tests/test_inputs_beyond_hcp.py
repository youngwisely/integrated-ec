"""Inputs from outside HCP and MMP-360: transposed series refused, runs= asked for, results that list how the input
differs from the defaults, and the TR read from the CIFTI header."""
import os
import tempfile
import warnings

import numpy as np

import iec.estimate as E
from iec.estimate import iec_group, iec_person


def _raises(exc, f, *words):
    try:
        f()
    except exc as e:
        msg = str(e)
        assert all(w in msg for w in words), msg
        return
    raise AssertionError(f'{exc.__name__} not raised')


def _messages(f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = f()
    return out, [str(x.message) for x in w]


def _X(T=300, n=8, seed=0):
    return np.random.default_rng(seed).exponential(1.0, (T, n))


def _planted(T, n):
    """Plant fast fits so that long inputs run in no time."""
    rng = np.random.default_rng(0)
    saved = E._fit_var, E._fask_frequencies
    E._fit_var = lambda Z, **kw: (np.zeros((n, n)), rng.standard_normal((T - 1, n)), {'alpha': kw.get('ridge')
                                                                                      if not isinstance(kw.get('ridge'), str) else 0.42})
    E._fask_frequencies = lambda Z, **kw: {'orient': np.zeros((n, n))}
    return saved


def _cifti(folder, step, exponent, unit='SECOND'):
    import nibabel as nib
    from nibabel import cifti2
    left = cifti2.BrainModelAxis.from_surface(np.arange(4), 10, 'CortexLeft')
    lab = np.array([1, 1, 2, 2], np.float32)
    table = cifti2.LabelAxis(['labels'], {k: (f'parcel{k}', (1.0, 1.0, 1.0, 1.0)) for k in range(3)})
    dl, dt = os.path.join(folder, 'a.dlabel.nii'), os.path.join(folder, 'r.dtseries.nii')
    nib.save(nib.Cifti2Image(lab[None, :], header=(table, left)), dl)
    hdr = cifti2.Cifti2Header.from_axes((cifti2.SeriesAxis(0, 1.0, 20), left))
    mim = hdr.matrix.get_index_map(0)
    mim.series_step, mim.series_exponent, mim.series_unit = step, exponent, unit
    X = np.random.default_rng(0).standard_normal((20, 4)).astype(np.float32)
    nib.save(nib.Cifti2Image(X, header=hdr), dt)
    return dl, dt


def test_series_tr_reads_the_header():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    from iec.prepare import parcellate_run, series_tr
    with tempfile.TemporaryDirectory() as tmp:
        dl, dt = _cifti(tmp, 0.72, 0)
        assert abs(series_tr(dt) - 0.72) < 1e-9
        P, keys, names = parcellate_run(dt, dl)
        P2, keys2, names2, tr = parcellate_run(dt, dl, return_tr=True)
        assert np.array_equal(P, P2) and list(keys2) == [1, 2] and names2 == names and abs(tr - 0.72) < 1e-9
        _raises(ValueError, lambda: series_tr(dl), 'dtseries')
    with tempfile.TemporaryDirectory() as tmp:
        _, dt = _cifti(tmp, 720, -3)   # milliseconds
        assert abs(series_tr(dt) - 0.72) < 1e-9
    with tempfile.TemporaryDirectory() as tmp:
        _, dt = _cifti(tmp, 0.5, 0, unit='HERTZ')
        _raises(ValueError, lambda: series_tr(dt), 'HERTZ', 'by hand')


def test_the_papers_own_call_does_not_ask_for_runs():
    T, n = E.PAPER_SHAPE                    # HCP REST1 LR and RL joined on purpose, the paper's preset by default
    saved = _planted(T, n)
    try:
        X = np.random.default_rng(2).standard_normal((T, n))
        _, msgs = _messages(lambda: iec_person(X))
        assert not any('cross the joins' in m for m in msgs), msgs
    finally:
        E._fit_var, E._fask_frequencies = saved


def test_a_transposed_series_is_refused():
    X = _X(T=6, n=8)
    _raises(ValueError, lambda: iec_person(X, n_sub=2), 'transposed', 'regions x time', '.T', 'cannot be estimated')
    # as many frames as regions is not refused here
    out, _ = _messages(lambda: iec_person(_X(T=40, n=8), n_sub=2))
    assert out['iec'].shape == (8, 8)


def test_a_long_series_without_runs_warns():
    T, n = 2400, 8
    saved = _planted(T, n)
    try:
        X = np.random.default_rng(1).standard_normal((T, n))
        _, msgs = _messages(lambda: iec_person(X))
        assert any('runs=' in m and 'cross the joins' in m for m in msgs), msgs
        _, msgs = _messages(lambda: iec_person(X, runs=[1200, 1200]))
        assert not any('cross the joins' in m for m in msgs), msgs
    finally:
        E._fit_var, E._fask_frequencies = saved
    _, msgs = _messages(lambda: iec_person(_X(T=1200), n_sub=2))  # one run: quiet
    assert not any('cross the joins' in m for m in msgs), msgs


def test_notes_name_regions_and_runs():
    for n, shipped in ((8, False), (200, True)):
        T = 1200 if n == 8 else 450
        saved = _planted(T, n)
        try:
            X = np.random.default_rng(2).standard_normal((T, n))
            out, msgs = _messages(lambda: iec_person(X))
        finally:
            E._fit_var, E._fask_frequencies = saved
        flags = out['notes']
        assert flags[0].startswith(f'{n} regions'), flags
        assert any('under the 1200' in f for f in flags) == (T < 1200), flags
        hits = [m for m in msgs if 'differs from the reference data' in m]
        assert len(hits) == 1 and 'check_input' in hits[0], msgs
        assert ('read the group hierarchy' in hits[0]) == shipped, hits


def test_the_reference_shape_gives_no_notes():
    T, n = 1200, 360
    saved = _planted(T, n)
    try:
        X = np.random.default_rng(3).standard_normal((T, n))
        out, msgs = _messages(lambda: iec_person(X))
        g, gmsgs = _messages(lambda: iec_group([out, dict(out, seed=1)]))
    finally:
        E._fit_var, E._fask_frequencies = saved
    assert out['notes'] == [] and not any('reference data' in m for m in msgs), msgs
    assert g['notes'] == [] and not any('reference data' in m for m in gmsgs), gmsgs


def test_the_group_carries_the_notes():
    a = iec_person(_X(seed=0), n_sub=2, seed=0)
    b = iec_person(_X(seed=1), n_sub=2, seed=1)
    g, msgs = _messages(lambda: iec_group([a, b]))
    assert g['notes'] == a['notes'], g['notes']
    assert len([m for m in msgs if 'differs from the reference data' in m]) == 1, msgs
    g, _ = _messages(lambda: iec_group([a['var'], b['var']], [a['fask'], b['fask']]))
    assert g['notes'] == ["8 regions, not MMP-360's 360"], g['notes']


def test_a_short_run_note_names_its_tr():
    out, _ = _messages(lambda: iec_person(_X(T=300, n=8), n_sub=2))
    assert any('at TR 0.72 s' in f for f in out['notes']), out['notes']
