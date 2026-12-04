"""The public input checks that code built on this package can rely on: iec.var's checks on lag moments and masks,
iec.weights.tr_note, iec.var.run_edges and iec.estimate.refuse_transposed."""
import numpy as np

from iec import estimate, var, weights


def _raises(f, *words):
    try:
        f()
    except ValueError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError('ValueError not raised')


def _session(p=4, n=100):
    return np.eye(p), 0.5 * np.eye(p), n


def test_check_moments_returns_floats_and_refuses_bad_input():
    C0, C1, n = var.check_moments(np.eye(3, dtype=int), np.zeros((3, 3), dtype=int), 10)
    assert C0.dtype == float and C1.dtype == float and isinstance(n, float) and n == 10.0
    _raises(lambda: var.check_moments(np.eye(3), np.eye(4), 10), 'same shape')
    _raises(lambda: var.check_moments(np.ones(3), np.ones(3), 10), 'p x p')
    bad = np.eye(3)
    bad[0, 1] = np.nan
    _raises(lambda: var.check_moments(bad, np.eye(3), 10), 'NaN or inf')
    for n in (0, -1, float('nan'), float('inf')):
        _raises(lambda: var.check_moments(np.eye(3), np.eye(3), n), 'positive number of lag pairs')
    _raises(lambda: var.check_moments(np.eye(3), np.eye(4), 10, what='run 7'), 'run 7')
    for n in (None, [1, 2], 'many'):
        _raises(lambda: var.check_moments(np.eye(3), np.eye(3), n), 'positive number of lag pairs')
    _raises(lambda: var.check_moments(1j * np.eye(3), np.eye(3), 10), 'real')


def test_check_sessions_returns_the_checked_list_and_the_region_count():
    out, p = var.check_sessions([[_session()], [_session(), _session()]])
    assert p == 4 and [len(x) for x in out] == [1, 2]
    assert all(isinstance(m, tuple) and len(m) == 3 and isinstance(m[2], float) for x in out for m in x)


def test_check_sessions_names_the_person_and_session_at_fault():
    _raises(lambda: var.check_sessions([]), 'non-empty')
    _raises(lambda: var.check_sessions(np.zeros((2, 2))), 'non-empty')
    for bad in (None, 3):
        _raises(lambda: var.check_sessions(bad), 'non-empty')
    _raises(lambda: var.check_sessions([1]), 'person 0', 'int')
    _raises(lambda: var.check_sessions([[1]]), 'person 0, session 0', 'int')
    _raises(lambda: var.check_sessions([[_session()], []]), 'person 1 has no session')
    _raises(lambda: var.check_sessions([_session()]), 'person 0', 'even for one session')
    _raises(lambda: var.check_sessions([[(np.eye(4), np.eye(4))]]), 'person 0, session 0', 'got 2 items')
    _raises(lambda: var.check_sessions([[_session()], [_session(p=5)]]), 'person 1, session 0', '5 regions')
    bad = np.eye(4)
    bad[1, 1] = np.inf
    _raises(lambda: var.check_sessions([[_session()], [_session(), (bad, np.eye(4), 100)]]), 'person 1, session 1', 'inf')


def test_check_mask_takes_booleans_of_the_right_shape_only():
    m = np.zeros((3, 3), bool)
    assert np.array_equal(var.check_mask(m, 3), m)
    assert var.check_mask(m.tolist(), 3).dtype == bool
    _raises(lambda: var.check_mask(np.zeros((3, 3)), 3), 'boolean', 'float64')
    _raises(lambda: var.check_mask(m, 4), 'moments have 4 regions')


def test_tr_note_says_how_tr_compares_with_the_defaults():
    assert 'not given' in weights.tr_note(None) and '0.72' in weights.tr_note(None)
    assert 'as in the data' in weights.tr_note(0.72) and 'as in the data' in weights.tr_note(0.75)
    note = weights.tr_note(2.0)
    assert 'differs from' in note and '2 s' in note and '0.72' in note
    assert weights.tr_note(0.72) == weights.tr_note(0.72, 'hcp_rest_mmp360')


def test_tr_note_reports_a_bad_tr_instead_of_raising():
    for bad in ('fast', float('nan'), float('inf'), 0, -1.0, [0.72], 10 ** 400):
        assert 'not a positive number' in weights.tr_note(bad), bad


def test_run_edges_gives_the_spans_and_checks_the_lengths():
    assert var.run_edges(None, 10) == [(0, 10)]
    assert var.run_edges([4, 6], 10) == [(0, 4), (4, 10)]
    _raises(lambda: var.run_edges([4, 5], 10), 'runs add up to 9', '10 frames')
    assert var.run_edges([4.0, np.int64(6)], 10) == [(0, 4), (4, 10)]
    assert var.run_edges([0, 10], 10) == [(0, 0), (0, 10)]


def test_run_edges_refuses_what_is_not_a_frame_count():
    for runs in ([-2, 12], [2.5, 7.5], [float('nan'), 10], [float('inf')]):
        _raises(lambda: var.run_edges(runs, 10), 'whole, non-negative')
    for runs in (10, ['a', 'b']):
        _raises(lambda: var.run_edges(runs, 10), 'list of run lengths')


def test_refuse_transposed_refuses_more_columns_than_rows_only():
    estimate.refuse_transposed(np.zeros((5, 5)))
    estimate.refuse_transposed(np.zeros((6, 5)))
    _raises(lambda: estimate.refuse_transposed(np.zeros((5, 6))), 'transposed', 'X.T')
    _raises(lambda: estimate.refuse_transposed(np.zeros((5, 6)), what='Y'), 'Y.T')
