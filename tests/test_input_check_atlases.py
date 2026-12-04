"""check_input on the shipped atlases and at TRs between the measured ones: the state check uses the map of the same
atlas, the ranges that move with the TR are not compared off a measured TR, an f99_hz top at Nyquist is no bound, the
shipped atlases are not flagged, and split=True separates preprocessing flags from other differences."""
import numpy as np

import iec
from iec.weights import _at_nyquist, check_input


def _ar1(seed, T=2400, n=360, a=0.55, shared=0.5):
    rng = np.random.default_rng(seed)
    e, x = rng.standard_normal((T, n + 1)), np.zeros((T, n + 1))
    for t in range(1, T):
        x[t] = a * x[t - 1] + e[t]
    return x[:, :n] + shared * x[:, n:]


def _lowpass(X, tr, cut=0.08):
    F = np.fft.rfft(X - X.mean(0), axis=0)
    F[np.fft.rfftfreq(len(X), d=tr) > cut] = 0
    return np.fft.irfft(F, n=len(X), axis=0)


def _state_note(out):
    return [n for n in out['notes'] if n.startswith('state ')][0]


def test_levels_are_read_against_the_map_of_their_atlas():
    X = _ar1(1, T=600, n=40)
    for atlas in ('schaefer200', 'schaefer400', 'gordon333'):
        h = iec.datasets.fetch_hierarchy(atlas)
        assert h['meta']['default_column'] == 'level' and h['meta']['level_source'] == 'rebuild', atlas
        ref = h['level']  # NaN where a region has no level (gordon333): left out of the comparison
        out = check_input(X, 0.72, [600], levels=ref)
        assert out['state']['map'] == atlas and np.isclose(out['state']['levels_vs_rest_map'], 1.0), atlas
        assert f"fetch_hierarchy({atlas!r})" in _state_note(out)
    out = check_input(X, 0.72, [600], levels=np.arange(100.0))
    assert out['state']['levels_vs_rest_map'] is None and out['state']['map'] is None
    assert 'no shipped map has that many regions' in _state_note(out)
    out = check_input(_ar1(2, T=600, n=200), 1.44, [600], atlas='schaefer200')  # no levels: the note names the map
    assert "fetch_hierarchy('schaefer200')" in _state_note(out)
    out = check_input(_ar1(2, T=600, n=200), 0.72, [600], atlas='schaefer200')  # nor any note at the base TR
    assert not any(n.startswith('state ') for n in out['notes']), out['notes']


def test_off_a_measured_tr_the_tr_dependent_ranges_are_not_compared():
    X = _ar1(3, T=600)
    V = 0.01 * np.random.default_rng(3).standard_normal((360, 360))
    V[0, 1] = 1.0  # max / q99 far above every reference range
    for tr, nearest in ((2.0, '2.16'), (1.0, '0.72')):
        out = check_input(X, tr, [300, 300], var=V)
        assert not any(f.startswith(('var_max_over_q99', 'runs')) for f in out['flags']), (tr, out['flags'])
        note = [n for n in out['notes'] if 'not comparable' in n]
        assert len(note) == 1, out['notes']
        for word in ('var_max_over_q99', 'frames_min', f'nearest {nearest} s', f'300 frames ({300 * tr:.0f} s)',
                     '1200 frames (864 s)'):
            assert word in note[0], (tr, word, note[0])
    at_block = check_input(X, 2.16, [300, 300], var=V)  # a measured TR still compares, run length in seconds
    assert any(f.startswith('var_max_over_q99') for f in at_block['flags'])
    assert any(f.startswith('runs of 300 frames (648 s)') and '400 frames (864 s)' in f for f in at_block['flags'])


def test_an_f99_top_at_nyquist_is_no_bound_and_low_pass_is_still_caught():
    v = iec.recipe('hcp_rest_mmp360')['reference']
    assert _at_nyquist(v['by_tr'][2.16]['range']['f99_hz'][1], 2.16)
    assert not _at_nyquist(v['range']['f99_hz'][1], 0.72)  # the HCP path keeps its bound
    hi = v['by_tr'][2.16]['range']['f99_hz'][1]
    X = _ar1(4, T=800, n=100, a=0.0)  # white noise: f99_hz near 0.99 of Nyquist, above the 2.16 s block's top
    out = check_input(X, 2.16, [400, 400])
    assert out['diagnostics']['f99_hz'] > hi
    assert not any(f.startswith('f99_hz') for f in out['flags']), out['flags']
    low = check_input(_lowpass(X, 2.16), 2.16, [800])
    assert any(f.startswith('f99_hz') and 'band-passed' in f for f in low['flags']), low['flags']


def test_the_shipped_atlases_are_a_note_and_other_counts_a_flag():
    X = _ar1(5, T=1200, n=200)
    named = check_input(X, 0.72, [1200], atlas='schaefer200', split=True)
    assert not any('regions' in f for f in named['differs'])
    assert any('schaefer200' in n for n in named['notes'])
    plain = check_input(X, 0.72, [1200], split=True)
    assert any("pass atlas='schaefer200'" in f for f in plain['differs']), plain['differs']
    wrong = check_input(X, 0.72, [1200], atlas='schaefer400')['flags']
    assert any('200 regions, but the shipped schaefer400 map has 400' in f for f in wrong)
    other = check_input(_ar1(6, T=1200, n=150), 0.72, [1200])['flags']
    assert any(f.startswith('150 regions') and 'no shipped map' in f and 'fix V1 at 0' in f and 'zero=' in f for f in other)
    for bad in ('nowhere', ['schaefer200']):  # never raises
        flags = check_input(X, 0.72, [1200], atlas=bad)['flags']
        assert any('is not a shipped map' in f for f in flags), bad
    assert not any('regions' in f for f in check_input(_ar1(7), 0.72, [1200, 1200], atlas='mmp360')['flags'])


def test_split_separates_preprocessing_from_other_differences():
    X = 0.26 * _ar1(8, T=1200)  # on the scale iec.parcel_series gives (parcel SDs below 1)
    V = 0.01 * np.random.default_rng(8).standard_normal((360, 360))
    V[0, 1] = 1.0
    clean = check_input(X, 0.72, [600, 600], var=V, split=True)
    assert clean['preprocessing'] == [] and 'flags' not in clean
    assert [f.split()[0] for f in clean['differs']] == ['runs', 'var_max_over_q99']
    gsr = X - X.mean(1, keepdims=True) @ np.ones((1, 360))
    bad = _lowpass(gsr, 0.72)
    out = check_input(bad, 0.72, [600, 600], var=V, split=True)
    assert any(f.startswith('global_signal_share') for f in out['preprocessing'])
    assert any('band-passed' in f for f in out['preprocessing'])
    assert not any('band-passed' in f for f in out['differs'])
    assert any(f.startswith('var_max_over_q99') for f in out['differs'])
    flat = check_input(bad, 0.72, [600, 600], var=V)['flags']
    assert flat == out['preprocessing'] + out['differs']  # preprocessing first
    joined = check_input(X, 0.72, [600, 500], split=True)  # runs that do not add up are a violation
    assert any('could not be computed' in f for f in joined['preprocessing'])
    short = check_input(_ar1(9, T=200, n=200), 0.72, [200], split=True)
    assert any('lag pairs' in f for f in short['preprocessing'])
