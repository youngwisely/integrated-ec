import copy

import numpy as np
from scipy import signal

import iec
from iec.weights import check_input, diagnostics


def _ar1(seed, T=2400, n=60, a=0.3, shared=0.0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((T, n)) + shared * rng.standard_normal((T, 1))
    X = np.empty_like(e)
    X[0] = e[0]
    for t in range(1, T):
        X[t] = a * X[t - 1] + e[t]
    return X


def _bandpass(X, tr, runs, lo=0.01, hi=0.1):
    b, a = signal.butter(2, [lo, hi], btype='band', fs=1.0 / tr)
    return np.concatenate([signal.filtfilt(b, a, seg, axis=0) for seg in np.split(X, np.cumsum(runs)[:-1])])


def test_band_pass_lowers_high_frequency_power_and_raises_lag1():
    runs = [1200, 1200]
    X = _ar1(1)
    raw, bp = diagnostics(X, 0.72, runs), diagnostics(_bandpass(X, 0.72, runs), 0.72, runs)
    assert raw['hf_power_share'] > 0.6 and bp['hf_power_share'] < 0.1
    assert raw['f99_hz'] > 0.6 and bp['f99_hz'] < 0.2
    assert raw['lag1_autocorr'] < 0.5 and bp['lag1_autocorr'] > 0.9


def test_hf_power_share_is_nan_when_nyquist_is_at_or_below_0_1_hz():
    d = diagnostics(_ar1(2, T=200, n=10), 6.0, [200])
    assert np.isnan(d['hf_power_share']) and np.isfinite(d['f99_hz'])


def test_spectra_are_taken_per_run():
    # two runs at very different offsets: a periodogram across the join would put a step's power at low frequencies
    X = _ar1(3, n=20)
    X[1200:] += 50.0
    joined, per_run = diagnostics(X, 0.72, [2400]), diagnostics(X, 0.72, [1200, 1200])
    assert per_run['hf_power_share'] > 0.6 and joined['hf_power_share'] < 0.1
    clean = diagnostics(_ar1(3, n=20), 0.72, [1200, 1200])
    assert np.isclose(per_run['hf_power_share'], clean['hf_power_share'])
    assert np.isclose(per_run['f99_hz'], clean['f99_hz'])
    # the lag-1 autocorrelation too: within runs the step is gone, across the join it reads as slow drift
    assert joined['lag1_autocorr'] > 0.9 and np.isclose(per_run['lag1_autocorr'], clean['lag1_autocorr'])
    one = _ar1(3, n=20)  # a single run keeps the plain correlation of x(t) with x(t-1)
    plain = np.median([np.corrcoef(one[1:, i], one[:-1, i])[0, 1] for i in range(20)])
    assert np.isclose(diagnostics(one, 0.72, [2400])['lag1_autocorr'], plain)


def test_runs_count_by_length_not_length_squared():
    # a run's periodogram is divided by its length, so runs of 1200 and 300 frames read like one 1500-frame run
    X = _ar1(6, T=1500, n=30, a=0.6)
    one, two = diagnostics(X, 0.72, [1500]), diagnostics(X, 0.72, [1200, 300])
    assert abs(one['hf_power_share'] - two['hf_power_share']) < 0.01
    assert abs(one['f99_hz'] - two['f99_hz']) < 0.02


def test_diagnostics_never_raise_on_odd_runs():
    X = _ar1(7, T=300, n=10)
    d = diagnostics(X, 0.72, [1, 299])  # a 1-frame run is skipped
    assert all(np.isfinite(d[k]) for k in ('hf_power_share', 'f99_hz', 'lag1_autocorr'))
    for runs in ([100, 100], [1] * 300):  # runs that do not add up, or no usable run
        d = diagnostics(X, 0.72, runs)
        assert all(np.isnan(d[k]) for k in ('hf_power_share', 'f99_hz', 'lag1_autocorr'))
        check_input(X, 0.72, runs)


def test_filter_note_only_in_the_direction_a_filter_pushes():
    d = diagnostics(_ar1(8, n=360, shared=0.5), 0.72, [1200, 1200])
    saved = copy.deepcopy(iec.estimate.RECIPES['hcp_rest_mmp360'])
    try:
        rng = iec.estimate.RECIPES['hcp_rest_mmp360']['reference']['range'] = {}
        for k in ('hf_power_share', 'f99_hz', 'lag1_autocorr'):
            rng.clear()
            rng[k] = [d[k] + 0.01, d[k] + 0.02]  # value below the range
            below = check_input(_ar1(8, n=360, shared=0.5), 0.72, [1200, 1200])['flags']
            rng[k] = [d[k] - 0.02, d[k] - 0.01]  # value above the range
            above = check_input(_ar1(8, n=360, shared=0.5), 0.72, [1200, 1200])['flags']
            assert len(below) == 1 and len(above) == 1
            filtered, plain = (below, above) if k != 'lag1_autocorr' else (above, below)
            assert 'band-passed' in filtered[0] and 'band-passed' not in plain[0]
    finally:
        iec.estimate.RECIPES['hcp_rest_mmp360'] = saved


def test_check_input_flags_a_band_passed_input_against_a_reference_range():
    runs = [1200, 1200]
    X = np.zeros((2400, 360))
    X[:, :60] = _ar1(4)
    X[:, 60:] = _ar1(5, n=300)
    X += 0.5 * _ar1(9, n=1)  # a shared signal, as in real BOLD
    bp = _bandpass(X, 0.72, runs)
    ref = [diagnostics(_ar1(10 + i, n=360), 0.72, runs) for i in range(3)]
    rng = {k: [float(np.percentile([d[k] for d in ref], x)) for x in (1, 99)] for k in ('hf_power_share', 'f99_hz')}
    for k in rng:  # widen a little around the three reference people
        rng[k] = [rng[k][0] * 0.9, rng[k][1] * 1.1]
    saved = copy.deepcopy(iec.estimate.RECIPES['hcp_rest_mmp360'])
    try:
        assert {'hf_power_share', 'f99_hz', 'lag1_autocorr'} <= set(saved['reference']['range'])
        frozen = check_input(bp, 0.72, runs)['flags']           # the recipe's own HCP range flags it as filtered
        assert any(f.startswith('hf_power_share') and 'band-passed' in f for f in frozen)
        iec.estimate.RECIPES['hcp_rest_mmp360']['reference']['range'] = rng
        assert check_input(X, 0.72, runs)['flags'] == []
        flags = check_input(bp, 0.72, runs)['flags']
        assert any(f.startswith('hf_power_share') for f in flags) and any(f.startswith('f99_hz') for f in flags)
        assert all('band-passed' in f for f in flags)
    finally:
        iec.estimate.RECIPES['hcp_rest_mmp360'] = saved


def _flags(out):
    return ' | '.join(out['flags'])


def test_white_noise_at_other_trs_is_not_called_filtered():
    X = _ar1(11, T=1200, n=100, a=0.0, shared=0.5)
    for tr in (0.8, 1.5, 2.0, 2.5):
        out = check_input(X, tr, [1200])
        assert 'band-passed' not in _flags(out), (tr, out['flags'])
        assert not any(f.startswith(('f99_hz', 'hf_power_share', 'lag1_autocorr')) for f in out['flags'])
        assert any('not comparable' in n for n in out['notes'])
        assert 0.96 < out['diagnostics']['f99_frac'] <= 1.0


def test_band_passed_input_at_another_tr_is_flagged_by_f99_frac():
    X = _ar1(12, T=1200, n=100, a=0.0, shared=0.5)
    out = check_input(_bandpass(X, 2.5, [1200], lo=0.01, hi=0.08), 2.5, [1200])
    assert any(f.startswith('f99_frac') and 'band-passed' in f for f in out['flags']), out['flags']


def test_f99_frac_range_is_the_hcp_f99_range_over_nyquist():
    from iec.weights import F99_FRAC_RANGE
    lo, hi = iec.recipe('hcp_rest_mmp360')['reference']['range']['f99_hz']
    assert np.allclose(F99_FRAC_RANGE, (lo / (0.5 / 0.72), hi / (0.5 / 0.72)))
    assert 0.95 < F99_FRAC_RANGE[0] < F99_FRAC_RANGE[1] < 0.99


def test_filter_note_names_task_responses():
    from iec.weights import _FILTER_NOTE
    assert 'task' in _FILTER_NOTE and 'band-passed' in _FILTER_NOTE


def test_nan_keys_are_reported_as_not_computed_with_the_reason():
    X = _ar1(13, T=1200, n=40, shared=0.5)
    out = check_input(X, 0.72, [600, 500])
    assert not any('outside' in f or 'band-passed' in f for f in out['flags']), out['flags']
    assert any('could not be computed' in f and 'add up to 1100' in f for f in out['flags'])
    Y = X.copy()
    Y[:, 3] = np.nan
    out = check_input(Y, 0.72, [1200])
    assert not any('outside' in f or 'band-passed' in f for f in out['flags']), out['flags']
    assert any('could not be computed' in f and 'regions 3' in f for f in out['flags'])
    Y = X.copy()
    Y[:, 5] = 1.0          # a constant region is named in a note and left out, so the other keys are still computed
    out = check_input(Y, 0.72, [1200])
    assert any(n.startswith('region 5 is constant') for n in out['notes'])
    assert not any('could not be computed' in f for f in out['flags'])


def _gsr(X):
    g = X.mean(1, keepdims=True)
    return X - g @ np.linalg.lstsq(g, X, rcond=None)[0]


def test_global_signal_regression_is_flagged():
    X = _ar1(14, T=1200, n=100, shared=0.5)
    clean = check_input(X, 0.72, [1200])
    assert clean['diagnostics']['global_signal_share'] > 0.1
    assert not any('global' in f for f in clean['flags'])
    out = check_input(_gsr(X), 0.72, [1200])
    assert out['diagnostics']['global_signal_share'] < 0.01
    assert any('global signal regression' in f for f in out['flags'])


def test_runs_not_given_adds_a_note():
    X = _ar1(15, T=2400, n=20, shared=0.5)
    assert any('runs not given' in n for n in check_input(X, 0.72)['notes'])
    assert 'runs not given' not in ' '.join(check_input(X, 0.72, [1200, 1200]).get('notes', []))


def test_short_scans_with_more_regions_than_lag_pairs_are_flagged():
    X = _ar1(16, T=182, n=200, shared=0.5)
    out = check_input(X, 2.5, [182])
    assert any('181 lag pairs' in f and '91 frames' in f and '200 regions' in f for f in out['flags']), out['flags']
    ok = check_input(_ar1(17, T=2400, n=100, shared=0.5), 0.72, [1200, 1200])
    assert not any('lag pairs' in f for f in ok['flags'])


def test_short_runs_at_a_slow_tr_are_not_called_filtered_and_a_band_pass_still_is():
    # 179-frame runs at 2.5 s: unfiltered data sit near f99_frac 0.95, below the HCP range, and the floor
    # at a TR with no measured block passes them; a band-pass at 0.01-0.08 Hz of the same data is still caught
    from iec.weights import F99_FRAC_FLOOR_OTHER_TR, F99_FRAC_RANGE
    X = _ar1(13, T=358, n=100, a=0.7)
    out = check_input(X, 2.5, [179, 179])
    f = out['diagnostics']['f99_frac']
    assert F99_FRAC_FLOOR_OTHER_TR < f < F99_FRAC_RANGE[0], f
    assert not any(x.startswith('f99_frac') for x in out['flags']), out['flags']
    assert any('floor of' in n for n in out['notes'])
    out = check_input(_bandpass(X, 2.5, [179, 179], lo=0.01, hi=0.08), 2.5, [179, 179])
    assert any(x.startswith('f99_frac') and 'band-passed' in x for x in out['flags']), out['flags']


def test_a_constant_region_is_named_and_does_not_blank_the_diagnostics():
    X = _ar1(14, T=1200, n=50, a=0.3, shared=0.5)
    X[:, 7] = 0.0
    out = check_input(X, 0.72, [1200])
    d = out['diagnostics']
    assert d['constant_regions'] == 1 and d['regions'] == 50
    for k in ('lag1_autocorr', 'hf_power_share', 'f99_hz', 'f99_frac', 'global_signal_share'):
        assert np.isfinite(d[k]), k
    assert any(n.startswith('region 7 is constant') for n in out['notes']), out['notes']
    assert not any('could not be computed' in f for f in out['flags'])
    X[:, 9] = 1.0
    assert any(n.startswith('regions 7, 9 are constant') for n in check_input(X, 0.72, [1200])['notes'])
    one = np.zeros((300, 3))
    one[:, 0] = np.random.default_rng(0).standard_normal(300)
    assert np.isnan(diagnostics(one, 0.72)['lag1_autocorr'])   # fewer than two varying regions: no data keys


def test_check_input_takes_only_its_keywords():
    import inspect
    assert tuple(inspect.signature(check_input).parameters) == (
        'X', 'tr', 'runs', 'var', 'fask', 'residuals', 'recipe_name', 'state', 'levels', 'atlas', 'split', 'names')
    X = _ar1(0, T=600, n=20)
    try:
        check_input(X, 0.72, no_such_option=1)
    except TypeError as e:
        assert 'no_such_option' in str(e)
    else:
        raise AssertionError('an unknown keyword should raise TypeError')
