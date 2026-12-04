"""check_input's notes: f99 near a measured TR compared as a fraction of Nyquist, the TR and
state note (sampling noise, the upper bound, no claim between measured TRs, the rebuild ceiling), a region constant
within one run, names= on the levels path, the readout wording, the check for series z-scored per region, and the
ranges of the VAR and its residuals."""
import copy

import numpy as np

import iec
from iec.estimate import RECIPES
from iec.weights import check_input

NAME = 'hcp_rest_mmp360'


def _without_tr_alone(fn):
    saved = copy.deepcopy(RECIPES[NAME])
    try:
        for blk in RECIPES[NAME]['reference']['by_tr'].values():
            blk.pop('hierarchy_vs_base', None)
        return fn()
    finally:
        RECIPES[NAME].clear()
        RECIPES[NAME].update(saved)


def _ar1(seed, T=2400, n=360, a=0.51, shared=0.5):
    rng = np.random.default_rng(seed)
    e, x = rng.standard_normal((T, n + 1)), np.zeros((T, n + 1))
    for t in range(1, T):
        x[t] = a * x[t - 1] + e[t]
    return x[:, :n] + shared * x[:, n:]


def _lowpass(X, tr, frac=0.6):
    """Every frequency above frac of the Nyquist frequency removed, per run of 1200 frames."""
    out = []
    for a in range(0, len(X), 1200):
        seg = X[a:a + 1200] - X[a:a + 1200].mean(0)
        F = np.fft.rfft(seg, axis=0)
        F[np.fft.rfftfreq(len(seg), d=tr) > frac * 0.5 / tr] = 0
        out.append(np.fft.irfft(F, n=len(seg), axis=0))
    return np.vstack(out)


def _state_note(out):
    notes = [n for n in out['notes'] if n.startswith('state ')]
    assert len(notes) == 1, out['notes']
    return notes[0]


# 1. f99 inside a matched TR block -----------------------------------------------------------------------------------

def test_f99_near_a_measured_tr_is_compared_as_a_fraction_of_nyquist():
    X = 0.27 * _ar1(1)  # on the scale iec.parcel_series gives (parcel SDs below 1)
    runs = [1200, 1200]
    for exact, near in ((0.72, 0.75), (1.44, 1.48), (2.16, 2.2)):
        at = check_input(X, exact, runs)
        assert at['flags'] == [], (exact, at['flags'])
        out = check_input(X, near, runs)
        assert out['flags'] == [], (near, out['flags'])  # the same series 0.03-0.04 s off the block is not filtered
        assert np.isclose(out['diagnostics']['f99_frac'], at['diagnostics']['f99_frac'])
        low = check_input(_lowpass(X, near), near, runs)
        hit = [f for f in low['flags'] if f.startswith('f99_hz')]
        assert len(hit) == 1 and 'band-passed' in hit[0] and 'of the Nyquist frequency' in hit[0], low['flags']
        assert f'measured at {exact:g} s' in hit[0], hit[0]
        split = check_input(_lowpass(X, near), near, runs, split=True)
        assert any(f.startswith('f99_hz') for f in split['preprocessing'])


# 2. the TR and state note -------------------------------------------------------------------------------------------

def _levels():
    ref = iec.datasets.fetch_hierarchy('mmp360')['level_published']
    return ref, ref + np.random.default_rng(0).normal(0, 3.0, ref.size)


def test_the_note_names_sampling_noise_and_the_bootstrap_over_people():
    X = _ar1(2, T=600, n=360)
    _, noisy = _levels()
    for tr, state in ((0.72, 'rest'), (2.16, 'rest'), (2.16, 'task'), (1.0, 'task')):
        note = _state_note(check_input(X, tr, [600], levels=noisy, state=state))
        assert 'sampling noise' in note and 'fewer people and shorter scans' in note, note
        assert 'weight_sensitivity(people=...)' in note, note


def test_the_share_left_for_state_is_an_upper_bound():
    X = _ar1(2, T=600, n=360)
    _, noisy = _levels()
    out = check_input(X, 2.16, [600], levels=noisy, state='task')
    share = out['state']['tr_share_of_drop']
    rho = out['state']['levels_vs_rest_map']
    assert np.isclose(share, (1 - 0.89) / (1 - rho))
    note = _state_note(out)
    assert f'at most {1 - share:.0%} is left for state' in note and 'upper bound' in note, note
    assert 'upper bound' in check_input.__doc__


def test_between_measured_trs_no_measurement_is_claimed():
    X = _ar1(2, T=600, n=360)
    _, noisy = _levels()
    for tr, lo, hi in ((1.0, 0.72, 1.44), (1.6, 1.44, 2.16), (2.5, 2.16, 2.88)):
        out = check_input(X, tr, [600], levels=noisy, state='task')
        note = _state_note(out)
        assert f'no measurement at {tr:g} s' in note and f'{lo:g} s and {hi:g} s' in note, note
        assert 'agreement is 1' not in note
        assert out['state']['tr_alone'] == {'tr': None, 'spearman': None, 'outside_measured': False,
                                            'between': [lo, hi]}
        assert out['state']['tr_share_of_drop'] is None and 'cannot be split' in note
        rest = _state_note(check_input(X, tr, [600], levels=noisy))
        assert 'no measurement' in rest and 'against the TR-alone number' not in rest, rest
    for tr in (1.44 + 0.04, 2.16 - 0.04):  # within 0.05 s of a block: that block's number
        out = check_input(X, tr, [600], levels=noisy)
        assert out['state']['tr_alone']['spearman'] in (0.93, 0.89) and out['state']['tr_alone']['between'] is None
    out = check_input(X, 3.5, [600], levels=noisy)  # outside the measured range: the nearest, tagged
    assert out['state']['tr_alone']['outside_measured'] and 'outside the TRs measured' in _state_note(out)


def test_tr_alone_numbers_say_they_compare_rebuild_with_rebuild():
    X = _ar1(2, T=600, n=360)
    note = _state_note(check_input(X, 2.16, [600]))
    assert 'Spearman 0.89' in note and 'rebuild with rebuild' in note, note
    assert 'rebuild with rebuild' in check_input.__doc__ or 'rebuilt at' in check_input.__doc__


def test_a_measured_tr_without_a_tr_alone_number_claims_none():
    assert {t: b['hierarchy_vs_base'] for t, b in iec.recipe(NAME)['reference']['by_tr'].items()} == \
        {1.44: 0.93, 2.16: 0.89, 2.88: 0.87}
    X = _ar1(2, T=600, n=360)
    _, noisy = _levels()

    def run():
        for tr in (1.44, 2.16, 2.88):
            rest = _state_note(check_input(X, tr, [600], levels=noisy))
            assert 'no measurement' in rest and 'with care' in rest and 'against the TR-alone number' not in rest, rest
            out = check_input(X, tr, [600], levels=noisy, state='task')
            assert out['state']['tr_share_of_drop'] is None and 'cannot be split' in _state_note(out)
    _without_tr_alone(run)


def test_the_rebuild_ceiling_is_reported_when_the_map_records_it():
    X = _ar1(2, T=600, n=360)
    ref, noisy = _levels()
    out = check_input(X, 2.16, [600], levels=noisy)
    # the shipped mmp360 map records its rebuild's agreement with the published map, both read with V1 at 0
    rec = iec.datasets.fetch_hierarchy('mmp360')['meta']['rebuild_vs_published']
    assert isinstance(rec, dict) and np.isclose(rec['spearman'], 0.9652, atol=1e-4) and set(rec) == {'spearman', 'readout'}
    assert out['state']['rebuild_vs_published'] == rec['spearman']
    assert ("HCP's own rebuild agrees with the shipped mmp360 map at Spearman 0.97, the most to expect"
            in _state_note(out)), _state_note(out)
    real = iec.datasets.fetch_hierarchy

    def with_ceiling(atlas, *a, **k):
        h = dict(real(atlas, *a, **k))
        h['meta'] = dict(h['meta'], rebuild_vs_published=0.93)
        return h
    iec.datasets.fetch_hierarchy = with_ceiling
    try:
        out = check_input(X, 2.16, [600], levels=noisy)
    finally:
        iec.datasets.fetch_hierarchy = real
    assert out['state']['rebuild_vs_published'] == 0.93
    note = _state_note(out)
    assert "HCP's own rebuild agrees with the shipped mmp360 map at Spearman 0.93, the most to expect" in note, note
    # mmp360 keeps its default column (the published map), the other maps theirs
    assert check_input(X, 0.72, [600], levels=ref)['state']['levels_vs_rest_map'] == 1.0
    std = iec.datasets.fetch_hierarchy('schaefer200')['level']
    out = check_input(_ar1(3, T=600, n=200), 0.72, [600], levels=std, atlas='schaefer200')
    assert np.isclose(out['state']['levels_vs_rest_map'], 1.0) and out['state']['map'] == 'schaefer200'
    # the other maps compare with their own rebuild (level), so no ceiling applies, whatever the sidecar records
    for atlas, n in (('schaefer200', 200), ('schaefer400', 400), ('gordon333', 333)):
        h = iec.datasets.fetch_hierarchy(atlas)
        assert h['meta']['default_column'] == 'level' and isinstance(h['meta']['rebuild_vs_published'], dict)
        assert iec.weights._rebuild_agreement(h['meta']) is None
        out = check_input(_ar1(3, T=600, n=n), 2.16, [600], levels=h['level'] + 0.0, atlas=atlas)
        assert out['state']['rebuild_vs_published'] is None and 'the most to expect' not in _state_note(out), atlas
    pub = {'level_source': 'published'}
    assert iec.weights._rebuild_agreement(dict(pub, rebuild_vs_published={'spearman': float('nan')})) is None
    assert iec.weights._rebuild_agreement(dict(pub, rebuild_vs_published={'spearman': 0.9})) == 0.9
    assert iec.weights._rebuild_agreement(dict(pub, rebuild_vs_published=0.9)) == 0.9
    assert iec.weights._rebuild_agreement({'rebuild_vs_published': 0.9}) is None  # no published map: no ceiling
    assert iec.weights._rebuild_agreement({}) is None


# 3. a region constant within one run --------------------------------------------------------------------------------

def test_a_region_constant_within_one_run_is_counted_named_and_left_out_of_the_global_share():
    X = _ar1(4, T=1200, n=50, a=0.3)
    X[:600, 7] = 0.0   # constant in the first run only
    X[600:, 12] = 2.0  # constant in the second run only
    out = check_input(X, 0.72, [600, 600])
    d = out['diagnostics']
    assert d['constant_in_a_run_regions'] == 2 and d['constant_regions'] == 0
    assert np.isfinite(d['global_signal_share']), d  # before, a zero SD within a run blanked it
    keep = np.setdiff1d(np.arange(50), [7, 12])
    assert np.isclose(d['global_signal_share'],
                      iec.weights.diagnostics(X[:, keep], 0.72, [600, 600])['global_signal_share'])
    assert any(n.startswith('2 regions (7, 12) are constant within at least one run') for n in out['notes']), \
        out['notes']
    assert not any('could not be computed' in f for f in out['flags']), out['flags']
    X[:, 20] = 1.0  # constant throughout: the old note, and not counted as within a run
    out = check_input(X, 0.72, [600, 600])
    assert out['diagnostics']['constant_regions'] == 1 and out['diagnostics']['constant_in_a_run_regions'] == 2
    assert any(n.startswith('region 20 is constant') for n in out['notes'])


# 4. names= on the levels path ---------------------------------------------------------------------------------------

def test_names_check_the_order_of_the_levels():
    X = _ar1(5, T=600, n=360)
    h = iec.datasets.fetch_hierarchy('mmp360')
    ref, names = h['level_published'], h['names']
    out = check_input(X, 2.16, [600], levels=ref, names=names)
    assert out['state']['levels_vs_rest_map'] == 1.0
    assert 'taken to be in' not in _state_note(out)
    plain = _state_note(check_input(X, 2.16, [600], levels=ref))
    assert "taken to be in the shipped map's order, MMP-360 right hemisphere first and the others left first" in plain
    swapped = np.r_[180:360, 0:180]  # the hemispheres swapped, levels and names alike
    out = check_input(X, 2.16, [600], levels=ref[swapped], names=list(names[swapped]))
    assert out['state']['levels_vs_rest_map'] is None
    note = _state_note(out)
    assert "names do not match the mmp360 map's" in note.lower() and 'L_V1_ROI' in note and 'R_V1_ROI' in note, note
    out = check_input(X, 2.16, [600], levels=ref, names=names[:100])  # wrong length, never raises
    assert out['state']['levels_vs_rest_map'] is None and '100 against 360' in _state_note(out)
    s = iec.datasets.fetch_hierarchy('schaefer200')
    out = check_input(_ar1(6, T=600, n=200), 0.72, [600], levels=s['level'], names=s['names'],
                      atlas='schaefer200')
    assert np.isclose(out['state']['levels_vs_rest_map'], 1.0)


# 5. readout wording -------------------------------------------------------------------------------------------------

def test_the_readout_wording_says_v1_is_fixed_and_how_to_name_it():
    out = check_input(_ar1(7, T=600, n=150), 0.72, [600])
    flag = [f for f in out['flags'] if f.startswith('150 regions')][0]
    assert 'fix V1 at 0' in flag and 'zero=' in flag and 'atlas=' in flag, flag
    assert 'gauge' not in flag
    doc = check_input.__doc__
    assert 'fix V1' in doc and 'gauge' not in doc


# 6. series z-scored per region --------------------------------------------------------------------------------------

def _zscore_runs(X, runs, ddof=0):
    out, a = [], 0
    for n in runs:
        seg = X[a:a + n]
        out.append((seg - seg.mean(0)) / seg.std(0, ddof=ddof))
        a += n
    return np.vstack(out)


def test_series_z_scored_per_region_get_a_preprocessing_flag():
    X = 0.4 * _ar1(8, T=1200, n=60, a=0.4)  # parcel means of z-scored grayordinates sit below SD 1
    runs = [600, 600]
    out = check_input(X, 0.72, runs, split=True)
    assert not any('z-scored per region' in f for f in out['preprocessing'] + out['differs'])
    for ddof in (0, 1):
        out = check_input(_zscore_runs(X, runs, ddof), 0.72, runs, split=True)
        hit = [f for f in out['preprocessing'] if 'z-scored per region' in f]
        assert len(hit) == 1, out['preprocessing']
        assert 'iec.parcel_series' in hit[0] and "changes the VAR's direction" in hit[0]
        assert out['diagnostics']['series_sd_off_1'] <= iec.weights.ZSCORED_SD_TOL
    # z-scored over the whole session with runs given: each run's SDs drift off 1, but the pooled SDs are 1
    for ddof in (0, 1):
        J = _zscore_runs(X, [1200], ddof)
        out = check_input(J, 0.72, runs, split=True)
        assert len([f for f in out['preprocessing'] if 'z-scored per region' in f]) == 1, out['preprocessing']
        assert out['diagnostics']['series_sd_off_1'] <= iec.weights.ZSCORED_SD_TOL
    Z = _zscore_runs(X, [1200])  # z-scored over the whole series, then one run rescaled: neither reads as SD 1
    Z[:600] *= 1.5
    out = check_input(Z, 0.72, runs, split=True)
    assert not any('z-scored per region' in f for f in out['preprocessing'])

# 7. the construction's own ranges -----------------------------------------------------------------------------------

def _var_with_ratio(ratio, n=360, seed=11):
    """A VAR matrix whose max |off-diagonal| over its 99th percentile is about ratio."""
    V = 0.01 * np.random.default_rng(seed).standard_normal((n, n))
    np.fill_diagonal(V, 0.0)
    V[0, 1] = ratio * iec.estimate.q99(V)
    return V


def test_the_var_and_its_residuals_are_compared_with_the_recipe_ranges():
    X = 0.27 * _ar1(12)
    runs = [1200, 1200]
    ref = RECIPES[NAME]['reference']
    lo, hi = ref['range']['var_max_over_q99']
    flagged = lambda out: [f for f in out['flags'] if f.startswith('var_max_over_q99')]
    assert flagged(check_input(X, 0.72, runs, var=_var_with_ratio(0.5 * (lo + hi)))) == []
    hit = flagged(check_input(X, 0.72, runs, var=_var_with_ratio(1.5 * hi)))
    assert len(hit) == 1 and f'{hi:.3g}' in hit[0], hit
    slo, shi = ref['range']['residual_skew_median']
    skew = lambda sk: {'skew': np.full(360, sk), 'excess_kurtosis': np.zeros(360)}
    on = lambda sk: any(f.startswith('residual_skew_median')
                        for f in check_input(X, 0.72, runs, residuals=skew(sk))['flags'])
    assert not on(0.5 * (slo + shi)) and on(shi + (shi - slo))


def test_iec_person_output_goes_straight_into_check_input():
    X = 0.27 * _ar1(13, T=600, n=40)
    out = iec.iec_person(X, n_sub=3, seed=0)
    chk = check_input(X, 0.72, [600], var=out['var'], residuals=out['residual_shape'])
    assert 'var_max_over_q99' in chk['diagnostics'] and 'residual_skew_median' in chk['diagnostics']
