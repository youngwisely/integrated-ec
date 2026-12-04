import numpy as np

import iec
from iec.hierarchy import hierarchy_levels
from iec.weights import check_input, mix, weight_sensitivity


def _pair(seed, n=30):
    rng = np.random.default_rng(seed)
    h = np.arange(n, dtype=float)
    V = 0.1 * (h[:, None] - h[None, :]) + 0.05 * rng.standard_normal((n, n))
    F = np.clip(0.5 + 0.03 * (h[:, None] - h[None, :]) + 0.2 * rng.standard_normal((n, n)), 0, 1)
    F[F < 0.1] = 0.0
    np.fill_diagonal(V, 0.0)
    np.fill_diagonal(F, 0.0)
    return V, F


def test_the_construction_matches_its_golden_output():
    import os
    g = np.load(os.path.join(os.path.dirname(__file__), 'golden_paper_example.npz'))
    X, _ = iec.datasets.load_example()
    out = iec.iec_person(X, n_sub=20, seed=0)
    # FASK is a graph search and must match exactly; the VAR solve may differ in the last bits across BLAS builds
    assert np.array_equal(out['fask'], g['fask'])
    assert np.allclose(out['var'], g['var'], rtol=0, atol=1e-12) and np.allclose(out['iec'], g['iec'], rtol=0, atol=1e-12)


def test_levels_do_not_depend_on_overall_scale():
    V, F = _pair(1)
    M = mix(V, F, 0.3)
    assert np.allclose(hierarchy_levels(M, zero=(0, 1)), hierarchy_levels(7.3 * M, zero=(0, 1)))  # rescaled to 0-10


def test_iec_group_is_the_paper_construction():
    pairs = [_pair(s) for s in range(10)]
    vs, fs = [p[0] for p in pairs], [p[1] for p in pairs]
    fs[0] = fs[0].copy()
    fs[0][0, 5] = 0.9  # an edge only one person in ten has: below 10% presence? exactly 10%, so kept
    for f in fs[1:]:
        f[0, 5] = 0.0
    fs[1] = fs[1].copy()
    out = iec.iec_group(vs, fs)
    V = np.mean(vs, 0)
    F = np.mean(fs, 0)
    F[(np.array(fs) > 0).mean(0) < 0.1] = 0.0
    r = iec.recipe('hcp_rest_mmp360')
    ref = r['G'] * (r['w'][0] * V / np.abs(V).max() * 0.1 + r['w'][1] * F / np.abs(F).max() * 0.1)
    assert np.allclose(out['iec'], ref) and out['fask'][0, 5] > 0
    fs[0][0, 5] = 0.0
    fs[0][0, 6] = 0.9
    for f in fs[1:]:
        f[0, 6] = 0.0
    assert iec.iec_group(vs[:9] + [vs[9]] * 2, fs[:9] + [fs[9]] * 2)['fask'][0, 6] == 0.0  # 1 in 11: dropped


def test_sensitivity_curve_ends_and_tolerance():
    V, F = _pair(3)
    pp = [_pair(s) for s in range(4)]
    r = weight_sensitivity(V, F, share=0.3, people=([p[0] for p in pp], [p[1] for p in pp]), n_boot=5, zero=(0,))
    shares = [c['share'] for c in r['curve']]
    assert shares[0] == 0.0 and shares[-1] == 1.0
    lo, hi = r['tolerance_interval']
    assert lo <= 0.3 <= hi
    assert next(c for c in r['curve'] if c['share'] == 0.3)['spearman_to_published'] > 0.999
    assert len(r['rank_range_in_band']) == 30 and set(r['bootstrap_rank_interval']) == {'0.150', '0.300', '0.450'}


def _ar1(seed, phi, T, n):
    rng = np.random.default_rng(seed)
    e, x = rng.standard_normal((T, n)), np.zeros((T, n))
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


def test_input_check_flags():
    X = np.random.default_rng(4).standard_normal((300, 400))
    at_base = check_input(X, tr=0.72, runs=[300], split=True)
    assert [f.split()[0] for f in at_base['differs'][:2]] == ['runs', '400']  # run length, regions
    out = check_input(X, tr=2.0, runs=[300])
    # at 2 s, off every measured TR, the run length is reported in a note, not compared; the TR is not flagged
    assert not any(f.startswith('runs') for f in out['flags']) and any(f.startswith('400') for f in out['flags'])
    assert not any(f.startswith('TR') for f in out['flags'])
    # at TR 2 s the HCP filtering ranges do not apply: white noise is not called filtered, and a note says why
    assert not any('band-passed' in f for f in out['flags'])
    assert not any(f.startswith(('lag1_autocorr', 'f99_hz', 'hf_power_share')) for f in out['flags'])
    assert any('not comparable' in n for n in out['notes'])
    # an AR(1) process at 0.55 with a shared signal sits inside every reference range of the published recipe
    # (scaled to the parcel SDs iec.parcel_series gives)
    ok = check_input(0.27 * (_ar1(5, 0.55, 2400, 360) + 0.5 * _ar1(6, 0.55, 2400, 1)), tr=0.72, runs=[1200, 1200])
    assert ok['flags'] == [], ok['flags']


def test_reference_range_is_read_by_check_input():
    import copy
    rng = np.random.default_rng(7)
    X = rng.standard_normal((2400, 360))
    d = iec.weights.diagnostics(X, 0.72, [1200, 1200])
    saved = copy.deepcopy(iec.estimate.RECIPES['hcp_rest_mmp360'])
    try:
        iec.estimate.RECIPES['hcp_rest_mmp360']['reference']['range'] = {'lag1_autocorr': [0.4, 0.6]}
        flags = check_input(X, 0.72, [1200, 1200])['flags']  # white noise: lag-1 autocorrelation near 0
        assert any('lag1_autocorr' in f for f in flags)
    finally:
        iec.estimate.RECIPES['hcp_rest_mmp360'] = saved


def test_check_input_flags_an_out_of_range_var_ratio():
    rng = np.random.default_rng(9)
    X = rng.standard_normal((2400, 360))
    V = 0.01 * rng.standard_normal((360, 360))
    V[0, 1] = 1.0  # one edge far above the rest: max / q99 well above 4.9
    out = check_input(X, 0.72, [1200, 1200], var=V)
    assert out['diagnostics']['var_max_over_q99'] > 4.9
    assert sum('var_max_over_q99' in f for f in out['flags']) == 1


def test_residual_shape_diagnostics_report_without_flagging():
    rng = np.random.default_rng(11)
    X = rng.standard_normal((2400, 360))
    R = rng.standard_normal((2400, 360))
    R[:, :36] = rng.exponential(1.0, (2400, 36))  # a tenth of regions strongly skewed
    d = iec.weights.diagnostics(X, 0.72, [1200, 1200], residuals=R)
    assert 0.08 <= d['residual_skew_fraction'] <= 0.15
    assert abs(d['residual_kurtosis_median']) < 0.3
    flags = check_input(X, 0.72, [1200, 1200], residuals=R)['flags']
    assert not any('kurtosis' in f or 'skew_fraction' in f for f in flags)  # no reference range for them yet


def test_a_share_that_leaves_v1_untied_is_reported_not_raised():
    V, F = _pair(3)
    F[0, :] = F[:, 0] = 0.0          # V1 (row 0) has no FASK connection, so FASK alone cannot be read
    r = weight_sensitivity(V, F, share=0.85, zero=(0,))      # here V1 is tied from share 0.65 up
    end = r['curve'][0]
    assert end['share'] == 0.0 and np.isnan(end['spearman_to_published']) and 'V1 (rows [0])' in end['unread']
    assert all(('unread' in c) == (c['share'] < 0.65) for c in r['curve'])
    assert r['tolerance_interval'][0] >= 0.65 and r['tolerance_interval'][1] == 1.0


def test_weight_sensitivity_needs_zero_off_the_glasser_size():
    r = np.random.default_rng(0)
    V, F = r.standard_normal((60, 60)), r.random((60, 60))
    try:
        weight_sensitivity(V, F, shares=[0.3])
        raise AssertionError('60 regions without zero= should raise')
    except ValueError as e:
        assert '60 regions' in str(e) and 'zero=' in str(e)
    out = weight_sensitivity(V, F, zero=(0, 30), shares=[0.3])
    assert len(out['curve']) == 1


def test_the_var_and_the_weights_never_read_the_hierarchy():
    import inspect
    import iec.var as var
    assert 'hierarchy_levels' not in inspect.getsource(var)
    assert 'argmax' not in inspect.getsource(iec.weights.weight_sensitivity)


def test_recipe_carries_the_frozen_reference_ranges():
    r = iec.recipe('hcp_rest_mmp360')
    rng = r['reference']['range']
    assert rng['fask_max_over_q99'] == [1.0100295305252076, 1.1560948014259336]
    assert rng['var_max_over_q99'] == [2.8502680598024046, 5.32339571376996]
    assert rng['residual_skew_median'] == [0.03229440392851277, 0.04909470946412811]
    assert rng['series_sd_median'] == [0.29684376725596806, 0.45461070378074425]
    assert all(np.all(np.isfinite(v)) for v in rng.values())


def test_weight_sensitivity_takes_only_its_keywords():
    import inspect
    assert tuple(inspect.signature(weight_sensitivity).parameters) == (
        'V', 'F', 'share', 'shares', 'band', 'people', 'n_boot', 'p', 'threshold', 'seed', 'presence', 'zero', 'atlas',
        'recipe_name')
    r = np.random.default_rng(1)
    V, F = r.standard_normal((40, 40)), r.random((40, 40))
    try:
        weight_sensitivity(V, F, shares=[0.0, 1.0], no_such_option=1)
    except TypeError as e:
        assert 'no_such_option' in str(e)
    else:
        raise AssertionError('an unknown keyword should raise TypeError')


def test_mix_fractions_counts_the_kept_edges():
    from iec.estimate import scale
    from iec.hierarchy import keep_strongest
    from iec.weights import mix_fractions
    n = 20
    rng = np.random.default_rng(0)
    V = rng.standard_normal((n, n))
    np.fill_diagonal(V, 0.0)
    F = np.zeros((n, n))
    # VAR alone: every kept edge is VAR-dominated, and the negative share is that of V's strongest edges
    out = mix_fractions(V, F, 1.0)
    assert out['var_dominated'] == 1.0
    keep = keep_strongest(scale(V), 0.15)
    assert np.isclose(out['negative'], np.mean(V[keep] < 0))
    # FASK alone (non-negative): no kept edge is VAR-dominated and none is negative
    Fp = np.abs(rng.standard_normal((n, n)))
    np.fill_diagonal(Fp, 0.0)
    out = mix_fractions(V, Fp, 0.0)
    assert out['var_dominated'] == 0.0 and out['negative'] == 0.0
    for s in (0.1, 0.293, 0.9):   # both shares lie in [0, 1] at any mix
        o = mix_fractions(V, Fp, s)
        assert 0.0 <= o['var_dominated'] <= 1.0 and 0.0 <= o['negative'] <= 1.0
    import inspect
    assert tuple(inspect.signature(mix_fractions).parameters) == ('V', 'F', 'share', 'p')


def test_ratio_is_the_largest_edge_over_the_99th_percentile():
    from iec.weights import ratio
    V, F = _pair(3)
    off = ~np.eye(30, dtype=bool)
    for M in (V, F):
        nz = np.abs(M[off][M[off] != 0])
        assert np.isclose(ratio(M), np.abs(M).max() / np.quantile(nz, 0.99))
