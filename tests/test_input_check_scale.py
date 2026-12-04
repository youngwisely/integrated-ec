"""check_input's scale checks: a series z-scored per region and a gross departure from the reference scale flagged
as preprocessing at any region count or TR, and a smaller one reported as a difference at the reference's region
count only."""
import copy

import numpy as np

from iec.estimate import RECIPES
from iec.weights import SCALE_FLAGS, check_input

NAME = 'hcp_rest_mmp360'
BAND = RECIPES[NAME]['reference']['range']['series_sd_median']


def _ar1(seed, T=1200, n=360, a=0.5, shared=0.5):
    rng = np.random.default_rng(seed)
    e, x = rng.standard_normal((T, n + 1)), np.zeros((T, n + 1))
    for t in range(1, T):
        x[t] = a * x[t - 1] + e[t]
    return x[:, :n] + shared * x[:, n:]


def _at_sd(X, sd, runs):
    """X rescaled so its series_sd_median is sd."""
    return X * (sd / check_input(X, 0.72, runs)['diagnostics']['series_sd_median'])


def _scale(flags):
    return [f for f in flags if f.startswith(SCALE_FLAGS)]


def _with_reference(fn, **changes):
    saved = copy.deepcopy(RECIPES[NAME])
    try:
        for k, val in changes.items():
            RECIPES[NAME]['reference'][k] = val
        return fn()
    finally:
        RECIPES[NAME].clear()
        RECIPES[NAME].update(saved)


def test_inside_the_band_nothing_is_said():
    runs = [600, 600]
    X = _at_sd(_ar1(1), 0.5 * (BAND[0] + BAND[1]), runs)
    out = check_input(X, 0.72, runs, split=True)
    assert _scale(out['preprocessing'] + out['differs']) == []


def test_a_gross_departure_is_preprocessing_at_any_region_count_or_tr():
    runs = [600, 600]
    lo, hi = BAND[0] / 2, 2 * BAND[1]
    for n in (360, 200):
        for sd in (0.9 * lo, 1.1 * hi):
            X = _at_sd(_ar1(2, n=n), sd, runs)
            for tr in (0.72, 1.44, 1.0):
                out = check_input(X, tr, runs, split=True)
                hit = [f for f in out['preprocessing'] if f.startswith('series_sd_median')]
                assert len(hit) == 1 and 'iec.parcel_series' in hit[0], (n, sd, tr, out['preprocessing'])
                assert f'{lo:.3g}-{hi:.3g}' in hit[0], hit[0]
                assert not any(f.startswith('series_sd_median') for f in out['differs'])
    # raw units (a large mean and SD) and percent signal change are both caught
    raw = 100.0 + 50.0 * _ar1(3)
    assert any(f.startswith('series_sd_median') for f in check_input(raw, 0.72, runs, split=True)['preprocessing'])


def test_a_series_zscored_per_region_is_flagged_once():
    runs = [600, 600]
    X = _ar1(4)
    Z = np.vstack([(X[a:b] - X[a:b].mean(0)) / X[a:b].std(0, ddof=1) for a, b in ((0, 600), (600, 1200))])
    pre = check_input(Z, 0.72, runs, split=True)['preprocessing']
    assert _scale(pre) == [f for f in pre if f.startswith("every region's SD is 1")] and len(_scale(pre)) == 1, pre


def test_between_the_bounds_a_difference_at_the_reference_region_count_only():
    runs = [600, 600]
    sd = 1.3 * BAND[1]  # outside the band, within a factor of two of it
    at_360 = check_input(_at_sd(_ar1(5), sd, runs), 0.72, runs, split=True)
    assert _scale(at_360['preprocessing']) == []
    hit = _scale(at_360['differs'])
    assert len(hit) == 1 and 'factor of two' in hit[0], at_360['differs']
    at_200 = check_input(_at_sd(_ar1(5, n=200), sd, runs), 0.72, runs, split=True)
    assert _scale(at_200['preprocessing'] + at_200['differs']) == []


def test_a_recipe_without_a_scale_range_checks_only_the_zscored_series():
    runs = [600, 600]
    X = _ar1(7)
    by_tr = {t: dict(b, range={k: p for k, p in b['range'].items() if k != 'series_sd_median'})
             for t, b in RECIPES[NAME]['reference']['by_tr'].items()}
    no_sd = {k: p for k, p in RECIPES[NAME]['reference']['range'].items() if k != 'series_sd_median'}
    out = _with_reference(lambda: check_input(100.0 + 50.0 * X, 0.72, runs), range=no_sd, by_tr=by_tr)
    assert _scale(out['flags']) == []
    # a TR block without its own range falls back to the base one
    base_only = _with_reference(lambda: check_input(100.0 + 50.0 * X, 1.44, runs, split=True), by_tr=by_tr)
    assert any(f.startswith('series_sd_median') for f in base_only['preprocessing'])


def test_series_off_the_reference_scale_are_flagged():
    runs = [600, 600]
    X = _ar1(6)
    Z = np.vstack([(X[a:b] - X[a:b].mean(0)) / X[a:b].std(0, ddof=1) for a, b in ((0, 600), (600, 1200))])
    for Y in (Z, 100.0 + 50.0 * X, _at_sd(X, 1.3 * BAND[1], runs)):
        assert _scale(check_input(Y, 0.72, runs)['flags']) != []
