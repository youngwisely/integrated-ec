"""check_input at other TRs: a recipe's by_tr block replaces the base ranges when the input TR matches it. The TR
itself is never flagged; a note reports what the TR alone does to the resting hierarchy."""
import copy

import numpy as np

import iec
from iec.estimate import RECIPES
from iec.weights import check_input

NAME = 'hcp_rest_mmp360'


def _inputs(seed=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((1600, 360)) + 0.5 * rng.standard_normal((1600, 1))  # a shared signal, as in real BOLD
    X = 0.33 * X  # the parcel SDs iec.parcel_series gives
    V = 0.01 * rng.standard_normal((360, 360))
    V[0, 1] = 1.0  # max / q99 far above the base range's top
    return X, V


def _with_by_tr(by_tr, fn):
    saved = copy.deepcopy(RECIPES[NAME])
    try:
        RECIPES[NAME]['reference']['by_tr'] = by_tr
        return fn()
    finally:
        RECIPES[NAME].clear()
        RECIPES[NAME].update(saved)


def _block(var_range):
    """A complete block: every base-range key wide open except var_max_over_q99."""
    rng = {k: [-1e9, 1e9] for k in RECIPES[NAME]['reference']['range']}
    rng['var_max_over_q99'] = var_range
    return {'frames_min': 800, 'range': rng}


def test_by_tr_block_is_used_at_its_tr_and_within_tolerance():
    X, V = _inputs()
    ratio = check_input(X, 0.72, [800, 800], var=V)['diagnostics']['var_max_over_q99']
    inside = _block([0.5 * ratio, 2.0 * ratio])
    for tr in (1.44, 1.40):
        out = _with_by_tr({1.44: inside}, lambda: check_input(X, tr, [800, 800], var=V))
        assert out['flags'] == [], out['flags']  # no TR flag, frames_min 800 met, ratio inside the block's range
        assert len(_range_notes(out)) == 1 and '1.44' in _range_notes(out)[0]
    below = _block([0.1 * ratio, 0.5 * ratio])
    out = _with_by_tr({'1.44': below}, lambda: check_input(X, 1.44, [800, 800], var=V))  # string key works too
    assert len(out['flags']) == 1 and 'var_max_over_q99' in out['flags'][0]
    assert not any(f.startswith('TR') for f in out['flags'])


def _range_notes(out):
    """The notes other than the one on the TR and the state, which every result carries."""
    return [n for n in out.get('notes', []) if not n.startswith('state ')]


def _used(out):
    """True when check_input used a by_tr block (its note names the TR whose ranges were used)."""
    return any('decimated' in n for n in _range_notes(out))


def _state_note(out):
    notes = [n for n in out['notes'] if n.startswith('state ')]
    assert len(notes) == 1, out['notes']
    return notes[0]


def test_by_tr_without_a_match_reports_the_ranges_without_comparing():
    X, V = _inputs()
    ref = check_input(X, 2.0, [800, 800], var=V)
    out = _with_by_tr({1.44: _block([0.0, 1e9])}, lambda: check_input(X, 2.0, [800, 800], var=V))
    assert not _used(out) and out['flags'] == ref['flags']
    assert not any(f.startswith('TR') for f in out['flags'])
    # the base range was measured at 0.72 s and does not apply at 2 s: reported in a note, not flagged
    assert not any('var_max_over_q99' in f for f in out['flags'])
    note = [n for n in _range_notes(out) if 'not comparable' in n]
    assert len(note) == 1 and 'var_max_over_q99' in note[0] and 'nearest 1.44 s' in note[0], out['notes']


def test_by_tr_is_ignored_at_the_base_tr():
    X, V = _inputs()
    ref = check_input(X, 0.74, [800, 800], var=V)
    out = _with_by_tr({0.72: _block([0.0, 1e9]), 0.75: _block([0.0, 1e9])},
                      lambda: check_input(X, 0.74, [800, 800], var=V))
    assert _range_notes(out) == [] and out['flags'] == ref['flags']


def _without_by_tr(fn):
    saved = copy.deepcopy(RECIPES[NAME])
    try:
        RECIPES[NAME]['reference'].pop('by_tr', None)
        return fn()
    finally:
        RECIPES[NAME].clear()
        RECIPES[NAME].update(saved)


def test_without_by_tr_the_output_is_unchanged():
    shipped = copy.deepcopy(RECIPES[NAME]['reference'].get('by_tr'))
    X, V = _inputs()
    for tr in (0.72, 1.44, 2.0):
        a = _without_by_tr(lambda: check_input(X, tr, [800, 800], var=V))
        b = _with_by_tr({}, lambda: check_input(X, tr, [800, 800], var=V))
        assert not _used(a) and a['flags'] == b['flags'] and a.get('notes') == b.get('notes') and set(b) == set(a)
        assert a['diagnostics'].keys() == b['diagnostics'].keys()
    assert iec.recipe(NAME)['reference'].get('by_tr') == shipped  # the real recipe was restored


def test_shipped_blocks_are_complete_and_used_at_their_trs():
    from iec.weights import _usable_block
    v = iec.recipe(NAME)['reference']
    assert sorted(v['by_tr']) == [1.44, 2.16, 2.88]
    for t, block in v['by_tr'].items():
        assert _usable_block(block, v['range']), t
        assert [k for k, p in block['range'].items() if p is None] == ['fask_max_over_q99']
        assert block['frames_min'] == 1200 // round(t / 0.72)
    X, V = _inputs()
    rng = np.random.default_rng(5)
    F = (rng.random((360, 360)) < 0.03) * rng.random((360, 360))
    for tr in (1.44, 2.16, 2.88):
        out = check_input(X, tr, [800, 800], var=V, fask=F)
        assert _used(out) and not any(f.startswith('TR') for f in out['flags']), out['flags']
        assert any(n.startswith('fask_max_over_q99 reported but not compared') for n in out['notes'])
    plain = check_input(X, 1.44, [800, 800], var=V)  # no FASK given: nothing to report for its key
    assert _used(plain) and not any('fask_max_over_q99' in n for n in plain['notes'])


def test_malformed_by_tr_never_raises():
    X, V = _inputs()
    out = _with_by_tr({'x': {}, 1.44: 'not a block', None: None}, lambda: check_input(X, 1.44, [800, 800], var=V))
    assert not _used(out) and 'no measurement near TR 1.44 s' in _state_note(out)


def _skipped(block):
    """True when check_input at TR 1.44 s ignores this by_tr block's ranges: no note naming it, base ranges used."""
    X, V = _inputs()
    ref = _without_by_tr(lambda: check_input(X, 1.44, [800, 800], var=V))
    out = _with_by_tr({1.44: block}, lambda: check_input(X, 1.44, [800, 800], var=V))
    return not _used(out) and out['flags'] == ref['flags']


def test_malformed_blocks_are_skipped_and_never_raise():
    good = _block([0.0, 1e9])
    bad = []
    b = copy.deepcopy(good)
    b['frames_min'] = '800'
    bad.append(b)
    b = copy.deepcopy(good)
    b['range'] = [[0.0, 1e9]]
    bad.append(b)
    for value in ([0.0, None], [0.0, 1.0, 2.0], [0.0, float('nan')], [0.0, float('inf')], 'wide', ['0', '1']):
        b = copy.deepcopy(good)
        b['range']['var_max_over_q99'] = value
        bad.append(b)
    for b in bad:
        assert _skipped(b), b
    assert not _skipped(good)


def test_block_without_a_complete_range_is_skipped():
    full = _block([0.0, 1e9])
    assert not _skipped(full)
    no_range = {k: v for k, v in full.items() if k != 'range'}
    assert _skipped(no_range)
    partial = copy.deepcopy(full)
    partial['range'].pop('f99_hz')
    assert _skipped(partial)
    extra = copy.deepcopy(full)
    extra['range']['another_key'] = [0.0, 1.0]
    assert not _skipped(extra)  # extra keys are fine; only missing base keys skip the block


def test_huge_integer_key_is_skipped():
    X, V = _inputs()
    good = _block([0.0, 1e9])
    out = _with_by_tr({10 ** 400: good, 1.44: good}, lambda: check_input(X, 1.44, [800, 800], var=V))
    assert len(_range_notes(out)) == 1 and '1.44' in _range_notes(out)[0]
    alone = _with_by_tr({10 ** 400: good}, lambda: check_input(X, 1.44, [800, 800], var=V))
    assert not _used(alone)


def test_same_tr_tolerance_is_shared():
    from iec import weights
    assert weights._SAME_TR == 0.05
    X, V = _inputs()
    good = _block([0.0, 1e9])
    near = _with_by_tr({1.44: good}, lambda: check_input(X, 1.44 + 0.049, [800, 800], var=V))
    far = _with_by_tr({1.44: good}, lambda: check_input(X, 1.44 + 0.051, [800, 800], var=V))
    assert _used(near) and not _used(far)
    base = check_input(X, 0.72 + 0.049, [800, 800], var=V)
    assert not any(n.startswith('state ') for n in base['notes']), base['notes']  # the base TR: no note
    assert 'no measurement at 0.771 s' in _state_note(check_input(X, 0.72 + 0.051, [800, 800], var=V))


def test_none_marks_a_key_not_measured_at_that_tr():
    """None in a by_tr block: the key had no finite range on the reference people at that TR. The block is used, the
    key is reported but not compared, and a note names it. A filtering key cannot be None."""
    X, V = _inputs()
    ratio = check_input(X, 0.72, [800, 800], var=V)['diagnostics']['var_max_over_q99']
    block = _block([0.1 * ratio, 0.5 * ratio])  # would flag the ratio if compared
    block['range']['var_max_over_q99'] = None
    out = _with_by_tr({1.44: block}, lambda: check_input(X, 1.44, [800, 800], var=V))
    assert _used(out) and out['flags'] == [], out['flags']
    assert any(n.startswith('var_max_over_q99 reported but not compared') and '1.44' in n for n in out['notes'])
    assert np.isfinite(out['diagnostics']['var_max_over_q99'])  # still reported
    for k in ('hf_power_share', 'f99_hz', 'lag1_autocorr'):
        b = _block([0.0, 1e9])
        b['range'][k] = None
        assert _skipped(b), k


def test_the_tr_is_never_flagged_and_the_note_reports_what_the_tr_alone_does():
    from iec import weights
    assert not hasattr(weights, 'TR_HIERARCHY_FLOOR')
    v = iec.recipe(NAME)['reference']
    assert {t: b['hierarchy_vs_base'] for t, b in v['by_tr'].items()} == {1.44: 0.93, 2.16: 0.89, 2.88: 0.87}
    X, V = _inputs()
    out = check_input(X, 0.72, [800, 800], var=V)
    assert not any(n.startswith('state ') for n in out['notes']), out['notes']  # nothing to say at the base TR
    for tr, said in ((1.44, 'decimated to 1.44 s'),
                     (1.6, 'no measurement at 1.6 s, which lies between the measured TRs 1.44 s and 2.16 s'),
                     (2.16, 'decimated to 2.16 s'),
                     (1.0, 'no measurement at 1 s, which lies between the measured TRs 0.72 s and 1.44 s'),
                     (0.5, 'outside the TRs measured'), (0.5, 'nearest to 0.5 s is the base TR (0.72 s)'),
                     (3.5, 'decimated to 2.88 s'), (3.5, 'outside the TRs measured')):
        out = check_input(X, tr, [800, 800], var=V)
        assert not any(f.startswith('TR') for f in out['flags']), (tr, out['flags'])
        note = _state_note(out)
        assert note.startswith("state 'rest'") and said in note, (tr, note)
        assert 'state' not in out  # numbers only when levels are given
    assert 'Spearman 0.89' in _state_note(check_input(X, 2.16, [800, 800], var=V))
    task = _state_note(check_input(X, 2.16, [800, 800], var=V, state='task'))
    assert task.startswith("state 'task'") and 'state dependence' in task


def test_a_tr_that_is_not_a_positive_finite_number_never_raises():
    X, V = _inputs()
    for tr in (float('inf'), float('nan'), 0.0, -1.0):
        out = check_input(X, tr, [800, 800], var=V)
        assert isinstance(out['flags'], list), tr
    recipe = iec.recipe(NAME)
    v = dict(recipe['reference'], tr=None)  # a hand-edited recipe without a numeric base TR
    from iec.weights import _state_check
    for tr in (0.72, 1.6):
        note, _ = _state_check(v, tr, 'rest', None)
        assert note.startswith("state 'rest'"), note


def test_levels_are_read_against_the_resting_map():
    X, V = _inputs()
    ref = iec.datasets.fetch_hierarchy('mmp360')['level_published']
    out = check_input(X, 0.72, [800, 800], var=V, levels=ref)
    assert out['state']['levels_vs_rest_map'] == 1.0
    assert out['state']['tr_alone'] == {'tr': 0.72, 'spearman': 1.0, 'outside_measured': False, 'between': None}
    assert _state_note(out).startswith("state 'rest'. Your levels agree with the mmp360 resting map "
                                       "(iec.datasets.fetch_hierarchy('mmp360')) at Spearman 1.00"), _state_note(out)
    noisy = ref + np.random.default_rng(0).normal(0, 3.0, ref.size)
    out = check_input(X, 2.16, [800, 800], var=V, state='task', levels=noisy)
    rho = out['state']['levels_vs_rest_map']
    assert 0 < rho < 0.89
    assert np.isclose(out['state']['tr_share_of_drop'], (1 - 0.89) / (1 - rho))
    assert f'Spearman {rho:.2f}' in _state_note(out) and '% of the drop' in _state_note(out)
    for bad in (ref[:100], 'not levels', [np.nan] * 360):  # never raises
        out = check_input(X, 1.44, [800, 800], var=V, levels=bad)
        assert out['state']['levels_vs_rest_map'] is None and 'not compared' in _state_note(out)
