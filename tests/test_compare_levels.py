"""compare_levels: levels are compared only with a shipped map read with the same V1 rows and share of connections."""

import iec
from iec import datasets


def _fails(f, *words):
    try:
        f()
    except ValueError as e:
        for w in words:
            assert w in str(e), (w, str(e))
    else:
        raise AssertionError('expected ValueError')


def test_same_reading_compares_and_names_the_column():
    h = datasets.fetch_hierarchy('mmp360')
    r = iec.compare_levels(h['level'], zero=(0, 180), p=0.15)
    assert r['column'] == 'level' and r['atlas'] == 'mmp360' and abs(r['spearman'] - 1.0) < 1e-9 and r['n'] == 360
    r = iec.compare_levels(h['level'][::-1], zero=(180, 0), p=0.15)
    assert r['column'] == 'level' and r['spearman'] < 1.0
    r = iec.compare_levels(h['level'], zero=(0, 180), p=0.15, column='level_published')
    assert r['column'] == 'level_published' and abs(r['spearman'] - 1.0) < 1e-9
    _fails(lambda: iec.compare_levels(h['level'], zero=(0, 180), p=0.15, column='level_published_readout'))
    g = datasets.fetch_hierarchy('gordon333')
    r = iec.compare_levels(g['level'], 'gordon333', zero=g['meta']['reference_rows']['rows'], p=0.15)
    assert abs(r['spearman'] - 1.0) < 1e-9 and r['n'] == 330  # the three regions with no level are left out


def test_other_v1_rows_or_share_are_refused():
    h = datasets.fetch_hierarchy('mmp360')
    _fails(lambda: iec.compare_levels(h['level'], zero=(0,), p=0.15), 'different maps')
    _fails(lambda: iec.compare_levels(h['level'], zero=(0, 180), p=0.2), 'different maps')
    s = datasets.fetch_hierarchy('schaefer200')
    _fails(lambda: iec.compare_levels(s['level'], 'schaefer200', zero=(0, 180), p=0.15), 'different maps')


def test_unknown_rows_or_share_and_bad_inputs_raise():
    h = datasets.fetch_hierarchy('mmp360')
    _fails(lambda: iec.compare_levels(h['level']), 'pass the zero= and p=')
    _fails(lambda: iec.compare_levels(h['level'], zero=(0, 180)), 'pass the zero= and p=')
    _fails(lambda: iec.compare_levels(h['level'][:100], zero=(0, 180), p=0.15), 'entries')
    _fails(lambda: iec.compare_levels(h['level'], zero=(0, 180), p=0.15, names=h['names'][::-1]), 'names do not match')
    s = datasets.fetch_hierarchy('schaefer200')
    _fails(lambda: iec.compare_levels(s['level'], 'schaefer200', zero=s['meta']['reference_rows']['rows'], p=0.15,
                                      column='level_published'), 'column must be one of')
