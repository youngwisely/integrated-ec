import numpy as np

from _data import skewed_network
from iec import iec_person, recipe
from iec.estimate import combine, scale


def test_recipe_values():
    r = recipe('hcp_rest_mmp360')
    assert abs(r['G'] - (2.0987 + 5.0713)) < 1e-12
    assert abs(sum(r['w']) - 1) < 1e-12 and r['var_ridge'] == 'paper' and r['n_sub'] == 100


def test_scale_max_is_point_one():
    A = np.random.default_rng(0).standard_normal((5, 5))
    assert abs(np.abs(scale(A)).max() - 0.1) < 1e-12
    assert (scale(np.zeros((3, 3))) == 0).all()


def test_combine_is_the_mix():
    a, b = np.eye(3) * 2, np.ones((3, 3))
    out = combine([a, b], (0.3, 0.7), 7.0)
    assert np.allclose(out, 7.0 * (0.3 * scale(a) + 0.7 * scale(b)))


def test_iec_person():
    X, A = skewed_network()
    out = iec_person(X, n_sub=8)
    iec = out['iec']
    assert iec.shape == (6, 6)
    assert out['fask'].max() <= 1 and out['var'].shape == (6, 6)
    assert np.allclose(np.diag(iec), 0)
    # the direct links should carry more weight than the absent ones
    assert iec[1, 0] > iec[0, 1]
    assert set(out['residual_shape']) == {'skew', 'excess_kurtosis'}
    assert np.allclose(iec, iec_person(X, n_sub=8)['iec'])  # deterministic



def test_iec_person_records_the_paper_ridge():
    import iec
    X, _ = iec.datasets.load_example()
    out = iec.iec_person(X, n_sub=5)
    assert out['var_ridge']['method'] == 'paper'


def test_scale_puts_the_largest_entry_at_point_one():
    A = np.zeros((5, 5))
    A[0, 1], A[2, 3], A[4, 0] = 10.0, 1.0, 2.0
    assert np.isclose(np.abs(scale(A)).max(), 0.1)
