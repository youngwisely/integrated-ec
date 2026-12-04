import numpy as np

from iec import hierarchy_levels
from iec.hierarchy import keep_strongest


def test_recovers_a_ladder():
    n = 8
    h = np.arange(n, dtype=float)
    ec = np.zeros((n, n))
    for t in range(n):
        for s in range(n):
            if t != s:
                ec[t, s] = h[t] - h[s]
    lv = hierarchy_levels(ec, p=1.0, zero=(0,))
    assert lv[0] == 0 and np.argmax(lv) == n - 1
    assert np.corrcoef(lv, h)[0, 1] > 0.9


def test_keep_strongest_count():
    ec = np.random.default_rng(0).standard_normal((10, 10))
    m = keep_strongest(ec, 0.15)
    assert m.sum() == round(90 * 0.15) and not m.diagonal().any()


def test_range_and_references():
    ec = np.random.default_rng(1).standard_normal((12, 12))
    lv = hierarchy_levels(ec, p=0.3, zero=(0, 6))
    assert lv[0] == 0 and lv[6] == 0 and lv.min() >= 0 and lv.max() <= 10


def test_band_report_flags_only_what_moves():
    from iec.hierarchy import band_report
    n = 20
    h = np.arange(n, dtype=float)
    ec = h[:, None] - h[None, :]
    np.fill_diagonal(ec, 0.0)
    same = band_report({0.4: ec, 1.0: ec.copy()}, reference=h, p=1.0, zero=(0,))
    assert same['flagged'] == [] and np.allclose(same['rank_range'], 0)
    assert same['spearman_to_reference'][1.0] > 0.99  # the rescale puts the lowest free region at 0 too, a tie with V1
    h2 = h.copy()
    h2[[10, 19]] = h2[[19, 10]]  # two regions swap places; region 0 stays at the bottom
    ec2 = h2[:, None] - h2[None, :]
    np.fill_diagonal(ec2, 0.0)
    moved = band_report({0.4: ec, 1.0: ec2}, p=1.0, zero=(0,))
    assert sorted(moved['flagged']) == [10, 19]


def test_gauge_pinned_is_accepted_and_any_other_readout_refused():
    ec = np.random.default_rng(14).standard_normal((12, 12))
    got = hierarchy_levels(ec, p=0.3, zero=(0, 6))
    assert np.array_equal(got, hierarchy_levels(ec, p=0.3, zero=(0, 6), gauge='pinned'))
    for g in ('mean', 'free', 'Pinned'):
        _fails(lambda: hierarchy_levels(ec, p=0.3, zero=(0, 6), gauge=g), "the paper's way", 'V1 fixed at 0',
               'leave gauge out')


def test_without_rows_a_360_region_matrix_is_read_as_glasser_with_one_warning():
    import warnings
    ec = np.random.default_rng(15).standard_normal((360, 360))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        got = hierarchy_levels(ec)
    assert len(w) == 1 and issubclass(w[0].category, UserWarning)
    msg = str(w[0].message)
    assert 'rows 0 and 180' in msg and 'HCP-MMP1.0' in msg and 'zero=' in msg and 'atlas=' in msg, msg
    assert got[0] == 0 and got[180] == 0
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        assert np.array_equal(got, hierarchy_levels(ec, zero=(0, 180)))
        assert np.array_equal(got, hierarchy_levels(ec, atlas='mmp360'))
        assert np.array_equal(got, hierarchy_levels(ec, gauge='pinned', zero=(0, 180)))
    assert w == [], [str(x.message) for x in w]


def test_off_360_regions_the_v1_rows_are_required():
    ec = np.random.default_rng(16).standard_normal((100, 100))
    _fails(lambda: hierarchy_levels(ec), 'needs the V1 rows', '100 regions', 'zero=', 'atlas=')
    _fails(lambda: hierarchy_levels(ec, gauge='pinned'), 'needs the V1 rows')
    assert hierarchy_levels(ec, zero=(3, 50))[[3, 50]].tolist() == [0.0, 0.0]


def _fails(f, *words):
    try:
        f()
    except ValueError as e:
        for w in words:
            assert w in str(e), (w, str(e))
    else:
        raise AssertionError('expected ValueError')


def test_levels_refuse_a_non_square_or_non_finite_matrix():
    rng = np.random.default_rng(30)
    _fails(lambda: hierarchy_levels(rng.normal(size=(10, 9))), 'square', '(10, 9)')
    _fails(lambda: hierarchy_levels(rng.normal(size=10)), 'square')
    A = rng.normal(size=(10, 10))
    A[3, 5] = np.nan
    _fails(lambda: hierarchy_levels(A, p=1.0), 'non-finite', '(3, 5)', 'set absent edges to 0')
    _fails(lambda: hierarchy_levels(A, zero=(0,)), 'non-finite')
    from scipy.sparse import csr_matrix
    B = rng.normal(size=(10, 10))
    assert np.array_equal(hierarchy_levels(csr_matrix(B), p=0.5, zero=(0,)), hierarchy_levels(B, p=0.5, zero=(0,)))


def test_pinned_reference_rows_must_be_in_range():
    A = np.random.default_rng(31).normal(size=(40, 40))
    _fails(lambda: hierarchy_levels(A, zero=(0, 180)), 'out of range', '40 regions')
    _fails(lambda: hierarchy_levels(A, zero=(-1,)), 'out of range')
    _fails(lambda: hierarchy_levels(A, zero=(0.5,)), 'integer')


def test_pinned_gauge_gives_no_level_to_unreachable_regions():
    rng = np.random.default_rng(32)
    n = 20
    A = rng.normal(size=(n, n))
    A[:, 17] = A[17, :] = 0.0  # node 17 has no edge at all
    h = hierarchy_levels(A, p=1.0, zero=(0,))
    assert np.isnan(h[17]) and np.isfinite(np.delete(h, 17)).all() and h[0] == 0
    assert np.nanmin(h) == 0 and np.isclose(np.nanmax(h), 10)
    _fails(lambda: hierarchy_levels(A, p=1.0, zero=(17,)), 'V1 (rows [17]) has none of the strongest')
    B = np.zeros((n, n))  # two blocks with no edge between them
    B[:10, :10] = rng.normal(size=(10, 10))
    B[10:, 10:] = rng.normal(size=(10, 10))
    h = hierarchy_levels(B, p=1.0, zero=(0,))
    assert np.isfinite(h[:10]).all() and np.isnan(h[10:]).all()
    h2 = hierarchy_levels(B, p=1.0, zero=(0, 10))  # one reference in each block: both get levels
    assert np.isfinite(h2).all() and h2[0] == 0 and h2[10] == 0
    # a matrix whose kept edges reach every region: one least-squares solve over all its edges, clipped at the 99th
    # percentile and put on 0 to 10
    C = rng.normal(size=(30, 30))
    keep = keep_strongest(C, 0.15)
    src, tgt = np.nonzero(keep.T)
    X = np.zeros((len(src), 30))
    X[np.arange(len(src)), tgt] = 1.0
    X[np.arange(len(src)), src] = -1.0
    free = np.setdiff1d(np.arange(30), (0, 15))
    est = np.linalg.lstsq(X[:, free], C[tgt, src], rcond=None)[0]
    est = np.minimum(est, np.percentile(est, 99, method='hazen'))
    ref = np.zeros(30)
    ref[free] = (est - est.min()) / (est.max() - est.min()) * 10.0
    assert np.array_equal(hierarchy_levels(C, zero=(0, 15)), ref)


def test_band_report_needs_two_alphas_and_flags_dropped_regions():
    from iec.hierarchy import band_report
    rng = np.random.default_rng(34)
    A = rng.normal(size=(20, 20))
    _fails(lambda: band_report({0.178: A}, zero=(0,), p=1.0), 'two')
    B = A.copy()
    B[:, 7] = B[7, :] = 0.0  # region 7 drops out of the main component at this alpha
    out = band_report({0.1: A, 0.2: B, 0.3: A.copy()}, zero=(0,), p=1.0)
    assert out['dropped'] == [7] and 7 in out['flagged']
    out = band_report({0.1: A, 0.2: A.copy()}, zero=(0,), p=1.0)
    assert out['dropped'] == [] and out['flagged'] == []


def test_the_papers_matrix_read_plainly_is_the_published_map():
    import warnings
    from iec import datasets
    M = datasets.load_paper_iec()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = hierarchy_levels(M)
    assert np.array_equal(plain, hierarchy_levels(M, zero=(0, 180)))         # to the bit
    assert np.array_equal(plain, hierarchy_levels(M, atlas='mmp360'))
    h = datasets.fetch_hierarchy('mmp360')
    assert np.allclose(plain, h['level_published'], rtol=0, atol=1e-9)    # the paper's own map
    assert np.array_equal(h['level'], h['level_published'])


def test_the_atlas_gives_the_v1_rows_of_each_shipped_map():
    import warnings
    from iec import datasets
    from iec.hierarchy import reference_rows
    expect = {'mmp360': [0, 180], 'schaefer200': [6, 9, 105, 108, 109], 'schaefer400': [14, 17, 20, 21, 214, 218, 219],
              'gordon333': [14, 15, 16, 139, 174]}
    for atlas, rows in expect.items():
        h = datasets.fetch_hierarchy(atlas)
        n = len(h['names'])
        assert h['meta']['reference_rows']['rows'] == rows and list(reference_rows(n, atlas=atlas)) == rows, atlas
        assert set(h['hemisphere'][rows]) == {'L', 'R'}, atlas                # V1 in each hemisphere
        ec = np.random.default_rng(n).standard_normal((n, n))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            got = hierarchy_levels(ec, atlas=atlas)
            assert np.array_equal(got, hierarchy_levels(ec, zero=tuple(rows), atlas=atlas))
        assert w == [] and (got[rows] == 0).all(), atlas
        _fails(lambda: hierarchy_levels(ec, zero=(rows[0],), atlas=atlas), 'differs from the V1 rows')
    _fails(lambda: hierarchy_levels(np.ones((200, 200)), atlas='schaefer400'), '400 regions', '200')


def test_a_v1_with_no_kept_connection_raises_with_what_to_do():
    from iec import datasets
    M = datasets.load_paper_iec()
    _fails(lambda: hierarchy_levels(M, p=0.001, atlas='mmp360'), 'V1 (rows [0, 180]) reaches no other region through '
           'the strongest 0.1% of', 'nothing ties', "one person's estimate", 'larger group', 'p= (now 0.001)')
    one = M * (np.random.default_rng(0).random(M.shape) < 0.02)    # a sparse matrix, as one person's estimate can be
    one[:, [0, 180]] = one[[0, 180], :] = 0.0
    _fails(lambda: hierarchy_levels(one, atlas='mmp360'), 'V1 (rows [0, 180]) has none of the strongest 15% of')


def test_a_hemisphere_swapped_glasser_matrix_is_caught_by_its_names():
    from iec import datasets
    h = datasets.fetch_hierarchy('mmp360')
    M = datasets.load_paper_iec()
    swap = np.r_[180:360, 0:180]
    Ms, names = M[np.ix_(swap, swap)], h['names'][swap]
    for kw in ({}, {'atlas': 'mmp360'}):
        _fails(lambda: hierarchy_levels(Ms, names=names, **kw), "names do not match the mmp360 map's row order",
               'L_V1_ROI', 'R_V1_ROI', 'right hemisphere first')
    assert np.array_equal(hierarchy_levels(M, names=h['names']), hierarchy_levels(M, zero=(0, 180)))
    assert np.allclose(hierarchy_levels(Ms, zero=(0, 180)), hierarchy_levels(M, zero=(0, 180))[swap], rtol=0, atol=1e-9)
    moved = np.r_[1:180, 0, 180:360]       # V1 moved off row 0: names given with zero= alone are refused, not ignored
    _fails(lambda: hierarchy_levels(M[np.ix_(moved, moved)], zero=(0, 180), names=h['names'][moved]),
           'names= is checked against a shipped atlas', 'atlas=')
