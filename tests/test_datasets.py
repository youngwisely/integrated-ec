import numpy as np

import iec
from iec import datasets


def test_load_example_shape_and_truth():
    X, truth = datasets.load_example()
    assert X.shape == (1200, 12) and truth.shape == (12, 12)
    assert abs(truth[1, 0] - 0.9) < 1e-12 and np.count_nonzero(truth) == 11


def test_load_example_deterministic():
    a, _ = datasets.load_example(seed=3)
    b, _ = datasets.load_example(seed=3)
    c, _ = datasets.load_example(seed=4)
    assert (a == b).all() and not (a == c).all()


# ---------------------------------------------------------------- precomputed maps (offline)

import hashlib
import json
import os
import shutil
import tempfile

MAP_IDS = ['mmp360', 'schaefer200', 'schaefer400', 'gordon333']
HEMI_RUNS = {'mmp360': [('R', 180), ('L', 180)], 'schaefer200': [('L', 100), ('R', 100)],
             'schaefer400': [('L', 200), ('R', 200)], 'gordon333': [('L', 161), ('R', 172)]}


def _runs(h):
    out = []
    for x in h:
        if out and out[-1][0] == x:
            out[-1] = (x, out[-1][1] + 1)
        else:
            out.append((x, 1))
    return out


def test_list_maps_four():
    m = datasets.list_maps()
    assert [x['atlas'] for x in m] == MAP_IDS
    assert all(x['first_hemisphere'] == HEMI_RUNS[x['atlas']][0][0] for x in m)


def test_hemisphere_blocks_in_source_order():
    for a in MAP_IDS:
        h = datasets.fetch_hierarchy(a)
        assert _runs(h['hemisphere']) == HEMI_RUNS[a], a
        assert [tuple(r) for r in h['meta']['hemisphere_runs']] == HEMI_RUNS[a]
        assert (np.diff(h['keys']) == 1).all()  # key order, never reordered
    g = datasets.fetch_hierarchy('mmp360')
    assert all(n.startswith('R_') for n in g['names'][:180]) and all(n.startswith('L_') for n in g['names'][180:])
    assert all(g['names'][i][2:] == g['names'][i + 180][2:] for i in range(180))  # twins 180 apart


def test_table_sha256_matches_sidecar():
    for a in MAP_IDS:
        meta = datasets.fetch_hierarchy(a)['meta']
        path = os.path.join(datasets._MAPS_DIR, meta['table']['file'])
        assert hashlib.sha256(open(path, 'rb').read()).hexdigest() == meta['table']['sha256']


def test_fetch_hierarchy_shapes_and_nan():
    for a in MAP_IDS:
        h = datasets.fetch_hierarchy(a)
        n = sum(k for _, k in HEMI_RUNS[a])
        assert h['level'].shape == h['keys'].shape == (n,)
        assert sorted(k for k in h if k.startswith(('level', 'rank'))) == (
            ['level', 'level_published'] if a == 'mmp360' else ['level']), a
        bad = np.flatnonzero(~np.isfinite(h['level']))
        assert bad.tolist() == ([122, 286, 296] if a == 'gordon333' else []), a
        assert bad.tolist() == h['meta']['nan_regions']['level'], a
        v1 = h['meta']['reference_rows']['rows']
        assert (h['level'][v1] == 0).all() and np.nanmin(h['level']) == 0 and np.nanmax(h['level']) == 10, a
        assert [h['names'][i] for i in v1] == h['meta']['reference_rows']['names'], a
        assert 'level_published_readout' not in h and ('level_published' in h) == (a == 'mmp360')
    g = datasets.fetch_hierarchy('gordon333')
    assert g['names'][117] == 'Parcel_118' and g['keys'][117] == 150 and g['hemisphere'][117] == 'L'


def test_mmp360_default_column_is_the_published_hierarchy_in_the_tables_order():
    from scipy import stats
    h = datasets.fetch_hierarchy('mmp360')
    meta = h['meta']
    assert meta['default_column'] == 'level' and meta['level_source'] == 'published'
    assert np.array_equal(h['level'], h['level_published']) and np.isfinite(h['level_published']).all()
    pub = h['level_published']
    readout = iec.hierarchy_levels(datasets.load_paper_iec(), p=0.15, zero=(0, 180))  # the paper's released matrix, read the paper's way
    assert pub[0] == 0 and pub[180] == 0 and pub.min() == 0 and pub.max() == 10  # both V1s at 0, on [0, 10]
    rho = stats.spearmanr(pub, readout)[0]
    assert rho > 0.999
    swap = np.r_[pub[180:], pub[:180]]
    assert stats.spearmanr(swap, readout)[0] < rho
    asym = stats.spearmanr(pub[:180] - pub[180:], readout[:180] - readout[180:])[0]
    assert asym > 0.3  # the hemisphere difference keeps its sign: the two arrays share an order


def test_unknown_atlas_and_version():
    for kw in ({'atlas': 'aal'}, {'atlas': 'mmp360', 'state': 'task'}, {'atlas': 'mmp360', 'version': '9'}):
        try:
            datasets.fetch_hierarchy(**kw)
        except ValueError:
            continue
        raise AssertionError(kw)


def test_fetch_group_iec_cached_and_hash_checked():
    tmp = tempfile.mkdtemp()
    old = datasets._group_asset
    try:
        n = 360
        rng = np.random.default_rng(0)
        arrays = {k: rng.standard_normal((n, n)).astype(np.float32)
                  for k in ('iec_paper', 'var_paper', 'fask')}
        h = datasets.fetch_hierarchy('mmp360')
        arrays.update(keys=h['keys'], names=h['names'], hemisphere=h['hemisphere'])
        path = os.path.join(tmp, 'synthetic.npz')
        np.savez(path, **arrays)
        sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
        url = 'http://127.0.0.1:9/never-used.npz'
        datasets._group_asset = lambda meta: ('synthetic.npz', sha, url)
        out = datasets.fetch_group_iec('mmp360', data_dir=tmp, download=False)
        assert out['iec_paper'].shape == (n, n) and (out['iec_paper'] == arrays['iec_paper']).all()
        assert (out['hemisphere'] == h['hemisphere']).all() and out['meta']['atlas'] == 'mmp360'

        datasets._group_asset = lambda meta: ('synthetic.npz', '0' * 64, url)
        try:
            datasets.fetch_group_iec('mmp360', data_dir=tmp, download=False)
            raise AssertionError('hash mismatch not caught')
        except OSError as e:
            assert 'sha256' in str(e)

        datasets._group_asset = lambda meta: ('missing.npz', sha, url)
        try:
            datasets.fetch_group_iec('mmp360', data_dir=tmp, download=False)
            raise AssertionError('missing file not caught')
        except FileNotFoundError as e:
            assert url in str(e)
    finally:
        datasets._group_asset = old
        shutil.rmtree(tmp)


def test_fetch_group_iec_unreachable_host():
    tmp = tempfile.mkdtemp()
    old_asset, old_dl = datasets._group_asset, datasets._download
    try:
        def offline(url, dest, timeout=60):
            raise datasets.urllib.error.URLError('no network')
        datasets._group_asset = lambda meta: ('x.npz', '0' * 64, 'https://example.invalid/x.npz')
        datasets._download = offline
        try:
            datasets.fetch_group_iec('schaefer200', data_dir=tmp)
            raise AssertionError('no error offline')
        except OSError as e:
            assert 'yourself' in str(e) and os.path.join(tmp, 'x.npz') in str(e)
    finally:
        datasets._group_asset, datasets._download = old_asset, old_dl
        shutil.rmtree(tmp)


def test_shipped_asset_hashes_recorded():
    for a in MAP_IDS:
        name, sha, url = datasets._group_asset(datasets.fetch_hierarchy(a)['meta'])
        assert name == a + '_rest_group.npz' and len(sha) == 64
        assert url == 'https://github.com/youngwisely/integrated-ec/releases/download/maps-v1/' + name


def test_fetch_centroids_reads_checks_and_names_the_build():
    tmp = tempfile.mkdtemp()
    old = datasets._MAPS_DIR
    try:
        for f in ('index.json', 'mmp360_rest.json', 'mmp360_rest.tsv'):
            shutil.copy(os.path.join(old, f), tmp)
        h = datasets.fetch_hierarchy('mmp360')
        rng = np.random.default_rng(0)
        xyz = rng.standard_normal((len(h['keys']), 3))
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)

        def write(keys, start=0):
            path = os.path.join(tmp, 'mmp360_centroids.csv')
            with open(path, 'w') as f:
                f.write('index,key,hemisphere,x,y,z\n')
                for i, (k, s, v) in enumerate(zip(keys, h['hemisphere'], xyz)):
                    f.write(f'{i + start},{k},{s},{v[0]:.9f},{v[1]:.9f},{v[2]:.9f}\n')
            meta = json.load(open(os.path.join(old, 'mmp360_rest.json')))
            meta['centroids'] = {'file': 'mmp360_centroids.csv',
                                 'sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
            with open(os.path.join(tmp, 'mmp360_rest.json'), 'w') as f:
                json.dump(meta, f)
            return path

        datasets._MAPS_DIR = tmp
        meta = json.load(open(os.path.join(old, 'mmp360_rest.json')))
        del meta['centroids']  # an atlas whose sidecar names no centroid table
        with open(os.path.join(tmp, 'mmp360_rest.json'), 'w') as f:
            json.dump(meta, f)
        try:
            datasets.fetch_centroids('mmp360')
            raise AssertionError('a missing centroid table not caught')
        except FileNotFoundError as e:
            assert 'sphere_centroids' in str(e)
        path = write(h['keys'])
        out = datasets.fetch_centroids('mmp360')
        assert (out['keys'] == h['keys']).all() and (out['hemisphere'] == h['hemisphere']).all()
        assert out['centroids'].shape == (len(h['keys']), 3) and np.allclose(out['centroids'], xyz, atol=1e-8)

        with open(path, 'a') as f:
            f.write('\n')
        try:
            datasets.fetch_centroids('mmp360')
            raise AssertionError('hash mismatch not caught')
        except OSError as e:
            assert 'sha256' in str(e)

        write(h['keys'][::-1])
        try:
            datasets.fetch_centroids('mmp360')
            raise AssertionError('key order mismatch not caught')
        except OSError as e:
            assert 'differ' in str(e)

        write(h['keys'], start=1)
        try:
            datasets.fetch_centroids('mmp360')
            raise AssertionError('bad index column not caught')
        except OSError as e:
            assert 'index' in str(e)
    finally:
        datasets._MAPS_DIR = old
        shutil.rmtree(tmp)


def test_shipped_centroids_line_up_with_their_maps():
    import json
    import os
    index = json.load(open(os.path.join(datasets._MAPS_DIR, 'index.json')))
    for m in index['maps']:
        c = datasets.fetch_centroids(m['atlas'])
        h = datasets.fetch_hierarchy(m['atlas'])
        assert list(c['keys']) == list(h['keys']) and len(c['keys']) == m['n_regions']
        assert c['hemisphere'][0] == m['first_hemisphere'] and list(c['hemisphere']) == list(h['hemisphere'])
        xyz = np.asarray(c['centroids'], dtype=float)
        assert xyz.shape == (m['n_regions'], 3) and np.allclose(np.linalg.norm(xyz, axis=1), 1.0, atol=1e-6)


def test_centroids_carry_names_that_check_a_maps_order():
    from iec.nulls import spin_permutations
    c = datasets.fetch_centroids('schaefer200')
    h = datasets.fetch_hierarchy('schaefer200')
    assert list(c['names']) == list(h['names'])
    spin_permutations(c['centroids'], c['hemisphere'], 2, seed=0, names=c['names'], map_names=h['names'])
    swapped = np.r_[100:200, 0:100]
    try:
        spin_permutations(c['centroids'], c['hemisphere'], 2, seed=0, names=c['names'],
                          map_names=h['names'][swapped])
    except ValueError as e:
        assert 'mismatches' in str(e)
    else:
        raise AssertionError('a hemisphere-swapped map should be refused')


# ---------------------------------------------------------------- downloads (urlopen mocked, no network)

def _fake_release(body, status=None):
    import io
    import urllib.error

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    def urlopen(url, timeout=None):
        if status is not None:
            raise urllib.error.HTTPError(url, status, 'Not Found', {}, None)
        return Response(body)
    return urlopen


def _with_asset(test):
    import io
    from unittest import mock
    buf = io.BytesIO()
    np.savez(buf, iec_paper=np.eye(3))
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    tmp = tempfile.mkdtemp()
    try:
        with mock.patch.object(datasets, '_group_asset', lambda meta: ('g.npz', sha, 'http://example.invalid/g.npz')):
            test(data, tmp, mock)
    finally:
        for d, _, _ in os.walk(tmp):
            os.chmod(d, 0o755)
        shutil.rmtree(tmp)


def test_truncated_download_never_reaches_the_cache():
    def run(data, tmp, mock):
        with mock.patch('urllib.request.urlopen', _fake_release(data[: len(data) // 2])):
            try:
                datasets.fetch_group_iec('mmp360', data_dir=tmp)
            except OSError as e:
                assert 'incomplete' in str(e)
            else:
                raise AssertionError('a truncated download should fail')
        assert os.listdir(tmp) == []  # neither the final name nor a .part file is left
        with mock.patch('urllib.request.urlopen', _fake_release(data)):
            out = datasets.fetch_group_iec('mmp360', data_dir=tmp)
        assert np.array_equal(out['iec_paper'], np.eye(3))
    _with_asset(run)


def test_cached_file_is_readable_by_others_as_the_umask_allows():
    def run(data, tmp, mock):
        old = os.umask(0o022)
        try:
            with mock.patch('urllib.request.urlopen', _fake_release(data)):
                datasets.fetch_group_iec('mmp360', data_dir=tmp)
        finally:
            os.umask(old)
        if os.name != 'nt':                # Windows reports no POSIX file mode
            assert os.stat(os.path.join(tmp, 'g.npz')).st_mode & 0o777 == 0o644
    _with_asset(run)


def test_unwritable_cache_and_missing_release_say_what_to_do():
    def run(data, tmp, mock):
        ro = os.path.join(tmp, 'ro')
        os.mkdir(ro, 0o555)
        if os.access(ro, os.W_OK):  # running as root: permissions are not enforced
            return
        with mock.patch('urllib.request.urlopen', _fake_release(data)):
            for root in (ro, os.path.join(ro, 'sub')):
                try:
                    datasets.fetch_group_iec('mmp360', data_dir=root)
                except OSError as e:
                    assert 'cannot write the cache folder ' + root in str(e) and '$IEC_DATA' in str(e)
                    assert 'network' not in str(e)
                else:
                    raise AssertionError('an unwritable cache should fail')
        with mock.patch('urllib.request.urlopen', _fake_release(data, status=404)):
            try:
                datasets.fetch_group_iec('mmp360', data_dir=tmp)
            except OSError as e:
                assert 'not published' in str(e) and 'fetch_hierarchy' in str(e)
            else:
                raise AssertionError('a 404 should fail')
    _with_asset(run)


def test_hcp_example_loads_with_its_terms():
    ex = datasets.load_hcp_example()
    assert [r.shape for r in ex['runs']] == [(1200, 360), (1200, 360)] and ex['tr'] == 0.72
    assert ex['names'][0].startswith('R_') and ex['names'][180].startswith('L_')
    assert 'Open Access Data Use Terms' in ex['terms']
    assert all(np.isfinite(r).all() for r in ex['runs'])


def test_mmp360_vertices_map_every_area_to_its_hemisphere():
    v = datasets.load_mmp360_vertices()
    assert v['left'].shape == (32492,) and v['right'].shape == (32492,)
    assert set(np.unique(v['right'][v['right'] > 0])) == set(range(1, 181))     # right areas first
    assert set(np.unique(v['left'][v['left'] > 0])) == set(range(181, 361))
    assert v['names'] == datasets.load_hcp_example()['names']                   # one order for the scan and the map


def test_load_paper_iec_reads_the_published_matrix_and_refuses_a_bad_copy():
    import iec
    M = datasets.load_paper_iec()
    assert M.shape == (360, 360) and np.all(np.diag(M) == 0) and np.isfinite(M).all()
    # its pinned levels are the published hierarchy, so the order is right hemisphere first, as the tables
    h = datasets.fetch_hierarchy('mmp360')
    levels = iec.hierarchy_levels(M, atlas='mmp360')
    assert np.allclose(levels, np.asarray(h['level_published'], float), atol=1e-9)
    name = 'hcp_mmp360_release_iec.npz'
    with np.load(os.path.join(datasets._MAPS_DIR, name), allow_pickle=False) as z:
        stored = {k: z[k] for k in z.files}
    real = datasets._MAPS_DIR
    with tempfile.TemporaryDirectory() as tmp:
        datasets._MAPS_DIR = tmp
        try:
            try:
                datasets.load_paper_iec()
                raise AssertionError('a missing file was read')
            except FileNotFoundError as e:
                assert 'no published group iEC' in str(e)
            for change, word in (({'order': np.array('left hemisphere first')}, 'right hemisphere first'),
                                 ({'iec': stored['iec'] * 1.001}, 'checksum')):
                np.savez(os.path.join(tmp, name), **dict(stored, **change))
                try:
                    datasets.load_paper_iec()
                    raise AssertionError(f'{word}: not refused')
                except ValueError as e:
                    assert word in str(e), str(e)
        finally:
            datasets._MAPS_DIR = real
