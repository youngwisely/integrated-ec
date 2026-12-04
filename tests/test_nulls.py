import numpy as np

from iec.nulls import (apply_rows, distance_plan, distance_shuffle, moran_basis, moran_i, moran_surrogates,
                       pair_shuffle, sphere_centroids, spin_permutations)


def _points(n=40, seed=1):
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2))
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return xy, D, rng


def _matrix(n=15, seed=0):
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((n, n))
    np.fill_diagonal(C, 0.0)
    return C


def test_moran_keeps_mean_variance_and_moran_i():
    xy, D, rng = _points()
    x = xy[:, 0] + 0.1 * rng.standard_normal(len(xy))
    V = moran_basis(D)
    assert np.allclose(V @ (V.T @ (x - x.mean())), x - x.mean(), atol=1e-8)  # the basis spans the centred maps
    S = moran_surrogates(x, V, 20, seed=2)
    assert S.shape == (20, len(x))
    assert np.allclose(S.mean(1), x.mean()) and np.allclose(S.var(1), x.var())
    mi = moran_i(x, D)
    assert all(abs(moran_i(s, D) - mi) < 1e-8 for s in S)
    assert not np.allclose(S[0], x)


def test_moran_takes_distance_or_basis_and_is_seeded():
    xy, D, _ = _points()
    x = xy[:, 1]
    a = moran_surrogates(x, D, 5, seed=3)
    assert np.allclose(a, moran_surrogates(x, moran_basis(D), 5, seed=3))
    assert not np.allclose(a, moran_surrogates(x, D, 5, seed=4))


def test_pair_shuffle_keeps_symmetric_part_antisymmetry_and_abs_values():
    C = _matrix()
    P = pair_shuffle(C, seed=0)
    assert np.allclose(P + P.T, C + C.T)
    A, B = (C - C.T) / 2, (P - P.T) / 2
    iu = np.triu_indices(len(C), 1)
    assert np.allclose(np.sort(np.abs(B[iu])), np.sort(np.abs(A[iu])))
    assert np.allclose(np.diag(P), np.diag(C))
    assert not np.allclose(B, A)


def test_pair_shuffle_stays_within_strata():
    C = _matrix()
    n = len(C)
    _, D, _ = _points(n)
    iu = np.triu_indices(n, 1)
    edges = np.quantile(D[iu], np.linspace(0, 1, 5))[1:-1]
    lab = np.digitize(D[iu], edges)
    P = pair_shuffle(C, seed=1, strata=lab)
    a, b = ((C - C.T) / 2)[iu], ((P - P.T) / 2)[iu]
    for k in np.unique(lab):
        assert np.allclose(np.sort(np.abs(a[lab == k])), np.sort(np.abs(b[lab == k])))
    L = np.zeros((n, n), int)
    L[iu] = lab
    assert np.allclose(pair_shuffle(C, seed=1, strata=L), P)  # matrix labels read the same as the vector


def test_pair_shuffle_is_seeded():
    C = _matrix()
    assert np.allclose(pair_shuffle(C, seed=5), pair_shuffle(C, seed=5))
    assert not np.allclose(pair_shuffle(C, seed=5), pair_shuffle(C, seed=6))


def test_distance_shuffle_keeps_bins_per_source():
    C = _matrix(20)
    n = len(C)
    _, D, _ = _points(n, seed=2)
    bins = 4
    X, R = distance_shuffle(C, D, bins, seed=0)
    assert np.array_equal(np.diag(R), np.arange(n))
    for j in range(n):
        t = np.flatnonzero(np.arange(n) != j)
        order = t[np.argsort(D[t, j], kind='stable')]
        rb = (bins * np.arange(n - 1)) // (n - 1)
        for k in range(bins):
            idx = order[rb == k]
            assert set(R[idx, j]) == set(idx)  # each target draws from its own bin
            assert np.allclose(np.sort(X[idx, j]), np.sort(C[idx, j]))
    assert np.allclose(apply_rows(C, R), X)
    assert not np.allclose(X, C)


def test_distance_shuffle_is_seeded_and_reusable():
    C = _matrix(20)
    _, D, _ = _points(20, seed=2)
    X1, R1 = distance_shuffle(C, D, 5, seed=7)
    X2, R2 = distance_shuffle(C, D, 5, seed=7)
    assert np.array_equal(R1, R2) and np.allclose(X1, X2)
    assert not np.array_equal(R1, distance_shuffle(C, D, 5, seed=8)[1])
    Y = _matrix(20, seed=9)
    assert np.allclose(apply_rows(Y, R1), np.take_along_axis(Y, R1, axis=0))


def test_moran_basis_spans_centred_maps_on_a_regular_grid():
    g = np.arange(6.0)
    xy = np.array([(a, b) for a in g for b in g])  # many duplicated distances, repeated eigenvalues
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    n = len(xy)
    V = moran_basis(D)
    assert V.shape == (n, n - 1)
    assert np.allclose(V.T @ V, np.eye(n - 1), atol=1e-10) and np.allclose(V.sum(0), 0, atol=1e-10)
    x = np.random.default_rng(0).standard_normal(n)
    assert np.allclose(V @ (V.T @ (x - x.mean())), x - x.mean(), atol=1e-10)
    S = moran_surrogates(x, V, 30, seed=1)
    assert np.allclose(S.mean(1), x.mean()) and np.allclose(S.var(1), x.var(), rtol=1e-12, atol=1e-12)
    mi = moran_i(x, D)
    assert all(abs(moran_i(s, D) - mi) < 1e-10 for s in S)


def test_pair_shuffle_breaks_index_ordered_hierarchy():
    n = 60
    rng = np.random.default_rng(3)
    C = rng.random((n, n))
    iu = np.triu_indices(n, 1)
    A = np.zeros((n, n))
    A[iu] = rng.random(len(iu[0])) + 0.1
    C = (C + C.T) / 2 + A - A.T  # every upper-triangle A_ij > 0
    P = pair_shuffle(C, seed=4)
    a, b = ((C - C.T) / 2)[iu], ((P - P.T) / 2)[iu]
    m = len(a)
    k = int((b > 0).sum())
    assert abs(k - m / 2) < 4 * np.sqrt(m / 4)  # fair coin within four binomial SDs
    assert np.allclose(np.sort(np.abs(b)), np.sort(np.abs(a)))
    assert np.allclose(P + P.T, C + C.T)


def test_pair_shuffle_rejects_non_finite_strata():
    C = _matrix()
    lab = np.zeros(len(np.triu_indices(len(C), 1)[0]))
    lab[3] = np.nan
    for bad in (lab, np.where(np.arange(len(lab)) == 5, np.inf, 0.0)):
        try:
            pair_shuffle(C, seed=0, strata=bad)
        except ValueError:
            continue
        raise AssertionError('non-finite strata should raise')


def test_distance_plan_reuse_matches_and_keeps_bins():
    C = _matrix(20)
    n = len(C)
    _, D, _ = _points(n, seed=2)
    bins = 4
    plan = distance_plan(D, bins)
    rb = (bins * np.arange(n - 1)) // (n - 1)
    for seed in range(5):
        X, R = distance_shuffle(C, D, bins, seed=seed)
        X2, R2 = distance_shuffle(C, None, None, seed=seed, plan=plan)
        assert np.array_equal(R, R2) and np.allclose(X, X2)
        assert np.array_equal(np.diag(R), np.arange(n))
        for j in range(n):
            t = np.flatnonzero(np.arange(n) != j)
            order = t[np.argsort(D[t, j], kind='stable')]
            assert np.array_equal(plan['order'][:, j], order)
            for k in range(bins):
                idx = order[rb == k]
                assert sorted(R[idx, j]) == sorted(idx)  # a permutation within the bin


# ---------------------------------------------------------------- spin test

import os
import shutil
import tempfile


def _fibonacci(n):
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z ** 2)
    t = np.pi * (1 + 5 ** 0.5) * i
    return np.column_stack([r * np.cos(t), r * np.sin(t), z])


def _sphere_atlas(k=12, nv=500):
    """A left sphere cut into k parcels, the right sphere its mirror image (x -> -x). Right parcels take keys 1..k
    and left parcels k+1..2k, so the hemisphere cannot be read from the key; vertices near the left pole of the
    left sphere (and their mirror) are medial wall, key 0."""
    xyz = _fibonacci(nv)
    seeds = _fibonacci(k) @ np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])  # tilt, so no seed sits on a pole
    lab = np.argmin(((xyz[:, None] - seeds[None]) ** 2).sum(-1), axis=1) + 1
    lab[xyz[:, 0] < -0.95] = 0
    mirror = xyz * [-1, 1, 1]
    return {'L': xyz, 'R': mirror}, {'L': np.where(lab > 0, lab + k, 0), 'R': lab}


def _write_atlas(folder, coords, labels, n_volume=0):
    """Write the GIFTI spheres and a CIFTI dlabel; n_volume > 0 adds a volume structure with keys 1..n_volume and
    shifts every cortical key by n_volume, as in a Glasser plus Tian S2 file."""
    import nibabel as nib
    paths = []
    for h in ('L', 'R'):
        d = nib.gifti.GiftiDataArray(coords[h].astype(np.float32), intent='NIFTI_INTENT_POINTSET',
                                     datatype='NIFTI_TYPE_FLOAT32')
        p = os.path.join(folder, f'{h}.sphere.surf.gii')
        nib.save(nib.gifti.GiftiImage(darrays=[d]), p)
        paths.append(p)
    parts, data = [], []
    if n_volume:
        mask = np.zeros((4, 4, 2), dtype=bool)
        mask.flat[:n_volume] = True
        parts.append(nib.cifti2.BrainModelAxis.from_mask(mask, name='thalamus_left', affine=np.eye(4)))
        data.append(np.arange(1, n_volume + 1))
    for h, s in (('L', 'CortexLeft'), ('R', 'CortexRight')):
        v = np.flatnonzero(labels[h] > 0)
        parts.append(nib.cifti2.BrainModelAxis.from_surface(v, len(labels[h]), s))
        data.append(labels[h][v] + n_volume)
    bm = parts[0]
    for p in parts[1:]:
        bm = bm + p
    data = np.concatenate(data)
    table = {0: ('???', (0, 0, 0, 0))}
    table.update({int(k): (f'area_{k}', (1, 0, 0, 1)) for k in np.unique(data)})
    head = nib.cifti2.Cifti2Header.from_axes((nib.cifti2.LabelAxis(['parcels'], [table]), bm))
    img = nib.Cifti2Image(data[None].astype(np.float32), head)
    img.nifti_header.set_intent('ConnDenseLabel')
    path = os.path.join(folder, f'atlas{n_volume}.dlabel.nii')
    nib.save(img, path)
    return path, paths


def _nibabel():
    try:
        import nibabel  # noqa: F401
        return True
    except ImportError:
        print('      (nibabel not installed; skipped)')
        return False


def test_sphere_centroids_key_order_hemisphere_and_volume_labels():
    if not _nibabel():
        return
    tmp = tempfile.mkdtemp()
    try:
        k = 12
        coords, labels = _sphere_atlas(k)
        dl, spheres = _write_atlas(tmp, coords, labels)
        cen, hemi, keys = sphere_centroids(dl, spheres)
        assert (keys == np.arange(1, 2 * k + 1)).all()
        assert (hemi[:k] == 'R').all() and (hemi[k:] == 'L').all()  # read from the vertices, not the key or name
        assert np.allclose(np.linalg.norm(cen, axis=1), 1)
        assert np.allclose(cen[:k], cen[k:] * [-1, 1, 1])  # right parcels are the mirror of the left ones
        lab = labels['L']
        v = coords['L'][lab == k + 3].mean(0)
        assert np.allclose(cen[k + 2], v / np.linalg.norm(v))

        dl32, spheres = _write_atlas(tmp, coords, labels, n_volume=32)
        cen32, hemi32, keys32 = sphere_centroids(dl32, spheres)
        assert (keys32 == keys + 32).all() and (hemi32 == hemi).all() and np.allclose(cen32, cen)

        bad = {'L': labels['L'].copy(), 'R': labels['R'].copy()}
        bad['L'][bad['L'] == k + 1] = 1  # key 1 now has vertices on both sides
        dlb, spheres = _write_atlas(tmp, coords, bad)
        try:
            sphere_centroids(dlb, spheres)
            raise AssertionError('a key in both hemispheres was not caught')
        except ValueError as e:
            assert 'both hemispheres' in str(e)
    finally:
        shutil.rmtree(tmp)


def _spin_case(k=40):
    left = _fibonacci(k)
    left = left[left[:, 0] > -0.9]
    cen = np.vstack([left, left * [-1, 1, 1]])
    m = len(left)
    return cen, np.array(['L'] * m + ['R'] * m), m


def test_spin_permutations_keep_hemispheres_and_mirror():
    cen, hemi, m = _spin_case()
    perms = spin_permutations(cen, hemi, 30, seed=4)
    assert perms.shape == (30, 2 * m) and perms.dtype == np.int64
    for p in perms:
        assert (np.sort(p) == np.arange(2 * m)).all()
        assert (p[:m] < m).all() and (p[m:] >= m).all()  # no parcel crosses hemispheres
        assert (p[m:] == p[:m] + m).all()  # the right draw is the mirror of the left one
    assert sum((p == np.arange(2 * m)).all() for p in perms) < 3
    assert (spin_permutations(cen, hemi, 5, seed=4) == perms[:5]).all()
    assert not (spin_permutations(cen, hemi, 5, seed=5) == perms[:5]).all()


def test_spin_keeps_smoothness_better_than_random():
    cen, hemi, m = _spin_case(80)
    D = np.sqrt(((cen[:, None] - cen[None]) ** 2).sum(-1))
    x = cen[:, 2] + 0.5 * cen[:, 1]  # a smooth map
    mi = moran_i(x, D)
    spun = np.array([moran_i(x[p], D) for p in spin_permutations(cen, hemi, 50, seed=1)])
    rng = np.random.default_rng(1)
    shuffled = np.array([moran_i(x[rng.permutation(len(x))], D) for _ in range(50)])
    assert spun.mean() > shuffled.mean() + 0.5 * (mi - shuffled.mean())
    assert np.median(spun) > np.percentile(shuffled, 95)


def test_moran_surrogates_refuse_a_nan_region():
    _, D, rng = _points()
    x = rng.normal(size=len(D))
    x[5] = np.nan
    try:
        moran_surrogates(x, D, 3, seed=0)
    except ValueError as e:
        assert '[5]' in str(e) and 'drop' in str(e)
    else:
        raise AssertionError('a NaN region should raise')


def test_spin_permutations_check_region_names_when_given():
    rng = np.random.default_rng(7)
    cen = rng.normal(size=(8, 3))
    cen /= np.linalg.norm(cen, axis=1, keepdims=True)
    hemi = np.array(['L'] * 4 + ['R'] * 4)
    names = np.array(['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'])
    base = spin_permutations(cen, hemi, 5, seed=1)
    assert np.array_equal(spin_permutations(cen, hemi, 5, seed=1, names=names, map_names=list(names)), base)
    for bad, words in ((names[[1, 0, 2, 3, 4, 5, 6, 7]], ["(0, 'a', 'b')", 'order']), (names[:7], ['7 against 8'])):
        try:
            spin_permutations(cen, hemi, 5, seed=1, names=names, map_names=bad)
        except ValueError as e:
            assert all(w in str(e) for w in words), str(e)
        else:
            raise AssertionError('mismatched names should raise')
    try:
        spin_permutations(cen, hemi, 5, seed=1, names=names)
    except ValueError as e:
        assert 'both' in str(e)
    else:
        raise AssertionError('names without map_names should raise')
