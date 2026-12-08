"""Tests for iec.prepare against the paper's MATLAB steps written out by hand, for surface and volume inputs."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from iec.prepare import parcel_series  # noqa: E402


def matlab_way(X, lab, keys):
    """ts = zscore(cdata, 0, 2) over time per grayordinate (sigma 0 -> 1); BOLD(roi, :) = mean(ts(atlas == roi, :), 1)."""
    mu, sd = X.mean(0), X.std(0, ddof=1)
    sd = np.where(sd == 0, 1.0, sd)
    Z = (X - mu) / sd
    return np.column_stack([Z[:, lab == k].mean(1) for k in keys])


def test_matches_the_paper_steps():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((120, 50)) * rng.uniform(0.2, 5.0, 50) + rng.uniform(-3, 3, 50)
    lab = rng.integers(0, 6, 50)
    lab[:6] = np.arange(6)  # every key present, 0 = unassigned
    P, keys = parcel_series(X, lab)
    assert keys.tolist() == [1, 2, 3, 4, 5]
    assert np.allclose(P, matlab_way(X, lab, keys))


def test_constant_grayordinate_becomes_zeros():
    X = np.random.default_rng(1).standard_normal((40, 4))
    X[:, 1] = 7.0
    P, _ = parcel_series(X, np.array([1, 1, 2, 2]))
    z0 = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std(ddof=1)
    assert np.allclose(P[:, 0], z0 / 2)  # the constant grayordinate contributes zeros, as MATLAB's zscore gives
    assert np.all(np.isfinite(P))


def test_order_changes_the_signal():
    """Averaging first lets the loud vertex dominate; z-scoring first weights both equally."""
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal(500), rng.standard_normal(500)
    X = np.column_stack([10 * a, b])
    zfirst, _ = parcel_series(X, np.array([1, 1]))
    afirst, _ = parcel_series(X, np.array([1, 1]), zscore_vertices=False)
    assert abs(np.corrcoef(afirst[:, 0], a)[0, 1]) > 0.99
    assert abs(np.corrcoef(zfirst[:, 0], a)[0, 1]) < 0.8


def test_explicit_keys_and_missing_parcel():
    X = np.random.default_rng(3).standard_normal((30, 6))
    lab = np.array([3, 3, 9, 9, 0, 3])
    P, keys = parcel_series(X, lab, keys=[9, 3])
    ref = matlab_way(X, lab, [9, 3])
    assert keys.tolist() == [9, 3] and np.allclose(P, ref)
    try:
        parcel_series(X, lab, keys=[3, 4])
        raise AssertionError('a parcel with no grayordinates must raise')
    except ValueError:
        pass


def _cifti_pair(folder):
    """A dlabel and a dtseries on the same grayordinates: 10 vertices per hemisphere (keys 1-2 left, 3-4 right) and
    an 8-voxel volume structure (key 5), as in a combined cortex + subcortex atlas."""
    import nibabel as nib
    from nibabel import cifti2
    left = cifti2.BrainModelAxis.from_surface(np.arange(10), 20, 'CortexLeft')
    right = cifti2.BrainModelAxis.from_surface(np.arange(10), 20, 'CortexRight')
    left.affine, left.volume_shape = np.eye(4), (2, 2, 2)
    bm = left + right + cifti2.BrainModelAxis.from_mask(np.ones((2, 2, 2), bool), name='thalamus_left', affine=np.eye(4))
    lab = np.r_[np.repeat([1, 2], 5), np.repeat([3, 4], 5), np.full(8, 5)].astype(np.float32)
    table = cifti2.LabelAxis(['labels'], {k: (f'parcel{k}', (1.0, 1.0, 1.0, 1.0)) for k in range(6)})
    dl, dt = os.path.join(folder, 'atlas.dlabel.nii'), os.path.join(folder, 'run.dtseries.nii')
    nib.save(nib.Cifti2Image(lab[None, :], header=(table, bm)), dl)
    X = np.random.default_rng(0).standard_normal((40, len(lab))).astype(np.float32)
    nib.save(nib.Cifti2Image(X, header=(cifti2.SeriesAxis(0, 0.72, 40), bm)), dt)
    return dl, dt


def test_parcellate_run_cuts_the_subcortex():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    import tempfile
    from iec.prepare import parcellate_run
    with tempfile.TemporaryDirectory() as tmp:
        dl, dt = _cifti_pair(tmp)
        P, keys, names = parcellate_run(dt, dl)
        assert list(keys) == [1, 2, 3, 4] and names == ['parcel1', 'parcel2', 'parcel3', 'parcel4'] and P.shape == (40, 4)
        try:
            parcellate_run(dt, dl, cortex_only=False)
        except TypeError as e:
            assert 'cortex_only' in str(e), str(e)
        else:
            raise AssertionError('an unknown argument ran')


def _cifti_files(folder, dt_vertices, dl_vertices, dt_mesh=20, dl_mesh=20, dl_subcortex=True, dl_hemis=('L', 'R'),
                 dl_right_first=False):
    """A dtseries on dt_vertices per hemisphere plus an 8-voxel structure, and a dlabel on dl_vertices per hemisphere
    (plus the voxels when dl_subcortex). Keys follow the vertex number, so any two vertex sets agree: 1 and 2 left
    (vertex below 5 or not), 3 and 4 right, 5 the voxels."""
    import nibabel as nib
    from nibabel import cifti2

    def axis(vertices, mesh, hemis, subcortex, right_first=False):
        order = ('CortexRight', 'CortexLeft') if right_first else ('CortexLeft', 'CortexRight')
        parts = [cifti2.BrainModelAxis.from_surface(np.asarray(vertices), mesh, h) for h in order if h[6] in hemis]
        parts[0].affine, parts[0].volume_shape = np.eye(4), (2, 2, 2)
        if subcortex:
            parts.append(cifti2.BrainModelAxis.from_mask(np.ones((2, 2, 2), bool), name='thalamus_left',
                                                         affine=np.eye(4)))
        bm = parts[0]
        for p in parts[1:]:
            bm = bm + p
        return bm

    def keys(vertices, hemis, subcortex, right_first=False):
        v = np.asarray(vertices)
        left = [np.where(v < 5, 1, 2) for h in 'L' if h in hemis]
        right = [np.where(v < 5, 3, 4) for h in 'R' if h in hemis]
        out = right + left if right_first else left + right
        return np.concatenate(out + ([np.full(8, 5)] if subcortex else [])).astype(np.float32)

    table = cifti2.LabelAxis(['labels'], {k: (f'parcel{k}', (1.0, 1.0, 1.0, 1.0)) for k in range(6)})
    dl, dt = os.path.join(folder, 'atlas.dlabel.nii'), os.path.join(folder, 'run.dtseries.nii')
    nib.save(nib.Cifti2Image(keys(dl_vertices, dl_hemis, dl_subcortex, dl_right_first)[None, :],
                             header=(table, axis(dl_vertices, dl_mesh, dl_hemis, dl_subcortex, dl_right_first))), dl)
    bm = axis(dt_vertices, dt_mesh, ('L', 'R'), True)
    X = np.random.default_rng(1).standard_normal((40, len(bm))).astype(np.float32)
    nib.save(nib.Cifti2Image(X, header=(cifti2.SeriesAxis(0, 0.72, 40), bm)), dt)
    return dl, dt


def test_parcellate_run_takes_a_cortex_only_dlabel():
    """The Glasser dlabel as released holds the cortex only (59,412 grayordinates), the HCP dtseries also the subcortex
    (91,282): the cortex is matched by hemisphere and vertex, with the same series as a dlabel on the dtseries' own
    grayordinates. A dlabel on the whole mesh (medial wall included) gives them too."""
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    import tempfile
    from iec.prepare import parcellate_run
    verts = np.arange(10)
    with tempfile.TemporaryDirectory() as tmp:
        same = parcellate_run(*_cifti_files(tmp, verts, verts)[::-1])
    for dl_vertices, subcortex, right_first in ((verts, False, False), (np.arange(20), False, False),
                                                (np.arange(20), True, False), (verts, False, True)):
        with tempfile.TemporaryDirectory() as tmp:
            P, keys, names = parcellate_run(*_cifti_files(tmp, verts, dl_vertices, dl_subcortex=subcortex,
                                                          dl_right_first=right_first)[::-1])
        assert list(keys) == [1, 2, 3, 4] and names == ['parcel1', 'parcel2', 'parcel3', 'parcel4']
        assert np.array_equal(P, same[0]), (len(dl_vertices), subcortex, right_first)


def test_parcellate_run_leaves_unlisted_vertices_out():
    """A dtseries on the whole mesh (medial wall included) with a dlabel that lists only part of it: the vertices the
    dlabel does not list belong to no parcel."""
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    import tempfile
    from iec.prepare import load_dtseries, parcel_series, parcellate_run
    full, part = np.arange(20), np.arange(10)
    with tempfile.TemporaryDirectory() as tmp:
        dl, dt = _cifti_files(tmp, full, part, dl_subcortex=False)
        P, keys, _ = parcellate_run(dt, dl)
        X, _ = load_dtseries(dt)
    v = np.r_[full, full]
    lab = np.r_[np.where(v[:20] < 5, 1, 2), np.where(v[20:] < 5, 3, 4)]
    lab[np.r_[full, full] >= 10] = 0
    expected, _ = parcel_series(X, np.r_[lab, np.zeros(8, int)])
    assert list(keys) == [1, 2, 3, 4] and np.array_equal(P, expected)


def test_parcellate_run_refuses_a_dlabel_that_does_not_fit():
    try:
        import nibabel  # noqa: F401
    except ImportError:
        print('skip: nibabel not installed')
        return
    import tempfile
    from iec.prepare import parcellate_run
    verts = np.arange(10)
    for kw, words in ((dict(dl_mesh=30, dl_subcortex=False), 'different meshes'),
                      (dict(dl_hemis=('L',), dl_subcortex=False), 'has none')):
        with tempfile.TemporaryDirectory() as tmp:
            dl, dt = _cifti_files(tmp, verts, verts, **kw)
            try:
                parcellate_run(dt, dl)
            except ValueError as e:
                assert words in str(e), str(e)
            else:
                raise AssertionError(f'a dlabel that does not fit ran: {kw}')

