"""Null models for comparing iEC maps and directions.

Rows are targets and columns are sources (C[t, s] is s -> t). Every function that draws takes a required seed, so a
draw is reproducible and never touches a global random state.

Four nulls, each for its own question:

- `moran_surrogates` (maps). Moran spectral randomisation, singleton method: random sign flips of a map's
  coefficients on the eigenvectors of the doubly centred inverse-distance matrix. It keeps the mean, the variance
  and Moran's I exactly and breaks where the values sit. Use it to ask whether two cortical maps match beyond what
  their shared spatial smoothness gives by chance.
- `pair_shuffle` (direction). Permutes the antisymmetric part A over node pairs, moving A_ij and A_ji together so
  A_ji = -A_ij still holds, optionally only within strata (for example distance deciles), and flips each pair's
  orientation with a fair coin. It keeps the symmetric part and the multiset of |A| (within each stratum) and breaks
  which pair carries which direction, including any ordering tied to node index. Use it to ask
  whether direction is organised beyond its magnitude distribution. A degree-preserving rewiring does not answer
  this question: it does not test asymmetry.
- `distance_shuffle` (wiring). Within each source, swaps its outgoing weights among targets in the same distance
  bin. It keeps each source's weights and their distance profile and breaks which target gets which weight at a
  given distance. Use it to ask whether a result follows from the distance rule alone. It returns the row-index
  map, so one draw can be applied to several matrices with `apply_rows`. For many draws, build the bins once with
  `distance_plan` and pass it as `plan`.
- `spin_permutations` (maps on the cortical sphere). Rotates the parcel centroids on the sphere, the left
  hemisphere by a random rotation and the right by its mirror image, and gives each parcel the value of the rotated
  parcel matched to it. It keeps the map's values and its spatial layout up to the rotation and breaks its
  alignment with the other map. Use it for parcellated cortical maps when the sphere is at hand; `sphere_centroids`
  reads the centroids from a CIFTI dlabel and the fs_LR sphere surfaces.
"""
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment

__all__ = ['moran_basis', 'moran_surrogates', 'moran_i', 'pair_shuffle', 'distance_plan', 'distance_shuffle',
           'apply_rows', 'sphere_centroids', 'spin_permutations']


def _inverse_distance(D):
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError('D must be a square distance matrix')
    with np.errstate(divide='ignore'):
        W = np.where(D > 0, 1.0 / D, 0.0)
    np.fill_diagonal(W, 0.0)
    return W


def moran_basis(D):
    """n x (n - 1) orthonormal eigenvectors of the inverse-distance matrix restricted to the centred maps.

    Q is an orthonormal basis of the complement of the ones vector and Q'WQ = U diag(w) U'; the basis is QU. It
    spans every centred map, even when the geometry is regular and some eigenvalues are zero or repeated, and it
    diagonalises the Moran quadratic form, so sign flips keep the variance and Moran's I exactly.
    """
    W = _inverse_distance(D)
    W = (W + W.T) / 2
    Q = null_space(np.ones((1, len(W))))
    _, U = np.linalg.eigh(Q.T @ W @ Q)
    return Q @ U


def moran_surrogates(x, D_or_basis, n, seed):
    """n surrogate maps of x, one per row, by random sign flips of its coefficients on the Moran basis.

    The second argument is a square distance matrix, or the basis from `moran_basis` (n nodes x n - 1 columns) to reuse one eigendecomposition across maps. Each surrogate has the mean, variance and Moran's I of x. x must be finite:
    a NaN region raises, so drop it from x and the distance matrix first.
    """
    M = np.asarray(D_or_basis, dtype=float)
    V = moran_basis(M) if M.ndim == 2 and M.shape[0] == M.shape[1] else M
    x = np.asarray(x, dtype=float)
    if V.ndim != 2 or x.shape != (V.shape[0],):
        raise ValueError('x must be a vector with one value per node')
    if not np.all(np.isfinite(x)):
        raise ValueError(f'x has NaN or inf at regions {np.flatnonzero(~np.isfinite(x)).tolist()}; drop those regions '
                         f'from x and from the distance matrix first')
    mu = x.mean()
    c = V.T @ (x - mu)
    rng = np.random.default_rng(seed)
    S = rng.choice([-1.0, 1.0], size=(int(n), len(c)))
    return mu + (S * c) @ V.T


def moran_i(x, D):
    """Moran's I of map x under inverse-distance weights."""
    W = _inverse_distance(D)
    z = np.asarray(x, dtype=float) - np.mean(x)
    return float(len(z) / W.sum() * (z @ W @ z) / (z @ z))


def pair_shuffle(C, seed, strata=None):
    """C with its antisymmetric part permuted over node pairs; the symmetric part is kept.

    C = S + A with S = (C + C')/2 and A = (C - C')/2. The upper-triangle values A_ij (i < j) are permuted, within
    each stratum if `strata` is given, each moved value gets an independent random sign, and A_ji is set to -A_ij.
    The sign flip matters: without it a matrix whose upper triangle is all positive (a hierarchy in index order)
    would stay all positive under the null. `strata` is an n x n matrix of pair labels (read from its upper
    triangle) or a vector with one label per upper-triangle pair in np.triu_indices order; labels must be finite.
    The diagonal of C is kept.
    """
    C = np.asarray(C.toarray() if hasattr(C, 'toarray') else C, dtype=float)
    n = C.shape[0]
    iu = np.triu_indices(n, 1)
    S = (C + C.T) / 2
    A = (C - C.T) / 2
    a = A[iu]
    if strata is None:
        lab = np.zeros(len(a), int)
    else:
        lab = np.asarray(strata)
        lab = lab[iu] if lab.ndim == 2 else lab
        if lab.shape != a.shape:
            raise ValueError('strata must be n x n or have one label per upper-triangle pair')
        if lab.dtype.kind in 'fc' and not np.all(np.isfinite(lab)):
            raise ValueError('strata labels must be finite (NaN never equals itself, so its pairs would be skipped)')
    rng = np.random.default_rng(seed)
    out = a.copy()
    for k in np.unique(lab):
        idx = np.flatnonzero(lab == k)
        out[idx] = a[idx][rng.permutation(len(idx))]
    out *= rng.choice([-1.0, 1.0], size=len(out))
    P = np.zeros_like(A)
    P[iu] = out
    return S + P - P.T


def distance_plan(dist, bins):
    """Precompute the distance bins for `distance_shuffle`, to reuse across draws.

    Returns a dict with 'order', (n - 1) x n where column j holds source j's targets (i != j) in ascending distance
    (stable sort), and 'rank_bin', the bin of each rank r: bins * r // (n - 1).
    """
    dist = np.asarray(dist, dtype=float)
    n = dist.shape[0]
    if dist.ndim != 2 or dist.shape != (n, n):
        raise ValueError('dist must be square')
    bins = int(bins)
    if not 1 <= bins <= n - 1:
        raise ValueError('bins must be between 1 and n - 1')
    d = dist.copy()
    np.fill_diagonal(d, -np.inf)  # the source itself sorts first and is dropped
    order = np.argsort(d, axis=0, kind='stable')[1:]
    rank_bin = (bins * np.arange(n - 1)) // (n - 1)
    return {'n': n, 'bins': bins, 'order': order, 'rank_bin': rank_bin}


def distance_shuffle(C, dist, bins, seed, plan=None):
    """Shuffle each source's weights among targets in the same distance bin.

    For each source j (a column), its targets are ranked by distance and cut into `bins` equal-rank bins
    (bin of rank r is bins * r // (n - 1)); the weights inside each bin are permuted. The diagonal stays put.
    Returns (C_shuffled, R), where R is the row-index map: C_shuffled[i, j] = C[R[i, j], j]. Apply the same draw to
    another matrix with `apply_rows(X, R)`. Pass `plan=distance_plan(dist, bins)` to skip rebuilding the bins on
    every draw (dist and bins are then not read).
    """
    C = np.asarray(C, dtype=float)
    n = C.shape[0]
    if plan is None:
        dist = np.asarray(dist, dtype=float)
        if C.shape != (n, n) or dist.shape != (n, n):
            raise ValueError('C and dist must be square and the same shape')
        plan = distance_plan(dist, bins)
    elif C.shape != (n, n) or plan['n'] != n:
        raise ValueError('C must be square and match the plan')
    order, rank_bin = plan['order'], plan['rank_bin']
    rng = np.random.default_rng(seed)
    # Sorting by bin + a uniform key in [0, 1) keeps each bin in its own rank slots and permutes it at random.
    pos = np.argsort(rank_bin[:, None] + rng.random((n - 1, n)), axis=0)
    cols = np.arange(n)
    R = np.tile(np.arange(n)[:, None], (1, n))
    R[order, cols] = np.take_along_axis(order, pos, axis=0)
    return apply_rows(C, R), R


def apply_rows(X, R):
    """X_shuffled[i, j] = X[R[i, j], j], to apply one `distance_shuffle` draw to another matrix."""
    return np.take_along_axis(np.asarray(X), R, axis=0)


# ---------------------------------------------------------------- spin test on the sphere

_CORTEX = {'CIFTI_STRUCTURE_CORTEX_LEFT': 'L', 'CIFTI_STRUCTURE_CORTEX_RIGHT': 'R'}
_MIRROR = np.diag([-1.0, 1.0, 1.0])  # reflection across the midline, x -> -x


def _sphere_coords(path):
    import nibabel as nib
    g = nib.load(str(path))
    for d in g.darrays:
        if d.intent == nib.nifti1.intent_codes['NIFTI_INTENT_POINTSET']:
            return np.asarray(d.data, dtype=float)
    return np.asarray(g.darrays[0].data, dtype=float)


def sphere_centroids(dlabel_path, sphere_paths):
    """Parcel centroids on the unit sphere, from a CIFTI dlabel and the two fs_LR sphere surfaces.

    sphere_paths is (left sphere, right sphere), GIFTI surfaces with as many vertices as the dlabel's cortical
    structures (32k for fs_LR 32k) and centred on the origin. Returns (centroids, hemi, keys): centroids P x 3, the
    mean of each parcel's sphere vertices scaled back to unit length; hemi (P,) of 'L' or 'R'; keys (P,) int. Rows
    are the dlabel's cortical keys in ascending order. Each key's hemisphere is the brain structure its vertices sit
    on (CIFTI_STRUCTURE_CORTEX_LEFT or _RIGHT), never its name; a key with vertices in both hemispheres raises.
    Volume (subcortical) labels have no vertex and are left out, so a Glasser plus Tian S2 file gives the 360
    cortical areas. Needs nibabel (the 'cifti' extra).
    """
    import nibabel as nib
    img = nib.load(str(dlabel_path))
    data = np.asarray(img.get_fdata()).reshape(-1).astype(np.int64)
    spheres = dict(zip(('L', 'R'), sphere_paths))
    xyz, lab, side = [], [], []
    for name, slc, bm in img.header.get_axis(1).iter_structures():
        h = _CORTEX.get(name)
        if h is None:
            continue
        c = _sphere_coords(spheres[h])
        if len(c) != int(bm.nvertices[name]):
            raise ValueError(f'{h} sphere has {len(c)} vertices, the dlabel {int(bm.nvertices[name])}')
        n = np.linalg.norm(c, axis=1, keepdims=True)
        xyz.append((c / np.where(n > 0, n, 1.0))[np.asarray(bm.vertex)])
        lab.append(data[slc])
        side.append(np.full(len(lab[-1]), h))
    if len(side) != 2:
        raise ValueError(f'{dlabel_path}: needs both cortical hemispheres')
    xyz, lab, side = np.vstack(xyz), np.concatenate(lab), np.concatenate(side)
    keys = np.array(sorted(k for k in np.unique(lab) if k > 0), dtype=np.int64)
    cen, hemi = np.empty((len(keys), 3)), np.empty(len(keys), dtype='<U1')
    for i, k in enumerate(keys):
        m = lab == k
        hs = np.unique(side[m])
        if len(hs) > 1:
            raise ValueError(f'key {k} has vertices in both hemispheres')
        v = xyz[m].mean(0)
        cen[i], hemi[i] = v / np.linalg.norm(v), hs[0]
    return cen, hemi, keys


def _random_rotation(rng):
    """A rotation drawn uniformly from SO(3): QR of a Gaussian matrix with the sign fix."""
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def spin_permutations(centroids, hemi, n, seed, names=None, map_names=None):
    """n spin permutations of P parcels, an n x P int array; a spun map is x[perm].

    The spin test (Alexander-Bloch et al. 2018) with Hungarian matching (Vazquez-Rodriguez et al. 2019). Each draw
    rotates the left hemisphere's centroids by one uniformly random rotation R and the right hemisphere's by its
    mirror image M R M (M flips x). Within each hemisphere the rotated centroids are then matched one to one to the
    originals by minimum total Euclidean distance (scipy's linear_sum_assignment), so every draw is a permutation and
    no parcel crosses hemispheres. Region j of the spun map holds the value of region perm[j] of the original.

    centroids is P x 3 on the unit sphere and hemi (P,) of 'L' or 'R', as from `sphere_centroids`; the order of the
    rows must be your map's order, and nothing else ties the two together: a map in another order (a 17-network
    Schaefer file against 7-network centroids, or the hemispheres swapped) runs without error and gives far too many
    small p-values. Pass names= (the centroids' region names or keys, for example `fetch_centroids(atlas)['names']`)
    and map_names= (your map's, in its row order) to have them checked: they must match exactly, entry by entry, or
    ValueError lists the first mismatches. A map with a NaN region gives NaN null correlations, since the spin moves
    the NaN to a different region on each draw; drop such regions from the map and the centroids first.
    """
    if (names is None) != (map_names is None):
        raise ValueError('pass both names= (the centroids\' regions) and map_names= (the map\'s), or neither')
    if names is not None:
        a, b = list(np.asarray(names).tolist()), list(np.asarray(map_names).tolist())
        bad = [i for i in range(min(len(a), len(b))) if str(a[i]) != str(b[i])]
        if len(a) != len(b) or bad:
            raise ValueError(f'the map\'s regions do not match the centroids\' ({len(b)} against {len(a)} regions); '
                             f'first mismatches (row, centroid, map): '
                             f'{[(i, a[i], b[i]) for i in bad[:5]]}; put the map in the centroids\' order first')
    centroids = np.asarray(centroids, dtype=float)
    hemi = np.asarray(hemi)
    P = len(centroids)
    if centroids.ndim != 2 or centroids.shape[1] != 3 or hemi.shape != (P,):
        raise ValueError('centroids must be P x 3 and hemi must have P entries')
    if names is not None and len(names) != P:
        raise ValueError(f'names has {len(names)} entries for {P} centroids')
    idx = {h: np.flatnonzero(hemi == h) for h in ('L', 'R')}
    if len(idx['L']) + len(idx['R']) != P:
        raise ValueError("hemi must hold 'L' or 'R' for every parcel")
    rng = np.random.default_rng(seed)
    out = np.empty((n, P), dtype=np.int64)
    for k in range(n):
        R = _random_rotation(rng)
        perm = np.arange(P)
        for h, rot in (('L', R), ('R', _MIRROR @ R @ _MIRROR)):
            ii = idx[h]
            if not len(ii):
                continue
            c = centroids[ii]
            cost = np.linalg.norm(c[:, None, :] - (c @ rot.T)[None, :, :], axis=2)  # original j x rotated i
            rows, cols = linear_sum_assignment(cost)
            perm[ii[rows]] = ii[cols]
        out[k] = perm
    return out
