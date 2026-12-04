"""Parcel time series from grayordinate (vertex) data, made the way the paper made them.

The paper z-scored every grayordinate over time within each run (n - 1 denominator), then took the unweighted mean
over each parcel's grayordinates, and joined the runs afterwards without a second z-score. Z-scoring first gives every
vertex the same weight in its parcel, so a few high-amplitude vertices (often near large veins) cannot set the
parcel's signal or timing. `zscore_vertices=False` averages the raw grayordinates instead, for comparison.

`parcellate_run` cuts the subcortex: only grayordinates on the cortical surface count, so the volume parcels of a
combined atlas (the Tian S2 subcortex in the Glasser or Schaefer files) drop out. The mixing weights and the shipped
maps were made on the cortex alone.

These readers take CIFTI files. We recommend the HCP minimal preprocessing pipeline for non-HCP data, since the
defaults were made on HCP data processed that way; series made any other way can go to `parcel_series` or straight
to the estimators.

Reading CIFTI files needs nibabel (`pip install integrated-ec[cifti]`); `parcel_series` itself needs only
numpy."""
import warnings

import numpy as np
from scipy import sparse


_CORTEX = {'CIFTI_STRUCTURE_CORTEX_LEFT': 'L', 'CIFTI_STRUCTURE_CORTEX_RIGHT': 'R'}


def parcel_series(data, labels, keys=None, zscore_vertices=True):
    """data: time x grayordinates for one run; labels: one label key per grayordinate (0 = unassigned).

    Returns (time x parcels array, keys). Parcels follow `keys` (default: the positive keys present, ascending). With
    zscore_vertices=True each grayordinate is z-scored over time first, and a constant grayordinate becomes zeros, as
    MATLAB's zscore does; with False the raw grayordinates are averaged and the parcel series is left unscaled. A
    parcel holding a NaN or inf grayordinate comes out NaN, with a warning that names its key."""
    X = np.asarray(data, dtype=np.float64)
    lab = np.asarray(labels).ravel().astype(np.int64)
    if X.ndim != 2 or X.shape[1] != lab.size:
        raise ValueError(f'data is {X.shape}, labels have {lab.size} grayordinates')
    keys = np.unique(lab[lab > 0]) if keys is None else np.asarray(keys, dtype=np.int64)
    if zscore_vertices:
        sd = X.std(0, ddof=1)
        sd[sd == 0] = 1.0
        X = (X - X.mean(0)) / sd
    order = np.argsort(keys, kind='stable')
    pos = np.minimum(np.searchsorted(keys[order], lab), len(keys) - 1)
    inside = keys[order][pos] == lab
    col = order[pos]  # each grayordinate's column, in the order of `keys`
    rows = np.flatnonzero(inside)
    counts = np.bincount(col[inside], minlength=len(keys)).astype(float)
    if np.any(counts == 0):
        raise ValueError(f'parcels without grayordinates: {keys[counts == 0].tolist()}')
    bad = inside & ~np.isfinite(X).all(0)
    if bad.any():
        warnings.warn(f'parcels {keys[np.unique(col[bad])].tolist()} hold NaN or inf grayordinates, so their series '
                      'are NaN; repair the data or drop these parcels', stacklevel=2)
    W = sparse.csr_matrix((1.0 / counts[col[inside]], (rows, col[inside])), shape=(lab.size, len(keys)))
    return np.asarray(X @ W), keys


def _load_cifti(path, kind):
    """The CIFTI image at path, after checking that it is the kind expected ('dtseries' or 'dlabel')."""
    try:
        import nibabel as nib
        from nibabel import cifti2
    except ImportError as e:
        raise ImportError('reading CIFTI files needs nibabel: pip install "integrated-ec[cifti]" (or pip install '
                          'nibabel)') from e
    img = nib.load(str(path))
    if not isinstance(img, nib.Cifti2Image):
        raise ValueError(f'{path} is not a CIFTI file (got {type(img).__name__}); this reader takes CIFTI only. For '
                         'other formats, parcellate the data yourself and pass the time x regions series on')
    want = cifti2.SeriesAxis if kind == 'dtseries' else cifti2.LabelAxis
    ax0, ax1 = img.header.get_axis(0), img.header.get_axis(1)
    if not isinstance(ax0, want) or not isinstance(ax1, cifti2.BrainModelAxis):
        raise ValueError(f'{path} is not a CIFTI {kind} (its axes are {type(ax0).__name__} and '
                         f'{type(ax1).__name__}); check the order of the arguments')
    return img


def load_dtseries(path, dtype=np.float64):
    """A CIFTI dtseries as (time x grayordinates array, brain-model axis). Needs nibabel."""
    img = _load_cifti(path, 'dtseries')
    return np.asarray(img.get_fdata(dtype=dtype)), img.header.get_axis(1)


def _series_tr(img, path):
    """The TR in seconds from a loaded dtseries' series map (step x 10^exponent, so a step written in milliseconds,
    exponent -3, comes back in seconds)."""
    mim = img.header.matrix.get_index_map(0)
    unit = str(mim.series_unit).upper()
    if unit != 'SECOND':
        raise ValueError(f'{path} counts its series in {unit}, not seconds, so it holds no TR; give the TR by hand')
    tr = float(mim.series_step) * 10.0 ** int(mim.series_exponent or 0)
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError(f'{path} has a series step of {tr:g} s, which is not a TR; give the TR by hand')
    return tr


def series_tr(path):
    """The TR in seconds of a CIFTI dtseries, read from its header (the series step, converted when the header writes
    it in milliseconds). Needs nibabel. Pass it to iec.check_input rather than typing the TR by hand."""
    return _series_tr(_load_cifti(path, 'dtseries'), path)


def load_dlabel(path):
    """A CIFTI dlabel as (label key per grayordinate, {key: name}, brain-model axis). Needs nibabel."""
    img = _load_cifti(path, 'dlabel')
    lab = np.asarray(img.get_fdata()).ravel().astype(np.int64)
    names = {int(k): v[0] for k, v in img.header.get_axis(0).label[0].items()}
    return lab, names, img.header.get_axis(1)


def same_grayordinates(axis_a, axis_b):
    """True when two brain-model axes list the same grayordinates in the same order."""
    if len(axis_a) != len(axis_b):
        return False
    return bool(np.array_equal(axis_a.name, axis_b.name) and np.array_equal(axis_a.vertex, axis_b.vertex)
                and np.array_equal(axis_a.voxel, axis_b.voxel))


def parcellate_run(dtseries_path, dlabel_path, zscore_vertices=True, return_tr=False):
    """One run's CIFTI dtseries cut by a CIFTI dlabel the paper's way. Returns (time x parcels, keys, names); with
    return_tr=True, (time x parcels, keys, names, TR in seconds from the dtseries header; see series_tr).

    Only grayordinates on the cortical surface count, so volume parcels drop out and a parcel with both kinds keeps its
    surface part."""
    img = _load_cifti(dtseries_path, 'dtseries')
    X, ax = np.asarray(img.get_fdata(dtype=np.float64)), img.header.get_axis(1)
    tr = _series_tr(img, dtseries_path) if return_tr else None
    lab, names, lab_ax = load_dlabel(dlabel_path)
    if not same_grayordinates(ax, lab_ax):
        raise ValueError(f'the dtseries and the dlabel list different grayordinates ({len(ax)} against '
                         f'{len(lab_ax)}; {int(np.sum(ax.surface_mask))} against {int(np.sum(lab_ax.surface_mask))} '
                         'on the surface)')
    lab = np.where(np.asarray(lab_ax.surface_mask), lab, 0)
    if not np.any(lab > 0):
        raise ValueError('the dlabel has no parcel on the cortical surface')
    P, keys = parcel_series(X, lab, zscore_vertices=zscore_vertices)
    out = (P, keys, [names.get(int(k), str(k)) for k in keys])
    return out + (tr,) if return_tr else out


def parcel_hemispheres(dlabel_path):
    """Each cortical parcel's hemisphere, read from the brain structure its vertices sit on
    (CIFTI_STRUCTURE_CORTEX_LEFT or _RIGHT), never from its name or position. Returns (keys, hemi): the dlabel's
    cortical keys in ascending order, as parcellate_run gives them by default, and 'L' or 'R' for each. Volume
    parcels are left out; a key with vertices in both hemispheres raises ValueError. Needs nibabel."""
    lab, _, ax = load_dlabel(dlabel_path)
    side = np.full(lab.size, '', dtype='<U1')
    for name, slc, _ in ax.iter_structures():
        if name in _CORTEX:
            side[slc] = _CORTEX[name]
    on = (lab > 0) & (side != '')
    keys = np.unique(lab[on])
    hemi = np.empty(len(keys), dtype='<U1')
    for i, k in enumerate(keys):
        hs = np.unique(side[on & (lab == k)])
        if len(hs) > 1:
            raise ValueError(f'key {k} has vertices in both hemispheres')
        hemi[i] = hs[0]
    return keys, hemi
