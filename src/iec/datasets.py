"""Example data and precomputed group hierarchies.

`load_example` simulates a small network and needs no file.

`load_paper_iec` gives the paper's published resting group iEC (MMP-360), which ships inside the package.

`list_maps`, `fetch_hierarchy` and `fetch_group_iec` give the group maps built from resting HCP data, and
`fetch_centroids` the atlas's parcel centroids on the sphere for the spin test (`iec.nulls.spin_permutations`). The
hierarchy tables ship inside the package; the group matrices are larger and are downloaded once from the project's GitHub
release into a cache, then checked by sha256.

Regions are in the atlas file's own key order, cortex only, and are never reordered. Hemisphere order differs by
atlas:
- mmp360 (HCP-MMP1.0): right hemisphere first, indices 0-179 right and 180-359 left, twin areas 180 apart;
- schaefer200, schaefer400: left first, half the regions per side;
- gordon333: left first, 161 left then 172 right.
Every result carries `keys`, `names` and `hemisphere`; split hemispheres by `hemisphere`, not by names or by
position.
"""
import csv
import hashlib
import json
import os
import shutil
import tempfile
import urllib.error
import urllib.request

import numpy as np

_MAPS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'maps')
_EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'examples')
_MMP360_VERTICES = ('mmp360_fslr32k_vertices.npz', 'e577d83a32a5a95388f114442eeacd4df7075d300ce5d9d378c7b2b552a8d297')  # file, sha256
_HCP_EXAMPLE = ('hcp_mmp360_rest1_example.npz', 'bcd0f401fcfc7d91cdaac269fadf262d8cf6e739f5baf27d1a8c4bbe845c14c8')  # file, sha256
_RELEASE_URL = 'https://github.com/youngwisely/integrated-ec/releases/download/maps-v{version}/{file}'
_INT_COLUMNS = ('index', 'key')
_STR_COLUMNS = ('name', 'hemisphere')


def load_hcp_example():
    """One HCP young adult's resting scan in the 360 HCP-MMP1.0 areas, for the worked example: both REST1 runs (LR and
    RL phase encoding), 1,200 frames each at TR 0.72 s, from the HCP S1200 ICA-FIX release (MSMAll) with nothing more
    done, each area the mean of its grayordinates after each grayordinate was z-scored within its run (the
    iec.prepare.parcel_series default; the area series is not z-scored again), right hemisphere first. The person was
    drawn at random from a quality-controlled rest cohort; no subject ID is kept.

    Returns dict(runs, names, tr, terms): runs, the two runs as 1200 x 360 float arrays (pass them joined with their
    lengths, or joined as the paper did); names, the 360 area names; tr, 0.72; terms, where the data come from and
    their terms (iec/data/examples/README.md)."""
    name, sha = _HCP_EXAMPLE
    path = os.path.join(_EXAMPLES_DIR, name)
    if _sha256(path) != sha:
        raise ValueError(f'{name} does not match its checksum; reinstall the package')
    with np.load(path) as z:
        runs = [np.asarray(r, dtype=float) for r in z['runs']]
        names = [str(x) for x in z['names']]
        tr = round(float(z['tr']), 6)     # stored as float32
        meta = json.loads(str(z['meta']))
    return {'runs': runs, 'names': names, 'tr': tr, 'terms': meta['terms']}


def load_mmp360_vertices():
    """Which HCP-MMP1.0 area each vertex of the fs_LR 32k surfaces belongs to, for drawing 360-area values on the
    cortex. Returns dict(left, right, names): left and right, one integer per surface vertex (32,492 each), 0 on the
    medial wall and otherwise the area's index + 1 in the toolbox's order (right hemisphere first, the order of
    load_hcp_example and fetch_hierarchy('mmp360')); names, the 360 area names in that order. Built from the HCP-MMP1.0
    label file (Glasser et al. 2016, Nature 536:171-178, doi:10.1038/nature18933), whose keys 1-180 lie on the right
    cortex and 181-360 on the left.
    The surfaces themselves are not shipped: neuromaps.datasets.fetch_fslr() downloads them."""
    name, sha = _MMP360_VERTICES
    path = os.path.join(_EXAMPLES_DIR, name)
    if _sha256(path) != sha:
        raise ValueError(f'{name} does not match its checksum; reinstall the package')
    with np.load(path) as z:
        return {'left': z['left'].astype(int), 'right': z['right'].astype(int), 'names': [str(x) for x in z['names']]}


def load_paper_iec(name='hcp_mmp360'):
    """The paper's published resting group iEC: 360 x 360 HCP-MMP1.0 areas, targets in rows and sources in columns
    (M[t, s] is the influence of s on t), right hemisphere first, diagonal zero. It is the matrix released with the
    paper, read from data/maps/<name>_release_iec.npz, and differs from the toolbox's own group builds
    (fetch_group_iec).

    Refuses a file whose order is not right hemisphere first, that has no provenance, or whose array does not match
    the checksum its provenance records."""
    path = os.path.join(_MAPS_DIR, f'{name}_release_iec.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(f"no published group iEC {name!r} in the package ({path})")
    with np.load(path, allow_pickle=False) as z:
        M = np.array(z['iec'], dtype=float)
        order = str(z['order'])
        prov = json.loads(str(z['provenance']))
    if not order.lower().startswith('right'):
        raise ValueError(f"the published group iEC's order reads {order!r}, but MMP-360 here is right hemisphere first")
    if hashlib.sha256(np.ascontiguousarray(M).tobytes()).hexdigest() != prov.get('array_sha256'):
        raise ValueError('the published group iEC does not match the checksum its provenance records')
    if M.ndim != 2 or M.shape[0] != M.shape[1] or not np.isfinite(M).all() or np.any(np.diag(M) != 0):
        raise ValueError(f'the published group iEC is malformed (shape {M.shape})')
    return M


def load_example(seed=0):
    """Simulate a 12-region directed chain with skewed noise and same-time links.

    Returns (X, truth). X is time x regions (1200 x 12). truth is the true coupling, regions x regions with
    targets in rows and sources in columns: the
    same-time plus one-step-lagged influence of each region on the next (0.6 + 0.3 on the sub-diagonal).
    """
    rng = np.random.default_rng(seed)
    n, T = 12, 1200
    B0 = np.zeros((n, n))  # same-time influence, rows targets: region i-1 drives region i
    B1 = np.zeros((n, n))  # one-step-lagged influence
    for i in range(1, n):
        B0[i, i - 1] = 0.6
        B1[i, i - 1] = 0.3
    inv = np.linalg.inv(np.eye(n) - B0)
    X = np.zeros((T + 100, n))
    for t in range(1, T + 100):
        X[t] = inv @ (B1 @ X[t - 1] + rng.exponential(1.0, n) - 1.0)  # skewed noise
    return X[100:], B0 + B1


# ---------------------------------------------------------------- precomputed maps

def _index():
    with open(os.path.join(_MAPS_DIR, 'index.json'), encoding='utf-8') as f:
        return json.load(f)


def list_maps():
    """The precomputed maps, as a list of dicts with map, atlas, species, state, n_regions and
    first_hemisphere ('L' or 'R'). Pass a map's 'atlas' value to `fetch_hierarchy` and `fetch_centroids`."""
    return [dict(m, maps_version=_index()['maps_version']) for m in _index()['maps']]


def _find(atlas, state, species, version):
    idx = _index()
    if version is not None and str(version) != idx['maps_version']:
        raise ValueError(f'maps version {version!r} is not installed; this package has version '
                         f'{idx["maps_version"]!r}')
    for m in idx['maps']:
        if m['atlas'] == atlas and m['state'] == state and m['species'] == species:
            with open(os.path.join(_MAPS_DIR, m['map'] + '.json'), encoding='utf-8') as f:
                return json.load(f)
    have = ', '.join(f"{m['atlas']} ({m['species']}, {m['state']})" for m in idx['maps'])
    raise ValueError(f'no precomputed map for atlas={atlas!r}, state={state!r}, species={species!r}; available: '
                     f'{have}')


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _read_table(meta):
    """The columns of an atlas's shipped hierarchy table, after checking its sha256 and its index column."""
    path = os.path.join(_MAPS_DIR, meta['table']['file'])
    if _sha256(path) != meta['table']['sha256']:
        raise OSError(f'{path} does not match its recorded sha256; reinstall integrated-ec')
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f, delimiter='\t'))
    head, body = rows[0], rows[1:]
    col = {c: [r[i] for r in body] for i, c in enumerate(head)}
    out = {}
    for c, v in col.items():
        if c in _INT_COLUMNS:
            out[c] = np.array([int(x) for x in v], dtype=np.int64)
        elif c in _STR_COLUMNS:
            out[c] = np.array(v)
        else:
            out[c] = np.array([float(x) for x in v])  # 'nan' reads as NaN
    if not (out['index'] == np.arange(len(out['index']))).all():
        raise OSError(f'{path}: the index column is not 0, 1, 2, ...; reinstall integrated-ec')
    return out


def fetch_hierarchy(atlas='mmp360', state='rest', species='human', version=None):
    """The group hierarchy of one atlas, from the table shipped with the package (no download).

    Returns a dict:
    - 'keys', 'names', 'hemisphere': one entry per region, in the atlas file's key order (see the module docstring
      for each atlas's hemisphere order; mmp360 is right hemisphere first, the others left first);
    - 'level': the group hierarchy read as the paper reads it, V1 fixed at 0 and the rest on [0, 10]; NaN where a
      region has no level. On mmp360 it is the paper's published resting hierarchy; on the others, the toolbox's
      rebuild from the 220 HCP people, read with the atlas's V1 rows (meta['reference_rows']['rows']) fixed at 0.
      It is the default column;
    - 'level_published' (mmp360 only): the paper's published resting hierarchy (equal to 'level');
    - 'meta': the sidecar (people, ridge, threshold, V1 rows, sha256 sums). meta['default_column'] names the column
      check_input compares levels with, 'level'; meta['level_source'] says whether it is the published map
      ('published', mmp360) or the toolbox's rebuild ('rebuild'). meta['rebuild_vs_published'] is a dict whose
      'spearman' is the rebuild's agreement with the published MMP-360 hierarchy (projected onto the atlas for the
      others). On mmp360 it is the most to expect of levels compared with the published map.

    atlas is one of the 'atlas' values from `list_maps()`: 'mmp360', 'schaefer200', 'schaefer400', 'gordon333'.
    mmp360 is the parcellation the mixing weights were fitted on.
    """
    meta = _find(atlas, state, species, version)
    out = _read_table(meta)
    res = {'keys': out['key'], 'names': out.pop('name'), 'hemisphere': out.pop('hemisphere'),
           'level': out['level'], 'meta': meta}
    if 'level_published' in out:
        res['level_published'] = out['level_published']
    return res


def fetch_centroids(atlas='mmp360', state='rest', species='human', version=None):
    """The parcel centroids of one atlas on the fs_LR sphere, for `iec.nulls.spin_permutations`.

    Returns a dict with 'centroids' (n x 3, unit length), 'keys', 'names', 'hemisphere' and 'meta' (as in
    `fetch_hierarchy`),
    in the same row order as the atlas's hierarchy table; the keys and hemispheres are checked against it. The table
    is the file named by the 'centroids' entry of the atlas's sidecar and is checked against its sha256. An atlas
    whose sidecar has no such entry raises FileNotFoundError: call iec.nulls.sphere_centroids on the atlas file. Check
    your map's order with spin_permutations(..., names=res['names'], map_names=your_names).
    """
    meta = _find(atlas, state, species, version)
    if 'centroids' not in meta:
        raise FileNotFoundError(f'no centroid table ships for atlas={atlas!r}; call iec.nulls.sphere_centroids on '
                                f'the atlas file')
    path = os.path.join(_MAPS_DIR, meta['centroids']['file'])
    if _sha256(path) != meta['centroids']['sha256']:
        raise OSError(f'{path} does not match its recorded sha256; reinstall integrated-ec')
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    head, body = rows[0], rows[1:]
    col = {c: [r[i] for r in body] for i, c in enumerate(head)}
    keys = np.array([int(x) for x in col['key']], dtype=np.int64)
    hemi = np.array(col['hemisphere'])
    h = _read_table(meta)
    if not (np.array_equal(keys, h['key']) and np.array_equal(hemi, h['hemisphere'])):
        raise OSError(f'{path}: keys or hemispheres differ from the hierarchy table of {atlas}')
    if [int(x) for x in col['index']] != list(range(len(keys))):
        raise OSError(f'{path}: the index column is not 0, 1, 2, ...; reinstall integrated-ec')
    xyz = np.array([[float(x) for x in col[c]] for c in ('x', 'y', 'z')]).T
    return {'centroids': xyz, 'keys': keys, 'names': h['name'], 'hemisphere': hemi, 'meta': meta}


def _data_dir(data_dir):
    if data_dir is None:
        data_dir = os.environ.get('IEC_DATA') or os.path.join(os.path.expanduser('~'), '.cache', 'integrated-ec')
    return os.path.abspath(os.path.expanduser(str(data_dir)))


def _group_asset(meta):
    """(file name, sha256, url) of a map's group-matrix file."""
    a = meta['group_asset']
    return a['file'], a['sha256'], _RELEASE_URL.format(version=meta['maps_version'], file=a['file'])


class _CacheError(OSError):
    """The cache folder cannot be written."""


def _download(url, dest, sha, timeout=60):
    """Download url to dest through a temporary file in the same folder. Only a file whose sha256 matches ever gets
    the name dest; it is made readable as the umask allows (mkstemp creates 0600, which colleagues sharing the cache
    could not read)."""
    try:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(dest), suffix='.part')
    except OSError as e:
        raise _CacheError(str(e)) from e
    try:
        with os.fdopen(fd, 'wb') as f, urllib.request.urlopen(url, timeout=timeout) as r:
            shutil.copyfileobj(r, f)
        got = _sha256(tmp)
        if got != sha:
            raise OSError(f'download of {os.path.basename(dest)} was incomplete or wrong (sha256 {got}, expected '
                          f'{sha}); call again')
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def fetch_group_iec(atlas='mmp360', state='rest', species='human', version=None, data_dir=None, download=True):
    """The group matrices of one atlas, downloaded once and cached.

    Returns a dict with 'iec_paper' (the group iEC built with the paper's construction), 'var_paper' (its VAR
    part) and 'fask' (the group FASK frequencies), each n x n with targets in rows and
    sources in columns (M[t, s] is the influence of s on t), plus 'keys', 'names', 'hemisphere' and 'meta' (as in
    `fetch_hierarchy`). Regions are in the atlas file's key order: mmp360 right hemisphere first, the others left
    first (see the module docstring).

    The file is looked for in data_dir, else $IEC_DATA, else ~/.cache/integrated-ec, and downloaded from the
    project's GitHub release when missing (download=False only reads the cache). Its sha256 is checked every time.
    """
    meta = _find(atlas, state, species, version)
    name, sha, url = _group_asset(meta)
    root = _data_dir(data_dir)
    path = os.path.join(root, name)
    by_hand = (f'Download {url} yourself and put it at {path} (or in the folder named by $IEC_DATA, or pass '
               f'data_dir=).')
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(f'{path} not found and download=False. ' + by_hand)
        unwritable = (f'cannot write the cache folder {root}; set $IEC_DATA or pass data_dir= to a writable folder. '
                      + by_hand)
        try:
            os.makedirs(root, exist_ok=True)
        except OSError as e:
            raise OSError(f'{unwritable} ({e})') from e
        try:
            _download(url, path, sha)
        except _CacheError as e:
            raise OSError(f'{unwritable} ({e})') from e
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise OSError(f'could not download {name}: the group matrices of maps version '
                              f'{meta["maps_version"]} are not published at {url} yet. The hierarchy tables ship with '
                              f'the package (fetch_hierarchy).') from e
            raise OSError(f'could not download {name} ({e}) from {url}. ' + by_hand) from e
        except OSError as e:  # URLError, a dropped connection or an incomplete file; nothing is left in the cache
            raise OSError(f'could not download {name} ({e}). Check the network connection. ' + by_hand) from e
    got = _sha256(path)
    if got != sha:
        raise OSError(f'{path} is incomplete or not the right file (sha256 {got}, expected {sha}). Delete it and '
                      f'call again, or ' + by_hand[0].lower() + by_hand[1:])
    with np.load(path, allow_pickle=False) as z:
        res = {k: z[k] for k in z.files}
    res['meta'] = meta
    return res
