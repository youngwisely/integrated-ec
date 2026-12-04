"""The VAR/FASK mix: its scaling constants, how much the hierarchy depends on the mix, and how a dataset differs
from the data the published weights were fitted on.

iEC = G (w_V VARn + w_F FASKn). The hierarchy readout is a least-squares fit followed by a rescale, so G
cancels and only the VAR share s = w_V / (w_V + w_F) matters (0.293 in the published recipe).

- `weight_sensitivity` reads the levels across shares from 0 to 1 and reports:
  - the tolerance interval, meaning the shares whose map stays within a Spearman of 0.95 of the published share's
    map;
  - each region's rank range around the published share;
  - the VAR-dominated and negative fractions of the kept edges at each share;
  - optionally, bootstrap rank intervals across people.
  It never picks a share.
- `check_input` says how your data differ from the reference data: run length, atlas size, each
  component's largest edge over its 99th percentile, FASK saturation, residual skewness and the filtering check (high-frequency power share, the frequency below
  which 99% of the power lies, lag-1 autocorrelation). Flags never stop a run. The TR is not flagged: away from 0.72 s a
  note says how far the TR alone moves the resting hierarchy where that has been measured, to read your own hierarchy
  against, and says so where it has not."""
import numbers
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
from scipy import stats

from .estimate import group_components, q99, recipe as _recipe, scale
from .hierarchy import _V1Unread, _band, _pinned_levels, _square, keep_strongest, reference_rows
from .var import run_edges


def ratio(A, q=0.99):
    """max|A| / q-quantile of the nonzero off-diagonal |A| (NaN when that quantile is 0)."""
    qa = q99(A, q)
    return float(np.max(np.abs(A)) / qa) if qa > 0 else float('nan')


def mix(V, F, share):
    """The iEC up to G at VAR share `share`: share VARn + (1 - share) FASKn."""
    return share * scale(V) + (1.0 - share) * scale(F)


def mix_fractions(V, F, share, p=0.15):
    """Among the strongest p of edges of the mix: the fraction where the VAR term outweighs the FASK term, and the
    fraction that are negative."""
    v, f = share * scale(V), (1.0 - share) * scale(F)
    M = v + f
    keep = keep_strongest(M, p)
    return {'var_dominated': float(np.mean(np.abs(v[keep]) > np.abs(f[keep]))), 'negative': float(np.mean(M[keep] < 0))}


def weight_sensitivity(V, F, share=None, shares=None, band=0.15, people=None, n_boot=200, p=0.15, threshold=0.95,
                       seed=0, presence=0.1, zero=None, atlas=None, recipe_name='hcp_rest_mmp360'):
    """How the hierarchy depends on the VAR share. V, F: group components (group_components). share: the published
    share (default the recipe's). people: optional (vars_, fasks) per person, for a bootstrap over people that rebuilds
    the group each draw. zero, atlas: the V1 rows, as in hierarchy_levels (with neither, a 360-region matrix is taken
    to be HCP-MMP1.0 in key order, rows 0 and 180, and any other size raises). A share at which a V1 row has none of
    the kept connections (most often 0 or 1, one component alone) has no levels: its curve entry gives
    spearman_to_published NaN and the reason under 'unread', and it counts as outside the tolerance interval. Returns
    a dict; it never chooses a share."""
    rows = reference_rows(_square(V).shape[0], zero, atlas)

    def levels(M, p):
        return _pinned_levels(_square(M), p, rows)

    if share is None:
        share = float(_recipe(recipe_name)['w'][0])
    if shares is None:
        shares = np.round(np.unique(np.r_[np.linspace(0, 1, 21), share, share - band, share + band].clip(0, 1)), 4)
    shares = np.asarray(shares, dtype=float)
    ref = levels(mix(V, F, share), p)

    def rho(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        return float(stats.spearmanr(a[ok], b[ok])[0])

    curve = []
    for s in shares:
        entry = {'share': float(s)}
        try:
            h = levels(mix(V, F, s), p) if 0 < s < 1 else levels(scale(V if s == 1 else F), p)
            entry['spearman_to_published'] = rho(h, ref)
        except _V1Unread as e:  # this mix leaves a V1 row untied: no levels at this share
            entry.update(spearman_to_published=float('nan'), unread=str(e))
        entry.update(mix_fractions(V, F, s, p))
        curve.append(entry)
    ok = np.array([c['spearman_to_published'] >= threshold for c in curve])
    i0 = int(np.argmin(np.abs(shares - share)))
    lo = hi = i0
    while lo > 0 and ok[lo - 1]:
        lo -= 1
    while hi < len(shares) - 1 and ok[hi + 1]:
        hi += 1
    at = {f'{s:.3f}': s for s in (max(0.0, share - band), share, min(1.0, share + band))}
    near = {k: mix(V, F, s) for k, s in at.items()}
    br = _band({k: levels(M, p) for k, M in near.items()})
    out = {'share': share, 'curve': curve, 'tolerance_interval': (float(shares[lo]), float(shares[hi])),
           'threshold': threshold, 'band': band, 'rank_range_in_band': br['rank_range'].tolist(),
           'flagged_in_band': br['flagged']}
    if people is not None:
        rng = np.random.default_rng(seed)
        vs, fs = np.asarray(people[0], dtype=float), np.asarray(people[1], dtype=float)
        n = len(vs)
        draws = {k: [] for k in near}
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            Vb, Fb = group_components(vs[idx], fs[idx], presence)
            for k in near:
                h = levels(mix(Vb, Fb, at[k]), p)
                r = np.full(len(h), np.nan)       # a region with no level in this draw stays missing
                ok = np.isfinite(h)
                r[ok] = stats.rankdata(h[ok])
                draws[k].append(r)
        out['bootstrap_rank_interval'] = {k: np.nanpercentile(np.array(v), [2.5, 97.5], axis=0).tolist()
                                          for k, v in draws.items()}
        out['bootstrap_dropped'] = {k: np.isnan(np.array(v)).sum(0).tolist() for k, v in draws.items()}
        out['n_boot'] = n_boot
    return out


FILTER_KEYS = ('hf_power_share', 'f99_hz', 'lag1_autocorr')
# the direction in which a low-pass or band-pass filter pushes each filtering key out of its range
_SAME_TR = 0.05  # seconds; two TRs closer than this count as the same TR
_FILTERED_SIDE = {'hf_power_share': 'low', 'f99_hz': 'low', 'lag1_autocorr': 'high'}
# f99_hz as a fraction of the Nyquist frequency, which does not depend on the TR: the f99_hz range of the 220 HCP
# people of the shipped maps divided by the Nyquist frequency at 0.72 s (about 0.960-0.985). Unfiltered data at any TR sit near 1.
F99_FRAC_RANGE = (0.6666666666666666 / (0.5 / 0.72), 0.6840277777777778 / (0.5 / 0.72))
# the f99_frac floor at a TR with no measured block. The HCP range is set by 1,200-frame runs at 0.72 s; short runs at
# slow TRs place unfiltered data lower (179-frame runs at 2.5 s: 0.94-0.95, one frequency bin being about 0.011
# of Nyquist there), while a band-pass at 0.01-0.08 Hz sits near 0.4 at 2.5 s and lower at faster TRs
F99_FRAC_FLOOR_OTHER_TR = 0.85
# below this share of the regions' variance carried by their mean, the global signal looks regressed out. Measured on
# the 220 HCP people of the shipped maps (REST1, TR 0.72): as given, the share's 1st-99th percentile is
# 0.058-0.343; after global signal regression (each run regressed on the mean over all 392 parcels), 0.0003-0.0011. The
# floor is the geometric mean of the clean 1st and the regressed 99th percentile, a rule fixed before the data. The
# share does not move with the TR (decimated to 1.44-2.88 s, the same percentiles within 0.005).
GLOBAL_SHARE_FLOOR = 0.008
_FILTER_NOTE = ("; the input looks low-passed or band-passed (or carries strong slow task responses), and the "
                "defaults were made on unfiltered HCP ICA-FIX data")


def tr_note(tr, recipe_name='hcp_rest_mmp360'):
    """One sentence comparing tr, a sampling interval in seconds, with the TR the recipe's defaults were made at: not
    given (None), not a positive number, the same TR (within 0.05 s), or a different one. It only reports, and never
    raises for a bad tr. check_input gives the full comparison when you have the series."""
    base = float(_recipe(recipe_name)['reference']['tr'])
    if tr is None:
        return (f'TR not given; the defaults were made at {base:g} s (HCP young adult, resting state). Pass tr= to '
                'have it compared')
    try:
        t = float(tr)
    except (TypeError, ValueError, OverflowError):
        t = float('nan')
    if not (np.isfinite(t) and t > 0):
        return f'TR {tr!r} is not a positive number; the defaults were made at {base:g} s'
    if abs(t - base) <= _SAME_TR:
        return f'TR {t:g} s, as in the data the defaults were made on (HCP young adult, resting state)'
    return f'TR {t:g} s differs from the {base:g} s the defaults were made on (HCP young adult, resting state)'


def _usable_runs(X, runs):
    """(start, stop) of the runs with at least 2 frames, or None when the runs do not add up to len(X) or none is
    usable."""
    try:
        spans = [(a, b) for a, b in run_edges(runs, len(X)) if b - a >= 2]
    except ValueError:
        return None
    return spans or None


def _spectrum(X, tr, spans):
    """Real-FFT periodogram per run (each region demeaned within its run, divided by the run's length), zero
    frequency left out. Returns (frequencies, power per frequency and region) with the runs' bins stacked, so no
    periodogram spans a join. Dividing by the length makes each bin a power density, so a run's share of the total
    grows with its number of bins (its length) and not with the square of its length."""
    f, P = [], []
    for a, b in spans:
        seg = X[a:b] - X[a:b].mean(axis=0)
        f.append(np.fft.rfftfreq(len(seg), d=tr)[1:])
        P.append(np.abs(np.fft.rfft(seg, axis=0)[1:]) ** 2 / len(seg))
    return np.concatenate(f), np.concatenate(P)


def _lag1_autocorr(X, spans):
    """Median over regions of the lag-1 autocorrelation, with each run demeaned on its own and lag pairs kept inside
    runs, pooled over runs. For one run it equals the plain correlation of x(t) with x(t-1)."""
    cur = np.vstack([X[a + 1:b] - X[a:b].mean(axis=0) for a, b in spans])
    prev = np.vstack([X[a:b - 1] - X[a:b].mean(axis=0) for a, b in spans])
    return float(np.median([np.corrcoef(cur[:, i], prev[:, i])[0, 1] for i in range(X.shape[1])]))


def _global_share(X, spans):
    """Variance of the mean over regions divided by the mean variance over regions, with each run z-scored on its own
    and the runs pooled. Near 1 / regions for independent regions, and near 0 after global signal regression."""
    Z = np.vstack([(X[a:b] - X[a:b].mean(0)) / X[a:b].std(0, ddof=1) for a, b in spans])
    return float(np.var(Z.mean(1), ddof=1) / np.mean(np.var(Z, axis=0, ddof=1)))


def _flat_in_a_run(X, spans):
    """Per region: True when it varies over the series but is constant within at least one run."""
    flat = np.zeros(X.shape[1], dtype=bool)
    for a, b in spans:
        flat |= np.ptp(X[a:b], axis=0) == 0
    return flat & (np.ptp(X, axis=0) > 0)


def _scale(X, spans):
    """(median SD, how far from 1 the SDs reach) over runs and regions, each SD taken within its run. The second is the
    largest |SD - 1|, taken with both n - 1 and n in the denominator and the smaller kept, so a series z-scored either
    way reads near 0. It is taken twice, with each SD within its run and with each SD over the usable runs pooled, and
    the smaller is kept, so a series z-scored over the whole session also reads near 0."""
    def off(sds):
        return min(np.max(np.abs(sd - 1)) for sd in sds)
    sd1 = np.concatenate([X[a:b].std(axis=0, ddof=1) for a, b in spans])
    sd0 = np.concatenate([X[a:b].std(axis=0, ddof=0) for a, b in spans])
    W = np.vstack([X[a:b] for a, b in spans])
    pooled = off((W.std(axis=0, ddof=1), W.std(axis=0, ddof=0))) if len(W) > 1 else float('inf')
    return float(np.median(sd1)), float(min(off((sd1, sd0)), pooled))


# every region's SD within 1 +/- this in every run, or over the whole series, reads as a series z-scored per region
ZSCORED_SD_TOL = 0.01


def diagnostics(X, tr, runs=None, var=None, fask=None, residuals=None, q=0.99):
    """Per-person facts that check_input compares with the reference data: acquisition, each component's largest
    edge over its 99th percentile, FASK saturation, residual shape, and the filtering check.

    The filtering check is three keys read together. hf_power_share is the median over regions of the share of power
    above 0.1 Hz (NaN when the Nyquist frequency 0.5 / tr is at or below 0.1 Hz); f99_hz is the frequency below which
    99% of the power, summed over runs and regions, lies; lag1_autocorr is the median lag-1 autocorrelation. The
    spectra are taken per run, each divided by its run's length, and summed over runs; the autocorrelation is taken
    within runs (each run demeaned on its own) and pooled. Runs shorter than 2 frames are skipped; when no run is
    usable, the runs do not add up to len(X), X holds NaN or inf, or fewer than two regions vary, the data keys are NaN.
    A constant region (an empty parcel) is left out of the data keys and counted in constant_regions. A region that
    varies but is constant within one run is counted in constant_in_a_run_regions and left out of global_signal_share
    and the scale keys. f99_frac is f99_hz
    divided by the Nyquist frequency 0.5 / tr, which does not depend on the TR: about 0.96-0.985 on the HCP release
    group (F99_FRAC_RANGE), lower for short runs at slow TRs (check_input's floor there is F99_FRAC_FLOOR_OTHER_TR), and
    near 1 for unfiltered data at any TR, where f99_hz and hf_power_share move with the TR. A low-passed or band-passed input shows a
    low hf_power_share, a low f99_hz and a lag-1 autocorrelation near 1. We recommend the HCP ICA-FIX release (an
    FSL high-pass at 2000 s and no low-pass), or the HCP minimal pipeline for other data, with no band-pass, no global
    signal regression and no frame deletion; the defaults were made on such data. A lag-1 VAR reads direction from the
    fast fluctuations a low-pass removes, and FASK orients edges by skew, which a band-pass filter pushes towards
    Gaussian.

    global_signal_share is the variance of the mean over regions divided by the mean variance over regions, each run
    z-scored on its own and the runs pooled. Global signal regression drives it towards 0; check_input flags it below
    GLOBAL_SHARE_FLOOR (0.008).

    series_sd_median is the median over runs and regions of each region's SD within its run, and series_sd_off_1 the
    largest distance of those SDs from 1, or of each region's SD over the whole series when that is smaller (a series
    z-scored over the whole session, not per run). The default VAR expects the scale iec.parcel_series gives (every grayordinate
    z-scored within its run, then the parcel mean), where parcels have SDs below 1. series_sd_off_1 within
    ZSCORED_SD_TOL (0.01) means the series looks z-scored per region, and check_input says so.

    residuals (time x regions, the VAR residuals) add the median |skew| (residual_skew_median), the median excess
    kurtosis (residual_kurtosis_median) and the share of regions with |skew| > 2 sqrt(6/T) (residual_skew_fraction,
    about two standard errors of the skew of Gaussian noise). FASK orients each edge by skewness, so near-Gaussian
    innovations leave its direction unreliable. check_input compares residual_skew_median with the reference range;
    the kurtosis and fraction keys are reported but not flagged."""
    X = np.asarray(X, dtype=float)
    runs = [int(r) for r in runs] if runs is not None else [len(X)]
    d = {'tr': float(tr), 'frames_min_run': float(min(runs)) if runs else float('nan'),
         'frames_total': float(sum(runs)), 'regions': float(X.shape[1])}
    spans = _usable_runs(X, runs)
    finite = bool(np.all(np.isfinite(X)))
    varying = np.ptp(X, axis=0) > 0 if finite and len(X) else np.ones(X.shape[1], dtype=bool)
    d['constant_regions'] = float(np.sum(~varying)) if finite else float('nan')
    if spans is not None and not (finite and varying.sum() >= 2):
        spans = None  # NaN or inf, or fewer than two varying regions, would make the spectrum and the ratios meaningless
    in_run = _flat_in_a_run(X, spans) if spans is not None else np.zeros(X.shape[1], dtype=bool)
    d['constant_in_a_run_regions'] = float(np.sum(in_run)) if finite else float('nan')
    if spans is not None and not varying.all():
        X, in_run = X[:, varying], in_run[varying]  # a constant region (an empty parcel) is left out and counted
    if not (np.isfinite(d['tr']) and d['tr'] > 0):
        spans = None  # the spectral keys divide by the TR
    if spans is None:
        d.update(lag1_autocorr=float('nan'), hf_power_share=float('nan'), f99_hz=float('nan'), f99_frac=float('nan'),
                 global_signal_share=float('nan'), series_sd_median=float('nan'), series_sd_off_1=float('nan'))
    else:
        with np.errstate(invalid='ignore', divide='ignore'):
            d['lag1_autocorr'] = _lag1_autocorr(X, spans)
            f, P = _spectrum(X, float(tr), spans)
            hi = f > 0.1
            d['hf_power_share'] = float(np.median(P[hi].sum(0) / P.sum(0))) if 0.5 / tr > 0.1 else float('nan')
            order = np.argsort(f, kind='stable')
            cum = np.cumsum(P.sum(1)[order])
            d['f99_hz'] = float(f[order][np.searchsorted(cum, 0.99 * cum[-1])])
            d['f99_frac'] = d['f99_hz'] / (0.5 / float(tr))
            whole = X[:, ~in_run]  # a region constant within one run has no SD there to z-score by
            ok = whole.shape[1] >= 2
            d['global_signal_share'] = _global_share(whole, spans) if ok else float('nan')
            d['series_sd_median'], d['series_sd_off_1'] = _scale(whole, spans) if ok else (float('nan'),) * 2
    if var is not None and q99(var, q) > 0:
        d['var_max_over_q99'] = float(np.max(np.abs(var)) / q99(var, q))
    if fask is not None:
        off = np.asarray(fask)[~np.eye(len(fask), dtype=bool)]
        nz = off[off > 0]
        d['fask_saturated_fraction'] = float(np.mean(nz >= 0.999)) if nz.size else 0.0
        if q99(fask, q) > 0:
            d['fask_max_over_q99'] = float(np.max(np.abs(fask)) / q99(fask, q))
    if isinstance(residuals, dict):        # iec_person's residual_shape: per-region skew and excess kurtosis
        sk = np.abs(np.asarray(residuals['skew'], dtype=float))
        n_lag = len(X) - len(runs)            # residuals exist for lag pairs only (runs is a list by now)
        d['residual_skew_median'] = float(np.median(sk))
        d['residual_kurtosis_median'] = float(np.median(np.asarray(residuals['excess_kurtosis'], dtype=float)))
        d['residual_skew_fraction'] = float(np.mean(sk > 2.0 * np.sqrt(6.0 / max(n_lag, 1))))
    elif residuals is not None:
        R = np.asarray(residuals, dtype=float)
        sk = np.abs(stats.skew(R, axis=0))
        d['residual_skew_median'] = float(np.median(sk))
        d['residual_kurtosis_median'] = float(np.median(stats.kurtosis(R, axis=0)))
        d['residual_skew_fraction'] = float(np.mean(sk > 2.0 * np.sqrt(6.0 / R.shape[0])))
    return d


def check_input(X, tr, runs=None, var=None, fask=None, residuals=None, recipe_name='hcp_rest_mmp360', state='rest',
                   levels=None, atlas=None, split=False, names=None):
    """How your data differ from the reference data, the HCP young adult resting scans the defaults were made on
    (ICA-FIX, MMP-360, TR 0.72 s, runs of 1,200 frames). Nothing it flags stops a run. It raises only on input it cannot
    read: X that is not time x regions, a tr that is not a number, an unknown recipe_name.

    Returns a dict with 'diagnostics' (see `diagnostics`), 'notes' and, with split=False (default), 'flags', one list
    of strings. With split=True, 'flags' is replaced by two lists: 'preprocessing', where the preprocessing differs from
    the recommended one or the data cannot be read (filtering, global signal regression, runs that do not add up, too
    few lag pairs for the regions), and 'differs', where the input is fine but differs from the reference
    data (region count, run length, the edge-distribution keys). With levels given it also has 'state'.

    Each diagnostics key is compared with the reference people's 1st-99th percentile (recipe['reference']['range']); a
    key without a range is reported, not flagged, and a key that could not be computed is flagged with the reason. A
    filtering key out of range in the direction a filter pushes it says the input may be filtered. global_signal_share
    below GLOBAL_SHARE_FLOOR is flagged as global signal regression. Censoring or frame deletion, cosine-basis
    regressors and a Butterworth high-pass cannot be seen in the data, so an empty list does not rule them out.

    atlas: a shipped map ('mmp360', 'schaefer200', 'schaefer400', 'gordon333'; iec.datasets.list_maps). On a shipped
    map, a region count other than 360 is a note. With atlas=None and the region count of a shipped map, the flag
    suggests passing atlas=. Any other count is flagged, since the mixing weights were made on MMP-360. Levels fix V1
    at 0: off MMP-360, give hierarchy_levels the V1 rows (zero=) or the shipped atlas (atlas=).

    tr: never flagged. Within 0.05 s of 1.44, 2.16 or 2.88 s, the ranges measured at that TR are used
    (recipe['reference']['by_tr']). Within 0.05 s of a measured TR, f99_hz is compared as a fraction of the Nyquist
    frequency, the range's at the TR it was measured at and yours at your TR, so a TR a little off the measured one
    does not read as filtering. At other TRs the ranges that move with the TR are reported without comparison and the
    filtering check uses f99_frac (f99_hz over the Nyquist frequency). Away from the base TR (0.72 s), a note says how
    far the TR alone moves the resting hierarchy where the recipe holds that measurement, and that no measurement
    exists where it does not.

    Scale: the construction expects the scale of iec.parcel_series (every grayordinate z-scored within its run, then the parcel
    mean). When every region's SD is 1 within every run or over the whole series, the series looks z-scored per region,
    which reweights each coupling by the ratio of the two regions' SDs and changes the VAR's direction: a preprocessing
    flag says so. With a reference range 'series_sd_median' in the recipe, a median SD below half the base TR's low end or
    above twice its high end is a preprocessing flag at any region count or TR, and one between those bounds but outside the
    range is a difference, reported at the reference's region count only.

    state, levels, names: levels is a group hierarchy, one entry per region in the shipped map's order (mmp360 right
    hemisphere first, the others left first). Pass names= (your regions' names, in the order of levels) to have that
    order checked against iec.datasets.fetch_hierarchy(atlas)['names']. Without names the order is assumed. The note
    gives the levels' Spearman with the shipped resting map. When that map's default column is the published
    hierarchy (mmp360), it also gives HCP's own rebuild's agreement with it, the most to expect. The other maps' default
    column is the default construction's own rebuild, so no such number applies there. The TR-alone numbers compare a group map rebuilt at one TR with one rebuilt at
    0.72 s from the same HCP people. Three things lower your agreement: the TR, the state, and your group's own sampling
    noise, which grows with fewer people and shorter scans. The bootstrap over people, weight_sensitivity(people=...),
    measures the last. With state='rest', compare your number with the TR-alone one: a gap well beyond it says
    something about the data. With another state, tr_share_of_drop is the share of the drop the TR alone explains, and
    the rest is an upper bound on the share left for state, since sampling noise also lowers the agreement."""
    r = _recipe(recipe_name)
    v = r.get('reference') or {}
    d = diagnostics(X, tr, runs, var, fask, residuals)
    preprocessing, outside, notes = [], [], []
    if np.isfinite(d.get('constant_regions', float('nan'))) and d['constant_regions'] > 0:
        flat = np.flatnonzero(np.ptp(np.asarray(X, dtype=float), axis=0) == 0)
        what = (f"region {flat[0]} is" if flat.size == 1 else
                f"regions {', '.join(str(i) for i in flat[:10])}{' ...' if flat.size > 10 else ''} are")
        notes.append(f"{what} constant (an empty parcel?): left out of the data diagnostics, and the estimators "
                     "refuse a constant region")
    if np.isfinite(d.get('constant_in_a_run_regions', float('nan'))) and d['constant_in_a_run_regions'] > 0:
        Xa = np.asarray(X, dtype=float)
        flat = np.flatnonzero(_flat_in_a_run(Xa, _usable_runs(Xa, [int(x) for x in runs] if runs is not None
                                                            else [len(Xa)])))
        what = (f"region {flat[0]} is" if flat.size == 1 else
                f"{flat.size} regions ({', '.join(str(i) for i in flat[:10])}{' ...' if flat.size > 10 else ''}) are")
        notes.append(f"{what} constant within at least one run: left out of global_signal_share and the scale check. "
                     "Check that run's parcellation")
    n = int(d['regions'])
    maps = _shipped_maps()
    shipped = isinstance(atlas, str) and atlas in maps
    map_name = atlas if shipped and maps[atlas] == n else next((a for a, k in maps.items() if k == n), None)
    state_note, state_out = _state_check(v, d['tr'], state, levels, map_name, names)
    sd_base = (v.get('range') or {}).get('series_sd_median')  # the series' scale does not move with the TR
    cal_tr = v.get('tr')
    measured = _measured_trs(v)
    match = _tr_block(v, d['tr'])
    if match is not None:
        tr_used, block = match
        cal_tr = tr_used
        v = {**v, **block}
        v.pop('tr', None)
        notes.append(f"TR {d['tr']:g} s; compared with the ranges measured at {tr_used:g} s (HCP data decimated "
                     "to that TR)")
    off_base = 'tr' in v and abs(d['tr'] - v['tr']) > _SAME_TR
    tr_dependent = off_base and match is None  # more than _SAME_TR from every measured TR
    if 'frames_min' in v and not tr_dependent and d['frames_min_run'] < v['frames_min']:
        outside.append(f"runs of {d['frames_min_run']:.0f} frames{_seconds(d['frames_min_run'], d['tr'])}; the "
                       f"reference runs are {v['frames_min']} frames{_seconds(v['frames_min'], cal_tr)}")
    if runs is None and 'frames_min' in v and len(X) > v['frames_min']:
        notes.append("runs not given: run lengths and joins were not checked")
    cal_n = v.get('regions')
    pinned = (". Levels fix V1 at 0, so read them with hierarchy_levels(M, zero=<the V1 rows>), or atlas= for a "
              "shipped atlas")
    listing = ', '.join(f'{a} ({k} regions)' for a, k in maps.items())
    if atlas is not None and not shipped:
        outside.append(f"atlas {atlas!r} is not a shipped map ({listing}); the mixing weights were made on MMP-360"
                       + pinned)
    elif atlas is not None and maps[atlas] != n:
        outside.append(f"{n} regions, but the shipped {atlas} map has {maps[atlas]}: check that the series was "
                       "parcellated with that atlas")
    elif cal_n is not None and n != cal_n:
        if atlas is not None:
            notes.append(f"{n} regions on the shipped {atlas} map; the mixing weights were made on {cal_n} regions")
        elif map_name is not None:
            outside.append(f"{n} regions; the mixing weights were made on {cal_n}. If this is the shipped {map_name} "
                           f"map, pass atlas={map_name!r}" + pinned)
        else:
            outside.append(f"{n} regions; the mixing weights were made on {cal_n}, and no shipped map has this many "
                           "regions" + pinned)
    spans = _usable_runs(np.asarray(X), [int(x) for x in runs] if runs is not None else [len(X)])
    if spans is not None:
        pairs, half = sum(b - a - 1 for a, b in spans), int(np.ceil(len(X) / 2))
        if pairs <= n or half <= n:
            preprocessing.append(f"{pairs} lag pairs and FASK subsamples of {half} frames for {n} regions: too few to "
                              "estimate well. Use more runs, or a map with fewer regions (the coarsest shipped map is "
                              "Schaefer 200)")
    rng = dict(v.get('range') or {})
    rng.pop('series_sd_median', None)
    sd_range = (v.get('range') or {}).get('series_sd_median', sd_base)  # a block's own range, else the base one
    unmeasured = sorted(k for k, p in rng.items() if p is None)
    for k in unmeasured:
        rng.pop(k)
    shown = [k for k in unmeasured if k in d]  # a key not computed here (no fask given) needs no note
    if shown:
        at = f" at {tr_used:g} s" if match is not None else ""
        notes.append(f"{', '.join(shown)} reported but not compared: no reference range{at}")
    if tr_dependent:
        moved = [k for k in rng if k in d]  # every range was measured at one TR (the by_tr blocks carry them all)
        keep = rng.get('f99_frac')
        rng.clear()
        rng['f99_frac'] = [F99_FRAC_FLOOR_OTHER_TR, (F99_FRAC_RANGE if keep is None else keep)[1]]
        if 'frames_min' in v:
            moved.append('frames_min')
        if moved:
            nearest = min(measured, key=lambda t: abs(d['tr'] - t)) if measured else v['tr']
            note = (f"TR {d['tr']:g} s lies more than {_SAME_TR:g} s from every measured TR (nearest {nearest:g} s): "
                    f"{', '.join(moved)} reported but not compared, since their ranges move with the TR and are not "
                    f"comparable at {d['tr']:g} s; the filtering check uses f99_frac, with a floor of "
                    f"{F99_FRAC_FLOOR_OTHER_TR:g} since short runs at slow TRs sit below the HCP range unfiltered")
            if 'frames_min' in v:
                note += (f". Your shortest run is {d['frames_min_run']:.0f} frames"
                         f"{_seconds(d['frames_min_run'], d['tr'])}; the reference runs were {v['frames_min']} "
                         f"frames{_seconds(v['frames_min'], v['tr'])} at {v['tr']:g} s")
            notes.append(note)
    missing = []
    for k, (lo, hi) in rng.items():
        if k not in d:
            continue
        if not np.isfinite(d[k]):
            missing.append(k)
            continue
        if k == 'f99_hz' and _finite_number(cal_tr) and cal_tr > 0 and np.isfinite(d.get('f99_frac', np.nan)):
            # the range was measured at cal_tr and your TR may differ by up to _SAME_TR: compare fractions of Nyquist
            nyq = 0.5 / cal_tr
            lo_f, hi_f, x = lo / nyq, hi / nyq, d['f99_frac']
            if lo_f <= x <= hi_f or (x > hi_f and _at_nyquist(hi, cal_tr)):
                continue
            filtered = x < lo_f
            (preprocessing if filtered else outside).append(
                f"f99_hz {d[k]:.3g} is {x:.3g} of the Nyquist frequency at {d['tr']:g} s, outside the reference range "
                f"({lo_f:.3g}-{hi_f:.3g} of the Nyquist frequency, measured at {cal_tr:g} s)"
                + (_FILTER_NOTE if filtered else ""))
            continue
        if not lo <= d[k] <= hi:
            side = 'low' if d[k] < lo else 'high'
            if tr_dependent and k == 'f99_frac' and side == 'high':
                continue  # unfiltered data at another TR reach the Nyquist frequency
            if k == 'f99_hz' and side == 'high' and _at_nyquist(hi, cal_tr):
                continue  # a top at the Nyquist frequency is no bound; the lower bound detects low-pass filtering
            filtered = _FILTERED_SIDE.get(k) == side or (k == 'f99_frac' and side == 'low')
            (preprocessing if filtered else outside).append(
                f"{k} {d[k]:.3g} outside the reference range ({lo:.3g}-{hi:.3g})"
                + (_FILTER_NOTE if filtered else ""))
    gs = d.get('global_signal_share', float('nan'))
    if np.isfinite(gs) and gs < GLOBAL_SHARE_FLOOR:
        preprocessing.append(f"global_signal_share {gs:.3g} below {GLOBAL_SHARE_FLOOR:g}: the global signal looks removed "
                          "(global signal regression); the defaults were made without it")
    elif not np.isfinite(gs) and 'global_signal_share' not in rng:
        missing.append('global_signal_share')
    _scale_flags(d, sd_range, sd_base, n == cal_n, preprocessing, outside, missing)
    if missing:
        preprocessing.append(f"{', '.join(missing)} could not be computed: {_nan_reason(X, runs)}")
    if state_note:
        notes.append(state_note)
    out = {'diagnostics': d}
    if split:
        out.update(preprocessing=preprocessing, differs=outside)
    else:
        out['flags'] = preprocessing + outside
    out['notes'] = notes
    if state_out is not None:
        out['state'] = state_out
    return out


# the openings of check_input's scale flags, so a caller whose readout does not depend on scale can leave them out
SCALE_FLAGS = ('series_sd_median', "every region's SD is 1")


def _scale_flags(d, sd_range, sd_base, at_reference_regions, preprocessing, outside, missing):
    """check_input's scale checks for the default construction (see check_input), appended to the lists given.
    sd_range is the series_sd_median range at the TR compared, sd_base the base TR's, which sets the gross bounds."""
    off_1 = d.get('series_sd_off_1', float('nan'))
    zscored = bool(np.isfinite(off_1) and off_1 <= ZSCORED_SD_TOL)
    if zscored:
        preprocessing.append("every region's SD is 1 (within every run, or over the whole series): the series looks "
                             "z-scored per region. The "
                             "default VAR expects the scale iec.parcel_series gives (every grayordinate z-scored within "
                             "its run, then the parcel mean), and z-scoring per region changes the VAR's direction")
    pair = lambda p: isinstance(p, (list, tuple)) and len(p) == 2 and all(_finite_number(x) for x in p)
    if not pair(sd_range):
        return
    if not pair(sd_base):
        sd_base = sd_range
    sd = d.get('series_sd_median', float('nan'))
    if not np.isfinite(sd):
        missing.append('series_sd_median')
        return
    # the default ridge is fixed in absolute units, so a factor of two in scale moves its effective strength fourfold
    lo, hi = sd_base[0] / 2.0, 2.0 * sd_base[1]
    if not lo <= sd <= hi:
        if not zscored:  # a series z-scored per region is flagged above
            preprocessing.append(f"series_sd_median {sd:.3g} is far from the scale iec.parcel_series gives (reference "
                                 f"{sd_base[0]:.3g}-{sd_base[1]:.3g}, flagged outside {lo:.3g}-{hi:.3g}): the "
                                 "default VAR's ridge is fixed in absolute units. Prepare the series with "
                                 "iec.parcel_series")
    elif at_reference_regions and not sd_range[0] <= sd <= sd_range[1]:
        outside.append(f"series_sd_median {sd:.3g} outside the reference range ({sd_range[0]:.3g}-{sd_range[1]:.3g}), "
                       "within a factor of two of it")


# a flat (white) spectrum puts f99_hz at 0.99 of the Nyquist frequency, the highest an unfiltered series reaches
_WHITE_F99_FRAC = 0.99


def _at_nyquist(hi, tr):
    """True when an f99_hz upper bound lies at the Nyquist frequency of the TR it was measured at."""
    return _finite_number(tr) and tr > 0 and hi >= _WHITE_F99_FRAC * (0.5 / tr) * (1 - 1e-9)


def _seconds(frames, tr):
    """' (N s)' for a run of frames at tr, or '' when tr is not a positive finite number."""
    return f" ({frames * tr:.0f} s)" if _finite_number(tr) and tr > 0 else ""


def _measured_trs(v):
    """The base TR and the TRs of the usable by_tr blocks."""
    out = [float(v['tr'])] if _finite_number(v.get('tr')) else []
    by_tr = v.get('by_tr')
    base_range = v.get('range') if isinstance(v.get('range'), dict) else {}
    for key, block in (by_tr.items() if isinstance(by_tr, dict) else ()):
        try:
            t = float(key)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(t) and _usable_block(block, base_range):
            out.append(t)
    return out


def _shipped_maps():
    """{atlas: region count} of the shipped resting maps; empty when the index cannot be read."""
    try:
        from . import datasets
        return {m['atlas']: int(m['n_regions']) for m in datasets.list_maps()
                if m.get('state', 'rest') == 'rest'}
    except Exception:  # never raise from a check
        return {}


def _tr_alone(v, tr, tol=_SAME_TR):
    """(TR, agreement, outside, between) for what the TR alone does to the resting hierarchy. The measured TRs are the
    base TR (agreement 1.0) and the by_tr entries with a finite 'hierarchy_vs_base'. Within tol of one, it is that TR
    and its agreement. More than tol outside the measured TRs, it is the nearest one, with outside True. Between two
    measured TRs and more than tol from both, no measurement exists: TR and agreement are None and between holds the
    two neighbours. With no usable by_tr entry, only a TR within tol of the base TR is known. None when nothing is
    known or tr is not a finite number."""
    if not _finite_number(tr):
        return None
    base = float(v['tr']) if _finite_number(v.get('tr')) else None
    measured = []
    by_tr = v.get('by_tr')
    for key, block in (by_tr.items() if isinstance(by_tr, dict) else ()):
        try:
            t = float(key)
        except (TypeError, ValueError, OverflowError):
            continue
        agree = block.get('hierarchy_vs_base') if isinstance(block, dict) else None
        if np.isfinite(t) and _finite_number(agree):
            measured.append((t, float(agree)))
    if not measured:
        return (base, 1.0, False, None) if base is not None and abs(tr - base) <= tol else None
    cands = ([(base, 1.0)] if base is not None else []) + measured
    t, agree = min(cands, key=lambda c: abs(tr - c[0]))  # a tie keeps the base TR
    lo, hi = min(c[0] for c in cands), max(c[0] for c in cands)
    outside = bool(tr < lo - tol or tr > hi + tol)
    if abs(tr - t) <= tol or outside:
        return t, agree, outside, None
    below = max(c[0] for c in cands if c[0] < tr)
    above = min(c[0] for c in cands if c[0] > tr)
    return None, None, False, (below, above)


_ORDER = "the shipped map's order, MMP-360 right hemisphere first and the others left first"


def _rebuild_agreement(meta):
    """The ceiling for levels compared with a map's default column: HCP's own rebuild's agreement with the published
    hierarchy (meta 'rebuild_vs_published'), only when the default column is that hierarchy (meta 'level_source' is
    'published'). A recorded number, or the 'spearman' of a recorded dict, as a float; None otherwise."""
    if not isinstance(meta, dict) or meta.get('level_source') != 'published':
        return None
    x = meta.get('rebuild_vs_published')
    if isinstance(x, dict):
        x = x.get('spearman')
    return float(x) if _finite_number(x) else None


def _ceiling_text(ceiling, used):
    """The sentence on HCP's own rebuild's agreement with the shipped map."""
    return f". HCP's own rebuild agrees with the shipped {used} map at Spearman {ceiling:.2f}, the most to expect"


def _levels_vs_rest_map(levels, atlas=None, names=None):
    """(Spearman, None, map, ceiling) of levels with the default column of the shipped resting map whose region count
    matches theirs (atlas breaks a tie), or (None, why not, map or None, ceiling). ceiling is _rebuild_agreement's
    reading of the map's sidecar (a number or None). names, when given, must match the
    map's region names entry by entry. Never raises."""
    try:
        lv = np.asarray(levels, dtype=float).ravel()
    except Exception as e:  # a bad levels argument: report, never raise
        return None, f'levels not compared ({type(e).__name__}: {e})', None, None
    maps = _shipped_maps()
    hits = [a for a, k in maps.items() if k == lv.size]
    if not hits:
        listing = ', '.join(f'{a} {k}' for a, k in maps.items())
        return None, (f'levels has {lv.size} entries and no shipped map has that many regions ({listing}): '
                      'not compared'), None, None
    name = atlas if atlas in hits else hits[0]
    try:
        from . import datasets
        h = datasets.fetch_hierarchy(name)
        ref = np.asarray(h[h['meta'].get('default_column') or 'level'], dtype=float)
        ceiling = _rebuild_agreement(h['meta'])
    except Exception as e:  # an unreadable map: report, never raise
        return None, f'levels not compared ({type(e).__name__}: {e})', name, None
    if names is not None:
        try:
            a, b = [str(x) for x in np.asarray(h['names']).tolist()], [str(x) for x in np.asarray(names).ravel().tolist()]
        except Exception as e:  # a bad names argument: report, never raise
            return None, f'levels not compared (names: {type(e).__name__}: {e})', name, ceiling
        bad = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
        if len(a) != len(b) or bad:
            return None, (f"names do not match the {name} map's, so the levels were not compared: {len(b)} against "
                          f"{len(a)} regions, first mismatches as (row, map, yours) {[(i, a[i], b[i]) for i in bad[:5]]}"
                          f". Put the levels in {_ORDER}"), name, ceiling
    ok = np.isfinite(lv) & np.isfinite(ref)
    if ok.sum() < 3 or np.ptp(lv[ok]) == 0:
        return None, 'levels has too few finite, varying entries: not compared', name, ceiling
    return float(stats.spearmanr(lv[ok], ref[ok])[0]), None, name, ceiling


_SAMPLING = ("A third source of disagreement, beside the TR and the state, is your group's own sampling noise, which "
             "grows with fewer people and shorter scans. The bootstrap over people, iec.weight_sensitivity(people=...), "
             "measures it")


def _state_check(v, tr, state, levels, atlas='mmp360', names=None):
    """The note on the TR and the state (see check_input), and the numbers behind it (None without levels). atlas
    is the shipped map the series is on (None when no shipped map matches its region count). At the base TR the
    note keeps only the levels' agreement with the resting map, and there is no note without levels."""
    alone = _tr_alone(v, tr)
    rho, why, used, ceiling = (_levels_vs_rest_map(levels, atlas, names) if levels is not None
                               else (None, None, atlas, None))
    rest = isinstance(state, str) and state == 'rest'
    if used is not None:
        rest_map = f"the {used} resting map (iec.datasets.fetch_hierarchy({used!r}))"
    else:
        rest_map = "the shipped resting map of your atlas (none matches its region count; iec.datasets.list_maps())"
    base = float(v['tr']) if _finite_number(v.get('tr')) else None
    at_base = f'{base:g} s' if base is not None else 'the base TR'
    same_tr = alone is not None and base is not None and alone[0] == base and abs(tr - base) <= _SAME_TR
    known = alone is not None and alone[1] is not None  # a TR-alone number exists for this TR
    if alone is None:
        said = f'TR alone (how far the TR by itself moves the group hierarchy): no measurement near TR {tr!r} s'
    elif same_tr:
        said = ''
    elif alone[3] is not None:
        said = (f'TR alone (how far the TR by itself moves the group hierarchy): no measurement at {tr:g} s, which '
                f'lies between the measured TRs {alone[3][0]:g} s and {alone[3][1]:g} s')
    elif base is not None and alone[0] == base:
        said = f'TR alone: the measured TR nearest to {tr:g} s is the base TR ({at_base}), where the agreement is 1'
    else:
        said = (f'TR alone: on HCP resting data decimated to {alone[0]:g} s, the group hierarchy rebuilt there agrees '
                f'with the one rebuilt at {at_base} at Spearman {alone[1]:.2f}. Both are rebuilds from the same '
                'people, so this compares rebuild with rebuild')
    if alone is not None and alone[2]:
        said += f' ({tr:g} s lies outside the TRs measured, so this is the nearest one, not a value at {tr:g} s)'
    full_map = rest_map
    if rho is not None:
        said += f'. Your levels agree with {rest_map} at Spearman {rho:.2f}'
        if names is None:
            said += f'. Your levels are taken to be in {_ORDER}. Pass names= to check it'
        if ceiling is not None:
            said += _ceiling_text(ceiling, used)
    elif why:
        said += '. ' + why[0].upper() + why[1:]
    said = said.lstrip('. ')
    share = None
    if rho is not None:
        rest_map = f'the {used} resting map'  # named in full once
    if rest and not known:
        note = (f"state 'rest'. {said}. With no TR-alone number here, read your group hierarchy's agreement with "
                f'{rest_map} with care: only a large gap says something real about the data, or something wrong in them')
    elif rest:
        note = (f"state 'rest'. {said}. Read your group hierarchy's agreement with {rest_map} against the TR-alone "
                'number: a gap well beyond it says something real about the data, or something wrong in them')
    else:
        if known and rho is not None and rho < 1:
            share = float(min(1.0, max(0.0, (1.0 - alone[1]) / (1.0 - rho))))
            part = (f'TR alone would explain {share:.0%} of the drop from 1, and at most {1 - share:.0%} is left for '
                    'state. That is an upper bound, since sampling noise takes its own share')
        elif not known:
            part = 'with no TR-alone measurement at this TR, the drop cannot be split between the TR and the state'
        else:
            part = ('TR alone would explain the share (1 - TR-alone agreement) / (1 - your agreement) of it, and the '
                    'rest is an upper bound on the share left for state, since sampling noise takes its own share')
        note = (f'state {state!r}. {said}. Read your hierarchy\'s agreement with {rest_map} as state dependence: '
                + part)
    if same_tr:  # the TR alone moves nothing here: only the agreement, and no note without levels
        if levels is None:
            return None, None
        note = f'state {state!r}. ' + (said if rho is not None else f'Your levels and {full_map}: {why}')
    if levels is not None:
        note += '. ' + _SAMPLING
    if levels is None:
        return note, None
    return note, {'state': state, 'tr_alone': None if alone is None else {'tr': alone[0], 'spearman': alone[1],
                                                                          'outside_measured': alone[2],
                                                                          'between': None if alone[3] is None
                                                                          else list(alone[3])},
                  'levels_vs_rest_map': rho, 'map': used, 'tr_share_of_drop': share, 'rebuild_vs_published': ceiling}


def _nan_reason(X, runs):
    """Why the data-derived diagnostics came out NaN, in words."""
    X = np.asarray(X, dtype=float)
    if runs is not None:
        total = int(sum(int(x) for x in runs))
        if total != len(X):
            return f"the runs add up to {total} frames, X has {len(X)}"
        if not any(int(x) >= 2 for x in runs):
            return "no run has 2 frames or more"
    bad = np.flatnonzero(~np.all(np.isfinite(X), axis=0))
    if bad.size:
        return f"regions {', '.join(str(i) for i in bad[:10])}{' ...' if bad.size > 10 else ''} hold NaN or inf"
    flat = np.flatnonzero(np.ptp(X, axis=0) == 0) if len(X) else np.array([], int)
    if flat.size:
        return f"regions {', '.join(str(i) for i in flat[:10])}{' ...' if flat.size > 10 else ''} are constant"
    return "the series is too short or degenerate"


def _finite_number(x):
    return isinstance(x, numbers.Real) and not isinstance(x, bool) and bool(np.isfinite(x))


def _usable_block(block, base_range):
    """True when a by_tr block can be used: a dict whose 'range' covers every key of the base range, each with a pair
    of finite numbers or None (no finite range at that TR; never for a filtering key), and whose 'frames_min', if
    present, is a finite number. A block need not carry 'series_sd_median', since the series' scale does not move with
    the TR."""
    if not isinstance(block, dict) or not isinstance(block.get('range'), dict):
        return False
    if 'frames_min' in block and not _finite_number(block['frames_min']):
        return False
    rng = block['range']
    if not all(k in rng for k in base_range if k != 'series_sd_median'):  # the scale does not move with the TR
        return False
    return all((p is None and k not in FILTER_KEYS) or
               (isinstance(p, (list, tuple, np.ndarray)) and len(p) == 2 and all(_finite_number(x) for x in p))
               for k, p in rng.items())


def _tr_block(v, tr, tol=_SAME_TR):
    """(TR, block) of the recipe's usable by_tr entry nearest to tr, or None when tr is within tol of the base TR, or
    no usable entry lies within tol. Entries whose key is not a number or whose block is not usable are skipped."""
    by_tr = v.get('by_tr')
    if not isinstance(by_tr, dict) or not np.isfinite(tr):
        return None
    if 'tr' in v and abs(tr - v['tr']) <= tol:
        return None
    base_range = v.get('range') if isinstance(v.get('range'), dict) else {}
    best = None
    for key, block in by_tr.items():
        try:
            t = float(key)
        except (TypeError, ValueError, OverflowError):
            continue
        if np.isfinite(t) and abs(tr - t) <= tol and _usable_block(block, base_range):
            if best is None or abs(tr - t) < abs(tr - best[0]):
                best = (t, block)
    return best
