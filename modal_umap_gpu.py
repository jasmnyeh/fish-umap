#!/usr/bin/env python
"""
Memory-friendly UMAP + HDBSCAN for soundscape_IR feature files.

Same analysis as the "Diversity assessment" cell of the notebook
(row-wise min-max scaling, 1-D UMAP with correlation metric on temporal-rhythm
and spectral features, HDBSCAN on the two UMAP coordinates), but:
  * features are held as float32,
  * UMAP is fitted on a sample of detections (by day, by hour, or every k-th; see
    --sample-method) and the remaining detections are projected with .transform() in chunks,
  * HDBSCAN is fitted on the same sample and the rest is assigned with
    hdbscan.approximate_predict() (or clustered in full with --cluster-all),
  * with --gpu (started as `python -m cuml.accel umap_cluster.py ... --gpu`), UMAP runs on
    an NVIDIA GPU; UMAP then uses cosine on centred rows (= correlation),
  * --save-umap / --umap-only / --from-umap split the work in two: UMAP (e.g. on the GPU),
    then HDBSCAN in a separate CPU run. cuML's GPU HDBSCAN compares every pair of points
    (brute force), which takes hours for millions of points; CPU HDBSCAN on 2-D points
    uses a k-d tree and takes minutes.

Usage
-----
python umap_cluster.py test1.mat test2.mat --out UMAP_coordinates.csv
python umap_cluster.py test1.mat test2.mat --n-fit 300000 --n-neighbors 50
python umap_cluster.py test1.mat test2.mat --html Fish_sound_diversity.html

Requires: numpy, scipy, pandas, umap-learn, hdbscan (+ plotly for --html)
"""
# ---------------------------------------------------------------------------
# Imports that every part of the script needs. Heavy libraries (umap, hdbscan,
# plotly) are imported later, inside the functions that use them, so that
# cuml.accel (GPU mode) is already active by the time they are loaded.
# ---------------------------------------------------------------------------
import argparse              # reads the command-line options (--n-fit, --gpu, ...)
import gc                    # "garbage collector": lets us free memory right away
import time                  # used for the HH:MM:SS timestamps in the log

import numpy as np           # arrays and maths
import pandas as pd          # tables; used to write the CSV
from scipy.io import loadmat # reads MATLAB .mat files


def log(msg):
    # Print a message with the current time in front, e.g. "05:43:17 loading ...".
    # flush=True sends it out immediately, so it shows up in the Modal log while running.
    print(time.strftime('%H:%M:%S'), msg, flush=True)


# ===========================================================================
# 1. LOADING THE FEATURE FILES
# ===========================================================================
def load_features(files):
    """Load and merge feature .mat files saved with save_parameters().feature_extraction."""
    t_all, pi_all, sp_all = [], [], []   # one list per variable; each file adds one piece
    PI = f = None                         # lag axis (ms) and frequency axis (Hz); same in every file
    for fn in files:                      # go through the .mat files one at a time
        log(f'loading {fn}')
        d = loadmat(fn)['save_features']  # the struct saved by the notebook under 'save_features'
        # Column 0 of 'detection' is each detection's time. float64 keeps full precision,
        # which dates need (about 739,950 days with fractions of a second).
        t = np.asarray(d['detection'].item())[:, 0].astype(np.float64)
        if t.max() > 1e7:  # stored in seconds rather than MATLAB days
            t = t / 86400                 # 86,400 seconds per day -> convert to days
        t_all.append(t)
        # Feature tables as float32 (half the memory of float64; precision is plenty here)
        pi_all.append(np.asarray(d['PI_result'].item(), dtype=np.float32))        # rhythm features
        sp_all.append(np.asarray(d['spectral_result'].item(), dtype=np.float32))  # spectra
        PI = np.asarray(d['PI'].item()).ravel()   # lag values (ms) for the PI_result columns
        f = np.asarray(d['f'].item()).ravel()     # frequencies (Hz) for the spectral columns
        del d                             # drop the raw file contents ...
        gc.collect()                      # ... and free that memory before loading the next file

    t = np.concatenate(t_all)             # all times from all files in one array
    # Row order that sorts detections by time. 'stable' keeps rows with equal times in
    # their original order, so the order is the same every run.
    order = np.argsort(t, kind='stable')
    pi = np.vstack(pi_all)[order]         # stack the files' rhythm tables, then sort by time
    del pi_all                            # free the unsorted pieces
    gc.collect()
    sp = np.vstack(sp_all)[order]         # same for the spectra
    del sp_all
    gc.collect()
    return t[order], pi, sp, PI, f        # times, rhythm table, spectra table, lag axis, freq axis


# ===========================================================================
# 1b. OPTIONAL: FEWER FEATURE DIMENSIONS
# ===========================================================================
def reduce_features(pi, sp, PI, f, f_keep=None, pi_bin=None, pi_max=None, pool='mean'):
    """Keep only frequencies in f_keep=[lo, hi] Hz, and merge rhythm lags into pi_bin-ms bins
    (up to pi_max ms). Returns the new pi, sp, PI (bin centres, ms) and f (Hz)."""
    if f_keep is not None:
        cols = np.flatnonzero((f >= f_keep[0]) & (f <= f_keep[1]))   # bins inside the range
        if len(cols) == 0:
            raise SystemExit(f'no frequency bins between {f_keep[0]} and {f_keep[1]} Hz')
        sp, f = np.ascontiguousarray(sp[:, cols]), f[cols]
        log(f'spectral features: kept {len(f)} bins, {f[0]:.1f}-{f[-1]:.1f} Hz')
    if pi_max is not None:
        if pi_max > PI.max() + 1e-9:
            raise SystemExit(f'--pi-max {pi_max} ms is beyond the computed lags (up to {PI.max():.2f} ms); '
                             f'longer lags need new features from soundscape_IR')
        cols = np.flatnonzero(PI <= pi_max)
        pi, PI = pi[:, cols], PI[cols]
    if pi_bin is not None:
        edges = np.arange(np.floor(PI.min() / pi_bin) * pi_bin, PI.max() + pi_bin, pi_bin)
        b = np.digitize(PI, edges) - 1                 # which bin each original lag falls in
        used = np.unique(b)
        starts = np.searchsorted(b, used)              # first original column of each bin (PI is sorted)
        if pool == 'max':                              # strongest value in each bin (keeps peak heights)
            pi = np.maximum.reduceat(pi, starts, axis=1)
        else:                                          # average of each bin
            pi = np.add.reduceat(pi, starts, axis=1) / np.bincount(b)[used][None, :]
        pi = pi.astype(np.float32)
        PI = edges[used] + pi_bin / 2                  # bin centres
        log(f'rhythm features: {len(PI)} bins of {pi_bin} ms ({pool}), '
            f'{edges[used[0]]:.2f}-{edges[used[-1]] + pi_bin:.2f} ms')
    return pi, sp, PI, f


# ===========================================================================
# 2. SCALING EACH DETECTION'S FEATURES TO 0-1 (same as the notebook's MinMaxScaler)
# ===========================================================================
def row_minmax_(X, chunk=200_000):
    """In-place equivalent of MinMaxScaler().fit(X.T).transform(X.T).T (each row to 0-1)."""
    for i in range(0, len(X), chunk):     # work through 200,000 rows at a time (saves memory)
        b = X[i:i + chunk]                # a view of these rows: changing b changes X
        mn = b.min(axis=1, keepdims=True) # each row's smallest value
        rng = b.max(axis=1, keepdims=True) - mn   # each row's range (largest - smallest)
        rng[rng == 0] = 1                 # flat rows: avoid dividing by zero (they become all 0)
        b -= mn                           # shift so each row's minimum is 0
        b /= rng                          # stretch so each row's maximum is 1
    return X


# ===========================================================================
# 3. CHOOSING THE DETECTIONS UMAP LEARNS FROM (the "fitting sample")
# ===========================================================================
def make_sample(t, method, n_fit, min_per_group, every, rng):
    """Choose the detections UMAP/HDBSCAN are fitted on (t must be sorted by time).

    method='day'   random sample, proportional within each recording day, >= min_per_group per day
    method='hour'  random sample, proportional within each hour of each day, >= min_per_group per hour,
                   so quiet (e.g. daytime) hours get a guaranteed share
    method='every' every k-th detection in time order (k = --every, or N / n_fit rounded up)
    """
    n = len(t)                            # total number of detections
    if method == 'every':
        # k = how many detections to step over each time; e.g. 4.3M / 300k -> every 15th
        k = every if every else max(1, int(np.ceil(n / n_fit)))
        return np.arange(0, n, k)         # row numbers 0, k, 2k, 3k, ...
    if n_fit >= n:                        # sample at least as big as the data:
        return np.arange(n)               # use every detection (as in the original notebook)
    if method == 'day':
        # MATLAB time is in days, so rounding down gives a day number per detection
        group = np.floor(t).astype(np.int64)
    elif method == 'hour':
        # times 24 = time in hours; rounding down gives an hour number (each hour of each day)
        group = np.floor(t * 24).astype(np.int64)
    else:
        raise ValueError(f'unknown sample method {method}')
    idx = []                              # collects the chosen row numbers, group by group
    for g in np.unique(group):            # each day (or hour) in turn
        rows = np.flatnonzero(group == g) # row numbers of the detections in this group
        # this group's share of the sample (same % for every group), but at least the minimum
        k = max(min_per_group, int(round(n_fit * len(rows) / n)))
        k = min(k, len(rows))             # can't take more than the group has
        idx.append(rng.choice(rows, size=k, replace=False))   # pick k of them at random
    return np.sort(np.concatenate(idx))   # all chosen rows, back in time order


# ===========================================================================
# 4. PREPARING ROWS FOR THE GPU (correlation -> cosine)
# ===========================================================================
def center_unit_rows(B):
    """Subtract each row's mean and scale it to length 1 (returns a float32 copy).

    For such rows, cosine distance == correlation distance of the original rows,
    and Euclidean distance == sqrt(2 * correlation distance) (same neighbour order).
    """
    B = B.astype(np.float32, copy=True)   # work on a copy, so the original features are untouched
    B -= B.mean(axis=1, keepdims=True)    # centre: each row's average becomes 0
    norm = np.linalg.norm(B, axis=1, keepdims=True)   # each row's length (square root of sum of squares)
    norm[norm == 0] = 1  # constant rows stay all-zero
    B /= norm                             # scale: each row's length becomes 1
    return B


# ===========================================================================
# 5. ONE 1-D UMAP (called once for rhythm features, once for spectra)
# ===========================================================================
def umap_1d(X, fit_idx, rest_idx, n_neighbors, chunk, gpu=False, seed=None, min_dist=0.1):
    # X        : feature table (one row per detection)
    # fit_idx  : row numbers of the fitting sample
    # rest_idx : row numbers of all other detections (placed afterwards with .transform)
    # Imported here, not at the top: in GPU mode cuml.accel must be active before umap
    # is imported, so that it can swap in the GPU version.
    import umap
    # low_memory is a CPU (pynndescent) option; leave it out on the GPU path so
    # cuml.accel has no reason to fall back to the CPU
    kw = {} if gpu else {'low_memory': True}   # extra settings passed to UMAP below
    # min_dist: how tightly UMAP may pack similar points (0 = as tight as possible; good for
    # clustering, since dense groups stay dense). 0.1 is UMAP's default, used by the notebook.
    kw['min_dist'] = min_dist
    if seed is not None:
        # Reproducible, but on the CPU umap-learn then runs single-threaded (much slower).
        # transform_seed (default 42) already fixes the randomness of .transform().
        kw['random_state'] = seed

    if not gpu:
        # ---- CPU path: exactly the notebook's settings ----
        prep = lambda B: B                # no preparation needed: rows go to UMAP as they are
        reducer = umap.UMAP(metric='correlation', n_components=1, n_neighbors=n_neighbors, **kw)
        log(f'  fitting UMAP (correlation) on {len(fit_idx):,} rows')
        t0 = time.time()
        reducer.fit(X[fit_idx])           # learn the 1-D map from the sample
        log(f'  fit finished in {(time.time() - t0) / 60:.1f} min')
    else:
        # ---- GPU path ----
        # cuML's UMAP uses NN-descent above 50,000 rows, which has no 'correlation' metric.
        # Centre + unit-normalise rows instead, then use cosine (identical to correlation);
        # if cosine is unsupported too, use euclidean (same neighbour ranking).
        prep = center_unit_rows           # every batch of rows goes through this before UMAP
        Xfit = prep(X[fit_idx])           # prepared copy of the fitting sample
        # count rows that are all zero after preparation (flat feature rows); just reported
        n_const = int((np.abs(Xfit).sum(axis=1) == 0).sum())
        if n_const:
            log(f'  note: {n_const:,} constant feature rows in the fitting set')
        reducer = None                    # stays None until a metric works
        for metric in ('cosine', 'euclidean'):   # try cosine first, then euclidean
            try:
                log(f'  fitting UMAP ({metric} on centred rows, GPU) on {len(fit_idx):,} rows')
                reducer = umap.UMAP(metric=metric, n_components=1, n_neighbors=n_neighbors, **kw)
                t0 = time.time()
                reducer.fit(Xfit)         # under cuml.accel this runs on the GPU
                log(f'  fit finished in {(time.time() - t0) / 60:.1f} min')
                break                     # it worked: stop trying metrics
            except (NotImplementedError, ValueError) as e:
                # cuML refused this metric (the error you saw for 'correlation'): log and try the next
                log(f'  metric {metric!r} not available on GPU: {e}')
                reducer = None
        if reducer is None:               # neither metric worked
            raise RuntimeError('no usable UMAP metric on the GPU')
        del Xfit                          # the prepared copy is no longer needed
        gc.collect()

    # ---- give every detection its UMAP value ----
    emb = np.empty(len(X), dtype=np.float32)   # one value per detection, filled in below
    emb[fit_idx] = reducer.embedding_[:, 0]    # the sample's values come straight from the fit
    for i in range(0, len(rest_idx), chunk):   # the rest: 100,000 detections at a time
        sel = rest_idx[i:i + chunk]            # row numbers in this batch
        # prepare the batch the same way as the sample (GPU path), then place it on the map
        emb[sel] = reducer.transform(prep(X[sel]))[:, 0]
        log(f'  transformed {min(i + chunk, len(rest_idx)):,}/{len(rest_idx):,}')
    del reducer                           # free UMAP's internal data (neighbour graph etc.)
    gc.collect()
    return emb                            # one UMAP coordinate per detection


# ===========================================================================
# 6. HEATMAP DATA: average features per slice of a UMAP axis
# ===========================================================================
def bin_by_umap(emb, X, width=0.5):
    """Mean feature row per `width`-wide slice of a 1-D UMAP axis.

    Same result as the notebook's
    matrix_operation().rescale(spec=np.hstack((np.sort(emb)[:,None], X[np.argsort(emb)])), time_reso=width):
    bins start at min(emb); empty bins are dropped; returns (bin start values, mean rows).
    """
    from scipy import sparse
    # slice number of each detection: 0 for the first 0.5 units above the minimum, 1 for the next, ...
    b = np.floor((emb - emb.min()) / width).astype(np.int64)
    # used = slice numbers that contain at least one detection;
    # inv  = for each detection, the position of its slice within 'used'
    used, inv = np.unique(b, return_inverse=True)
    # A 0/1 matrix (slices x detections) with a 1 where a detection belongs to a slice.
    # "sparse" stores only the 1s, so it is small even for millions of detections.
    onehot = sparse.csr_matrix((np.ones(len(b), dtype=np.float32), (inv, np.arange(len(b)))),
                               shape=(len(used), len(b)))
    sums = np.asarray(onehot @ X, dtype=np.float64)   # matrix product = sum of feature rows per slice
    counts = np.bincount(inv).astype(np.float64)      # number of detections per slice
    # start value of each slice on the UMAP axis, and the mean row (sum / count) per slice
    return used * width + emb.min(), sums / counts[:, None]


# ===========================================================================
# 6b. DIAGNOSTIC FIGURE: is there density structure for HDBSCAN to find?
# ===========================================================================
def save_diagnostic(path, umap_temporal, umap_spectral, title=''):
    """Histograms of each UMAP axis + 2-D density (log colour), saved as a PNG.

    Axis limits cover the central 99.9% of detections (not the few extreme outliers), so the
    main body fills each panel and plots from different runs are easier to compare. Each
    histogram uses 300 bars across that range; the title says how many detections fall outside.
    """
    import matplotlib
    matplotlib.use('Agg')                 # draw to a file; no screen needed
    import matplotlib.pyplot as plt

    def limits(v):
        lo, hi = np.percentile(v, [0.05, 99.95])   # ignore the most extreme 0.1%
        pad = 0.03 * (hi - lo)
        return lo - pad, hi + pad

    xl, yl = limits(umap_temporal), limits(umap_spectral)
    inside = ((umap_temporal >= xl[0]) & (umap_temporal <= xl[1]) &
              (umap_spectral >= yl[0]) & (umap_spectral <= yl[1]))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].hist(umap_temporal, bins=300, range=xl)   # detections per position, within the limits
    ax[0].set_title(f'UMAP-Temporal (full range {umap_temporal.min():.1f} to {umap_temporal.max():.1f})')
    ax[1].hist(umap_spectral, bins=300, range=yl)
    ax[1].set_title(f'UMAP-Spectral (full range {umap_spectral.min():.1f} to {umap_spectral.max():.1f})')
    h = ax[2].hexbin(umap_temporal[inside], umap_spectral[inside], gridsize=200, bins='log',
                     cmap='viridis', extent=(*xl, *yl))
    fig.colorbar(h, ax=ax[2], label='detections (log)')
    ax[2].set_title('2-D density')
    fig.suptitle(f'{title}\n{(~inside).sum():,} detections ({(~inside).mean():.2%}) outside the plotted area')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    log(f'saved diagnostic figure {path}')


# ===========================================================================
# 7. THE INTERACTIVE FIGURE (same layout as the notebook), saved as HTML
# ===========================================================================
def save_figure(path, umap_temporal, umap_spectral, cluster, temporal_matrix, spectral_matrix,
                PI, f, n_plot, rng, hide_noise=False):
    """Interactive figure laid out like the notebook's, saved as a standalone HTML file.
    hide_noise=True leaves the noise detections (cluster 0) out of the scatter."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    n = len(cluster)                      # number of detections
    # the detections that may be drawn: all of them, or only those in a cluster (not 0)
    shown = np.flatnonzero(cluster > 0) if hide_noise else np.arange(n)
    if len(shown) > n_plot:  # a browser cannot draw millions of points; plot a random subset
        idx = np.sort(rng.choice(shown, size=n_plot, replace=False))
    else:
        idx = shown                       # few enough: plot them all

    # 3x3 grid: big scatter top-left (2x2), tall heatmap right, wide heatmap bottom
    fig = make_subplots(rows=3, cols=3,
                        specs=[[{"rowspan": 2, "colspan": 2}, None, {"rowspan": 2}],
                               [None, None, None],
                               [{"colspan": 2}, None, {}]])
    # Scatter: one dot per plotted detection at (rhythm UMAP, spectral UMAP), coloured by cluster.
    # Scattergl draws with the graphics card in the browser, which handles many points better.
    fig.add_trace(go.Scattergl(x=umap_temporal[idx], y=umap_spectral[idx], mode='markers',
                               marker=dict(color=cluster[idx], opacity=0.3, colorscale='Viridis', size=4),
                               hovertemplate='Cluster: %{marker.color}<extra></extra>', name=''),
                  row=1, col=1)
    # Bottom heatmap: x = UMAP-Temporal slices, y = lag (ms), colour = mean autocorrelation
    fig.add_trace(go.Heatmap(z=temporal_matrix[1].T, x=temporal_matrix[0], y=PI,
                             coloraxis='coloraxis2'), row=3, col=1)
    # Right heatmap: x = frequency (Hz), y = UMAP-Spectral slices, colour = mean spectrum
    fig.add_trace(go.Heatmap(z=spectral_matrix[1], x=f, y=spectral_matrix[0],
                             coloraxis='coloraxis3'), row=1, col=3)
    # Axis ranges and labels, as in the notebook
    fig.update_xaxes(range=[np.min(umap_temporal), np.max(umap_temporal)], row=1, col=1)
    fig.update_yaxes(title_text='UMAP-Spectral features',
                     range=[np.min(umap_spectral), np.max(umap_spectral)], row=1, col=1)
    fig.update_xaxes(title_text='UMAP-Temporal rhythm features', row=3, col=1)
    fig.update_yaxes(title_text='Inter-pulse interval (ms)', row=3, col=1)
    fig.update_xaxes(title_text='Frequency (Hz)', row=1, col=3)
    title = 'Fish sound diversity'
    if hide_noise:                        # say how much was left out as noise
        title += f' (noise hidden: {n - len(shown):,} detections, {(n - len(shown)) / n:.1%})'
    if len(idx) < len(shown):             # say in the title when only a subset is drawn
        title += f' ({len(idx):,} of {len(shown):,} detections plotted; heatmaps use all)'
    fig.update_layout(title=title, height=800, width=800,
                      coloraxis2=dict(colorscale='Jet', showscale=False),   # bottom heatmap colours
                      coloraxis3=dict(colorscale='Jet'))                    # right heatmap colours
    # include_plotlyjs=True embeds plotly.js so the file opens offline (~4 MB extra)
    fig.write_html(path, include_plotlyjs=True)
    log(f'saved figure {path}')


# ===========================================================================
# 8. MAIN: reads the options and runs steps 1-7 in order
# ===========================================================================
def main():
    # ---- command-line options (each has a default; override with --name value) ----
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # nargs='*': zero or more files (none are needed when continuing with --from-umap)
    p.add_argument('files', nargs='*', help='feature .mat files (save_features)')
    p.add_argument('--out', default='UMAP_coordinates.csv')
    p.add_argument('--n-fit', type=int, default=300_000,
                   help='rows used to fit UMAP/HDBSCAN (default 300000)')
    p.add_argument('--sample-method', choices=['day', 'hour', 'every'], default='day',
                   help="how the fitting sample is drawn: 'day' (random, per day; default), "
                        "'hour' (random, per hour of each day), 'every' (every k-th detection)")
    p.add_argument('--min-per-group', '--min-per-day', dest='min_per_group', type=int, default=None,
                   help='minimum sampled rows per day (default 500) or per hour (default 50)')
    p.add_argument('--every', type=int, default=None,
                   help="with --sample-method every: take every k-th detection (overrides --n-fit)")
    p.add_argument('--n-neighbors', type=int, default=100)
    p.add_argument('--min-dist', type=float, default=0.1,
                   help='UMAP min_dist (0.1 = UMAP default; 0 packs similar points tightly)')
    p.add_argument('--min-samples', type=int, default=None,
                   help='HDBSCAN min_samples (default: same as --min-cluster-size)')
    p.add_argument('--cluster-selection', choices=['eom', 'leaf'], default='eom',
                   help="HDBSCAN cluster_selection_method: 'eom' (default; fewer, larger clusters) "
                        "or 'leaf' (the smallest dense groups)")
    p.add_argument('--diag-png', default=None,
                   help='save histograms + 2-D density of the UMAP coordinates to this PNG')
    p.add_argument('--min-cluster-size', type=int, default=150)
    p.add_argument('--cluster-all', action='store_true',
                   help='run HDBSCAN on all points instead of sample + approximate_predict')
    p.add_argument('--chunk', type=int, default=100_000)
    p.add_argument('--seed', type=int, default=0, help='seed for the sampling only')
    p.add_argument('--html', default=None,
                   help='also save the interactive figure to this .html file')
    p.add_argument('--plot-points', type=int, default=200_000,
                   help='max detections drawn in the scatter of the HTML figure')
    p.add_argument('--hide-noise', action='store_true',
                   help='leave noise detections (cluster 0) out of the scatter of the HTML figure')
    p.add_argument('--umap-seed', type=int, default=None,
                   help='random_state for both UMAPs (reproducible; slower on CPU)')
    p.add_argument('--gpu', action='store_true',
                   help='GPU mode: run as  python -m cuml.accel umap_cluster.py ... --gpu')
    p.add_argument('--bin-width', type=float, default=0.5,
                   help='UMAP slice width for the heatmaps (time_reso in the notebook)')
    p.add_argument('--save-umap', default=None,
                   help='save UMAP results (+ heatmap data) to this .npz before clustering')
    p.add_argument('--umap-only', action='store_true',
                   help='stop after UMAP (use with --save-umap); cluster later with --from-umap')
    p.add_argument('--from-umap', default=None,
                   help='skip loading and UMAP: read a --save-umap .npz, then cluster and save')
    p.add_argument('--f-keep', type=float, nargs=2, default=None, metavar=('LO', 'HI'),
                   help='keep only spectral bins between LO and HI Hz, e.g. --f-keep 50 600')
    p.add_argument('--pi-bin', type=float, default=None,
                   help='merge rhythm lags into bins this many ms wide, e.g. --pi-bin 2.5')
    p.add_argument('--pi-max', type=float, default=None,
                   help='keep rhythm lags up to this many ms (at most what the features contain)')
    p.add_argument('--pi-pool', choices=['mean', 'max'], default='mean',
                   help="how lags are merged into a bin: 'mean' (default) or 'max'")
    p.add_argument('--code-version', default='unknown',
                   help='git commit of this code (filled in by the Modal launchers)')
    a = p.parse_args()                    # a.n_fit, a.gpu, ... now hold the chosen values
    # HDBSCAN's min_samples defaults to min_cluster_size. It is the number of neighbours
    # found for EVERY point, so e.g. 20,000 x 4.3 million points = 86 billion neighbour
    # distances: far more than any memory. Stop now instead of failing after UMAP.
    if not a.umap_only and a.min_samples is None and a.min_cluster_size > 1000:
        p.error(f'--min-cluster-size {a.min_cluster_size} without --min-samples would make HDBSCAN '
                f'find {a.min_cluster_size} neighbours for every point (too much memory). '
                f'Add e.g. --min-samples 50.')

    # ---- record how this run was made ----
    if a.gpu:
        import sys
        # `python -m cuml.accel` loads the cuml.accel module before this script starts;
        # if it is in the list of loaded modules, GPU acceleration is switched on.
        accel = 'cuml.accel' in sys.modules
        log('GPU mode: cuml.accel is ' + ('active' if accel else
            'NOT active - start with  python -m cuml.accel umap_cluster.py ...'))
    import importlib.metadata as md       # reads installed package versions
    vers = []
    for pkg in ['numpy', 'scipy', 'umap-learn', 'pynndescent', 'numba', 'hdbscan', 'scikit-learn',
                'cuml-cu12', 'cuml-cu13']:
        try:
            vers.append(f'{pkg} {md.version(pkg)}')
        except md.PackageNotFoundError:   # package not installed here (e.g. cuML on CPU): skip
            pass
    log('versions: ' + ', '.join(vers))   # e.g. "versions: numpy 2.x, umap-learn 0.5.12, ..."
    log(f'settings: {vars(a)}')           # every option value used in this run

    rng = np.random.default_rng(a.seed)   # random-number generator; same seed -> same sample

    if a.from_umap:
        # ---- continue from a saved UMAP run: no feature files, no UMAP ----
        log(f'loading UMAP results from {a.from_umap}')
        z = np.load(a.from_umap)          # the .npz written by --save-umap
        t, umap_temporal, umap_spectral = z['t'], z['umap_temporal'], z['umap_spectral']
        fit_mask = z['fit_mask']          # which detections were in the fitting sample
        fit_idx = np.flatnonzero(fit_mask)
        rest_idx = np.flatnonzero(~fit_mask)
        PI, f = z['PI'], z['f']           # axes for the heatmaps
        n = len(t)
        has_heat = 'temporal_x' in z.files   # heatmap data is saved only if --html was given
        temporal_matrix = (z['temporal_x'], z['temporal_z']) if has_heat else None
        spectral_matrix = (z['spectral_x'], z['spectral_z']) if has_heat else None
        if a.html and not has_heat:
            log('note: no heatmap data in this file (first run had no --html); skipping figure')
            a.html = None
        if a.diag_png:
            save_diagnostic(a.diag_png, umap_temporal, umap_spectral, a.from_umap)
        if a.umap_only:                   # e.g. only redrawing the diagnostic plot
            log('--umap-only: stopping before clustering')
            return
    else:
        # ---- step 1: load and merge ----
        t, pi, sp, PI, f = load_features(a.files)
        if a.f_keep or a.pi_bin or a.pi_max:
            pi, sp, PI, f = reduce_features(pi, sp, PI, f, a.f_keep, a.pi_bin, a.pi_max, a.pi_pool)
        n = len(t)
        log(f'{n:,} detections | PI_result {pi.shape} | spectral_result {sp.shape} | '
            f'features in RAM ~{(pi.nbytes + sp.nbytes) / 1e9:.1f} GB')

        # ---- step 2: scale each row to 0-1 (changes pi and sp in place) ----
        row_minmax_(pi, a.chunk)
        row_minmax_(sp, a.chunk)

        # ---- step 3: choose the fitting sample ----
        if a.min_per_group is None:           # default minimum: 50 per hour, or 500 per day
            a.min_per_group = 50 if a.sample_method == 'hour' else 500
        fit_idx = make_sample(t, a.sample_method, a.n_fit, a.min_per_group, a.every, rng)
        log(f'fitting sample ({a.sample_method}): {len(fit_idx):,} of {n:,} detections')
        fit_mask = np.zeros(n, dtype=bool)    # True/False per detection: in the sample or not
        fit_mask[fit_idx] = True
        rest_idx = np.flatnonzero(~fit_mask)  # row numbers of everything NOT in the sample

        # ---- step 5: the two 1-D UMAPs; after each, compute heatmap data and free the features ----
        log('UMAP: temporal rhythm features')
        umap_temporal = umap_1d(pi, fit_idx, rest_idx, a.n_neighbors, a.chunk, a.gpu, a.umap_seed, a.min_dist)
        temporal_matrix = bin_by_umap(umap_temporal, pi, a.bin_width) if a.html else None
        del pi                                # rhythm features no longer needed: free ~2.5 GB
        gc.collect()
        log('UMAP: spectral features')
        umap_spectral = umap_1d(sp, fit_idx, rest_idx, a.n_neighbors, a.chunk, a.gpu, a.umap_seed, a.min_dist)
        spectral_matrix = bin_by_umap(umap_spectral, sp, a.bin_width) if a.html else None
        del sp                                # spectra no longer needed
        gc.collect()

        if a.save_umap:
            # ---- checkpoint: save everything clustering and the figure need ----
            extra = {}
            if temporal_matrix is not None:   # heatmap data (only computed when --html is set)
                extra = dict(temporal_x=temporal_matrix[0], temporal_z=temporal_matrix[1],
                             spectral_x=spectral_matrix[0], spectral_z=spectral_matrix[1])
            np.savez(a.save_umap, t=t, umap_temporal=umap_temporal, umap_spectral=umap_spectral,
                     fit_mask=fit_mask, PI=PI, f=f, code_version=a.code_version, **extra)
            log(f'saved UMAP results to {a.save_umap}')
        if a.diag_png:
            save_diagnostic(a.diag_png, umap_temporal, umap_spectral,
                            f'n_neighbors={a.n_neighbors}, min_dist={a.min_dist}, '
                            f'{len(fit_idx):,} fitted / {n:,} detections')
        if a.umap_only:
            log('--umap-only: stopping before clustering')
            return

    # ---- HDBSCAN clustering on the 2-D points (rhythm UMAP, spectral UMAP) ----
    import hdbscan                        # imported late for the same reason as umap (cuml.accel)
    Y = np.column_stack((umap_temporal, umap_spectral)).astype(np.float64)   # N x 2 array
    # min_samples: how many neighbours define "dense" (bigger = smoother, more noise);
    # None = same as min_cluster_size. cluster_selection_method: 'eom' or 'leaf'.
    hkw = dict(min_cluster_size=a.min_cluster_size, min_samples=a.min_samples,
               cluster_selection_method=a.cluster_selection)
    if a.cluster_all:
        # cluster every detection directly (like the notebook)
        log(f'HDBSCAN on all {n:,} points')
        labels = hdbscan.HDBSCAN(**hkw).fit(Y).labels_
    else:
        # cluster the sample, then assign the rest to the nearest existing cluster
        log(f'HDBSCAN on {len(fit_idx):,} sampled points')
        cl = hdbscan.HDBSCAN(prediction_data=True, **hkw).fit(Y[fit_idx])   # prediction_data: needed below
        labels = np.empty(n, dtype=np.int64)
        labels[fit_idx] = cl.labels_      # sample's labels come straight from the fit
        for i in range(0, len(rest_idx), a.chunk):   # the rest, in batches
            sel = rest_idx[i:i + a.chunk]
            labels[sel], _ = hdbscan.approximate_predict(cl, Y[sel])  # (labels, strengths)
    cluster = labels + 1  # 0 = noise, as in the notebook
    n_clusters = int(cluster.max())       # clusters are numbered 1..n_clusters
    log(f'HDBSCAN result: {n_clusters} clusters, {np.mean(cluster == 0):.1%} of detections are noise')

    # ---- save the CSV (one row per detection, in time order) ----
    df = pd.DataFrame({'MATLAB Time': t, 'UMAP_Temporal': umap_temporal,
                       'UMAP_Spectral': umap_spectral, 'Cluster': cluster,
                       'Used_for_fit': fit_mask})
    df.to_csv(a.out)
    counts = pd.Series(cluster).value_counts().sort_index()   # detections per cluster
    log(f'saved {a.out}; clusters (0 = noise):\n{counts.to_string()}')

    # ---- step 7: the figure, if --html was given ----
    if a.html:
        save_figure(a.html, umap_temporal, umap_spectral, cluster, temporal_matrix,
                    spectral_matrix, PI, f, a.plot_points, rng, a.hide_noise)


# Run main() only when this file is started as a script (not when it is imported)
if __name__ == '__main__':
    main()