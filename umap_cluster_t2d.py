#!/usr/bin/env python
"""
Like umap_cluster.py, but the rhythm features get a 2-D UMAP (two coordinates) instead of 1-D,
while the spectral features keep a 1-D UMAP. HDBSCAN then clusters the 3 coordinates together
(UMAP_Temporal_1, UMAP_Temporal_2, UMAP_Spectral).

Loading, feature reduction, 0-1 scaling, sampling and the GPU preparation are imported from
umap_cluster.py, so both versions treat the data identically; umap_cluster.py is not changed.

Extra output: each detection's peak pulse interval (Peak_interval_ms), the lag of its strongest
autocorrelation peak at 3 ms or more (empty when there is no peak), to help read the rhythm plane.

Usage
-----
python umap_cluster_t2d.py a.mat b.mat --out UMAP_t2d.csv --html t2d.html --diag-png t2d.png
GPU (two steps, as modal_umap_gpu_t2d.py does):
  python -m cuml.accel umap_cluster_t2d.py a.mat b.mat --gpu --save-umap u.npz --umap-only
  python umap_cluster_t2d.py --from-umap u.npz --cluster-all --min-cluster-size 20000 --min-samples 50 --out x.csv
"""
import argparse
import gc
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find umap_cluster.py next to this file
from umap_cluster import (log, load_features, reduce_features, row_minmax_, make_sample,
                          center_unit_rows, bin_by_umap)


# =============================================================================================
# UMAP with any number of output dimensions (umap_1d in umap_cluster.py, generalised)
# =============================================================================================
def umap_nd(X, fit_idx, rest_idx, n_components, n_neighbors, chunk, gpu=False, seed=None, min_dist=0.1):
    import umap                           # imported here so cuml.accel (GPU mode) is already active
    kw = {} if gpu else {'low_memory': True}
    kw['min_dist'] = min_dist
    if seed is not None:
        kw['random_state'] = seed
    if not gpu:
        prep = lambda B: B
        reducer = umap.UMAP(metric='correlation', n_components=n_components, n_neighbors=n_neighbors, **kw)
        log(f'  fitting {n_components}-D UMAP (correlation) on {len(fit_idx):,} rows')
        reducer.fit(X[fit_idx])
    else:
        # cuML has no 'correlation' above 50,000 rows: cosine on centred rows is identical;
        # euclidean on them gives the same neighbour order (see umap_cluster.py)
        prep = center_unit_rows
        Xfit = prep(X[fit_idx])
        reducer = None
        for metric in ('cosine', 'euclidean'):
            try:
                log(f'  fitting {n_components}-D UMAP ({metric} on centred rows, GPU) on {len(fit_idx):,} rows')
                reducer = umap.UMAP(metric=metric, n_components=n_components, n_neighbors=n_neighbors, **kw)
                reducer.fit(Xfit)
                break
            except (NotImplementedError, ValueError) as e:
                log(f'  metric {metric!r} not available on GPU: {e}')
                reducer = None
        if reducer is None:
            raise RuntimeError('no usable UMAP metric on the GPU')
        del Xfit
        gc.collect()
    emb = np.empty((len(X), n_components), dtype=np.float32)
    emb[fit_idx] = reducer.embedding_
    for i in range(0, len(rest_idx), chunk):
        sel = rest_idx[i:i + chunk]
        emb[sel] = reducer.transform(prep(X[sel]))
        log(f'  transformed {min(i + chunk, len(rest_idx)):,}/{len(rest_idx):,}')
    del reducer
    gc.collect()
    return emb


def _peak_rows(R, lags, rel_prominence, rel_height):
    """peak_interval for a block of rows (see below)."""
    from scipy.signal import find_peaks
    out = np.full(len(R), np.nan, dtype=np.float32)
    for i in range(len(R)):
        r = np.asarray(R[i], dtype=np.float64)
        span = r.max() - r.min()
        if span <= 0:
            continue
        pk, _ = find_peaks(r, prominence=rel_prominence * span)
        if len(pk) == 0:
            continue
        tall = r[pk] - r.min()
        pk = pk[tall >= rel_height * tall.max()]
        out[i] = lags[pk[0]]
    return out


_SHARED = {}                                  # data the worker processes read (shared via fork)


def _peak_worker(bounds):
    a, b = bounds
    g = _SHARED
    return a, _peak_rows(g['pi'][a:b][:, g['cols']], g['lags'], g['rel_prominence'], g['rel_height'])


def peak_interval(pi, PI, min_lag=3.0, rel_prominence=0.2, rel_height=0.5, workers=None, block=50_000):
    """Pulse interval (ms) of each row: the FIRST clear autocorrelation peak at >= min_lag.

    A clear peak rises above the dips around it by at least rel_prominence x the curve's range
    (at >= min_lag), and reaches rel_height x the tallest such peak. Taking the first clear peak,
    not the tallest, avoids reporting a multiple of the interval (2x, 3x, ...). NaN when the
    curve has no clear peak (no regular pulses). Uses all CPU cores where possible."""
    import multiprocessing as mp
    cols = np.flatnonzero(PI >= min_lag)
    lags = PI[cols]
    workers = workers or os.cpu_count() or 1
    bounds = [(a, min(a + block, len(pi))) for a in range(0, len(pi), block)]
    if workers > 1 and len(bounds) > 1 and 'fork' in mp.get_all_start_methods():
        _SHARED.update(pi=pi, cols=cols, lags=lags, rel_prominence=rel_prominence, rel_height=rel_height)
        out = np.full(len(pi), np.nan, dtype=np.float32)
        with mp.get_context('fork').Pool(workers) as pool:  # children see pi without copying it
            for a, res in pool.imap_unordered(_peak_worker, bounds):
                out[a:a + len(res)] = res
        _SHARED.clear()
        return out
    return _peak_rows(pi[:, cols], lags, rel_prominence, rel_height)


# =============================================================================================
# figures
# =============================================================================================
def save_diagnostic(path, ut, us, title=''):
    """Density of the rhythm plane, the spectral histogram, and each rhythm axis vs spectral."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lim = lambda v: tuple(np.percentile(v, [0.05, 99.95]))
    x1, x2, y = ut[:, 0], ut[:, 1], us
    fig, ax = plt.subplots(1, 4, figsize=(21, 4.6))
    for a, (u, v, ttl) in zip([ax[0], ax[2], ax[3]], [(x1, x2, 'Rhythm plane (Temporal_1 vs Temporal_2)'),
                                                     (x1, y, 'Temporal_1 vs Spectral'),
                                                     (x2, y, 'Temporal_2 vs Spectral')]):
        h = a.hexbin(u, v, gridsize=160, bins='log', cmap='viridis', mincnt=1, extent=(*lim(u), *lim(v)))
        a.set_title(ttl)
        fig.colorbar(h, ax=a, label='detections (log)')
    ax[0].set_xlabel('UMAP-Temporal_1'); ax[0].set_ylabel('UMAP-Temporal_2')
    ax[2].set_xlabel('UMAP-Temporal_1'); ax[3].set_xlabel('UMAP-Temporal_2')
    ax[2].set_ylabel('UMAP-Spectral')
    ax[1].hist(y, bins=300, range=lim(y))
    ax[1].set_title('UMAP-Spectral: detections per position')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    log(f'saved diagnostic figure {path}')


def save_figure(path, ut, us, cluster, peak, spectral_matrix, f, n_plot, rng):
    """Interactive HTML: rhythm plane by cluster and by peak interval, a 3-D view, spectral heatmap."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    n = len(cluster)
    idx = np.sort(rng.choice(n, size=n_plot, replace=False)) if n > n_plot else np.arange(n)
    note = f' ({len(idx):,} of {n:,} detections plotted; heatmap uses all)' if len(idx) < n else ''
    fig = make_subplots(rows=2, cols=2, horizontal_spacing=0.12, vertical_spacing=0.12,
                        subplot_titles=('Rhythm plane, coloured by cluster',
                                        'Rhythm plane, coloured by peak pulse interval (ms)',
                                        'Temporal_1 vs Spectral, coloured by cluster',
                                        'Mean spectrum along UMAP-Spectral'))
    pts = dict(mode='markers', name='')
    fig.add_trace(go.Scattergl(x=ut[idx, 0], y=ut[idx, 1], **pts,
                               marker=dict(color=cluster[idx], colorscale='Viridis', size=3, opacity=0.4),
                               hovertemplate='Cluster: %{marker.color}<extra></extra>'), row=1, col=1)
    has = ~np.isnan(peak[idx])
    fig.add_trace(go.Scattergl(x=ut[idx][has, 0], y=ut[idx][has, 1], **pts,
                               marker=dict(color=peak[idx][has], colorscale='Turbo', size=3, opacity=0.4,
                                           cmin=np.nanpercentile(peak, 2), cmax=np.nanpercentile(peak, 98),
                                           colorbar=dict(title='ms', x=1.0, y=0.78, len=0.4)),
                               hovertemplate='Peak interval: %{marker.color:.1f} ms<extra></extra>'), row=1, col=2)
    fig.add_trace(go.Scattergl(x=ut[idx, 0], y=us[idx], **pts,
                               marker=dict(color=cluster[idx], colorscale='Viridis', size=3, opacity=0.4),
                               hovertemplate='Cluster: %{marker.color}<extra></extra>'), row=2, col=1)
    fig.add_trace(go.Heatmap(z=spectral_matrix[1], x=f, y=spectral_matrix[0], colorscale='Jet',
                             showscale=False), row=2, col=2)
    fig.update_xaxes(title_text='UMAP-Temporal_1', row=1, col=1); fig.update_yaxes(title_text='UMAP-Temporal_2', row=1, col=1)
    fig.update_xaxes(title_text='UMAP-Temporal_1', row=1, col=2); fig.update_yaxes(title_text='UMAP-Temporal_2', row=1, col=2)
    fig.update_xaxes(title_text='UMAP-Temporal_1', row=2, col=1); fig.update_yaxes(title_text='UMAP-Spectral', row=2, col=1)
    fig.update_xaxes(title_text='Frequency (Hz)', row=2, col=2); fig.update_yaxes(title_text='UMAP-Spectral', row=2, col=2)
    fig.update_layout(title='Fish sound diversity, 2-D rhythm + 1-D spectral UMAP' + note,
                      height=1000, width=1100, showlegend=False)

    fig3d = go.Figure(go.Scatter3d(x=ut[idx, 0], y=ut[idx, 1], z=us[idx], mode='markers',
                                   marker=dict(color=cluster[idx], colorscale='Viridis', size=1.5, opacity=0.5),
                                   hovertemplate='Cluster: %{marker.color}<extra></extra>'))
    fig3d.update_layout(title='All three coordinates (drag to rotate)', height=750, width=1100,
                        scene=dict(xaxis_title='Temporal_1', yaxis_title='Temporal_2', zaxis_title='Spectral'))
    with open(path, 'w') as fh:
        fh.write('<html><head><meta charset="utf-8"></head><body>')
        fh.write(fig.to_html(full_html=False, include_plotlyjs=True))
        fh.write(fig3d.to_html(full_html=False, include_plotlyjs=False))
        fh.write('</body></html>')
    log(f'saved figure {path}')


# =============================================================================================
# main
# =============================================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='*', help='feature .mat files (save_features)')
    p.add_argument('--out', default='UMAP_coordinates_t2d.csv')
    p.add_argument('--temporal-dims', type=int, default=2, help='UMAP dimensions for the rhythm features')
    p.add_argument('--n-fit', type=int, default=300_000)
    p.add_argument('--sample-method', choices=['day', 'hour', 'every'], default='day')
    p.add_argument('--min-per-group', type=int, default=None)
    p.add_argument('--every', type=int, default=None)
    p.add_argument('--n-neighbors', type=int, default=100)
    p.add_argument('--min-dist', type=float, default=0.1)
    p.add_argument('--min-cluster-size', type=int, default=150)
    p.add_argument('--min-samples', type=int, default=None)
    p.add_argument('--cluster-selection', choices=['eom', 'leaf'], default='eom')
    p.add_argument('--cluster-all', action='store_true')
    p.add_argument('--chunk', type=int, default=100_000)
    p.add_argument('--seed', type=int, default=0, help='seed for the sampling')
    p.add_argument('--umap-seed', type=int, default=None)
    p.add_argument('--gpu', action='store_true', help='run as  python -m cuml.accel umap_cluster_t2d.py ... --gpu')
    p.add_argument('--html', default=None)
    p.add_argument('--plot-points', type=int, default=200_000)
    p.add_argument('--bin-width', type=float, default=0.5)
    p.add_argument('--diag-png', default=None)
    p.add_argument('--save-umap', default=None)
    p.add_argument('--umap-only', action='store_true')
    p.add_argument('--from-umap', default=None)
    p.add_argument('--f-keep', type=float, nargs=2, default=None, metavar=('LO', 'HI'))
    p.add_argument('--pi-bin', type=float, default=None)
    p.add_argument('--pi-max', type=float, default=None)
    p.add_argument('--pi-pool', choices=['mean', 'max'], default='mean')
    p.add_argument('--no-peak-interval', action='store_true',
                   help='skip computing each detection\'s peak pulse interval (saves time)')
    p.add_argument('--code-version', default='unknown')
    a = p.parse_args()
    if not a.umap_only and a.min_samples is None and a.min_cluster_size > 1000:
        p.error(f'--min-cluster-size {a.min_cluster_size} needs --min-samples (e.g. 50): HDBSCAN would '
                f'otherwise find {a.min_cluster_size} neighbours for every point (too much memory).')
    log(f'settings: {vars(a)}')
    rng = np.random.default_rng(a.seed)

    if a.from_umap:
        # ---- continue from step 1: no feature files, no UMAP ----
        log(f'loading UMAP results from {a.from_umap}')
        z = np.load(a.from_umap)
        t, ut, us, peak = z['t'], z['umap_temporal'], z['umap_spectral'], z['peak_interval']
        fit_mask, f = z['fit_mask'], z['f']
        spectral_matrix = (z['spectral_x'], z['spectral_z'])
        n = len(t)
    else:
        t, pi, sp, PI, f = load_features(a.files)
        if a.f_keep or a.pi_bin or a.pi_max:
            pi, sp, PI, f = reduce_features(pi, sp, PI, f, a.f_keep, a.pi_bin, a.pi_max, a.pi_pool)
        n = len(t)
        log(f'{n:,} detections | rhythm {pi.shape} | spectral {sp.shape}')
        if a.no_peak_interval:
            peak = np.full(n, np.nan, dtype=np.float32)
        else:
            # before UMAP, i.e. before anything runs on the GPU (safe to start helper processes)
            log(f'peak pulse intervals, using {os.cpu_count()} CPU cores ...')
            peak = peak_interval(pi, PI)                 # from the unscaled rhythm curves
            log(f'peak pulse interval found for {np.mean(~np.isnan(peak)):.1%} of detections')
        row_minmax_(pi, a.chunk)
        row_minmax_(sp, a.chunk)
        if a.min_per_group is None:
            a.min_per_group = 50 if a.sample_method == 'hour' else 500
        fit_idx = make_sample(t, a.sample_method, a.n_fit, a.min_per_group, a.every, rng)
        fit_mask = np.zeros(n, dtype=bool)
        fit_mask[fit_idx] = True
        rest_idx = np.flatnonzero(~fit_mask)
        log(f'fitting sample ({a.sample_method}): {len(fit_idx):,} of {n:,} detections')

        log(f'UMAP: rhythm features -> {a.temporal_dims} dimensions')
        ut = umap_nd(pi, fit_idx, rest_idx, a.temporal_dims, a.n_neighbors, a.chunk, a.gpu, a.umap_seed, a.min_dist)
        del pi
        gc.collect()
        log('UMAP: spectral features -> 1 dimension')
        us = umap_nd(sp, fit_idx, rest_idx, 1, a.n_neighbors, a.chunk, a.gpu, a.umap_seed, a.min_dist)[:, 0]
        spectral_matrix = bin_by_umap(us, sp, a.bin_width)
        del sp
        gc.collect()

        if a.save_umap:
            np.savez(a.save_umap, t=t, umap_temporal=ut, umap_spectral=us, peak_interval=peak,
                     fit_mask=fit_mask, f=f, spectral_x=spectral_matrix[0], spectral_z=spectral_matrix[1],
                     code_version=a.code_version, temporal_dims=a.temporal_dims)
            log(f'saved UMAP results to {a.save_umap}')
    if a.diag_png:
        save_diagnostic(a.diag_png, ut, us, f'{ut.shape[1]}-D rhythm + 1-D spectral UMAP, {n:,} detections')
    if a.umap_only:
        log('--umap-only: stopping before clustering')
        return

    # ---- HDBSCAN on all coordinates together ----
    import hdbscan
    Y = np.column_stack((ut, us)).astype(np.float64)        # N x (temporal_dims + 1)
    hkw = dict(min_cluster_size=a.min_cluster_size, min_samples=a.min_samples,
               cluster_selection_method=a.cluster_selection)
    fit_idx = np.flatnonzero(fit_mask)
    rest_idx = np.flatnonzero(~fit_mask)
    if a.cluster_all:
        log(f'HDBSCAN on all {n:,} points ({Y.shape[1]} coordinates)')
        labels = hdbscan.HDBSCAN(**hkw).fit(Y).labels_
    else:
        log(f'HDBSCAN on {len(fit_idx):,} sampled points ({Y.shape[1]} coordinates)')
        cl = hdbscan.HDBSCAN(prediction_data=True, **hkw).fit(Y[fit_idx])
        labels = np.empty(n, dtype=np.int64)
        labels[fit_idx] = cl.labels_
        for i in range(0, len(rest_idx), a.chunk):
            sel = rest_idx[i:i + a.chunk]
            labels[sel], _ = hdbscan.approximate_predict(cl, Y[sel])
    cluster = labels + 1                                    # 0 = noise
    log(f'HDBSCAN result: {cluster.max()} clusters, {np.mean(cluster == 0):.1%} of detections are noise')

    cols = {'MATLAB Time': t}
    for k in range(ut.shape[1]):
        cols[f'UMAP_Temporal_{k + 1}'] = ut[:, k]
    cols.update({'UMAP_Spectral': us, 'Cluster': cluster, 'Peak_interval_ms': peak, 'Used_for_fit': fit_mask})
    pd.DataFrame(cols).to_csv(a.out)
    log(f'saved {a.out}; clusters (0 = noise):\n{pd.Series(cluster).value_counts().sort_index().to_string()}')

    if a.html:
        if ut.shape[1] < 2:
            log('note: the HTML figure needs at least 2 rhythm dimensions; skipped')
        else:
            save_figure(a.html, ut, us, cluster, peak, spectral_matrix, f, a.plot_points, rng)


if __name__ == '__main__':
    main()