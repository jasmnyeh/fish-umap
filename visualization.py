#!/usr/bin/env python
"""
Spectrograms of example detections per cluster, using soundscape_IR's audio_visualization.

Input: the cluster_examples.csv made in Colab (columns Cluster, Time), and the folder of
5-minute recordings named like 6543.yymmddHHMMSS.wav. For each example time, the script
finds the recording that contains it, reads a short window around it, and draws one page
of spectrograms per cluster (cluster_<N>_examples.png). It also writes
example_locations.csv: which file and how many seconds into it each example is.

Usage (Colab):
    python plot_cluster_examples.py --examples cluster_examples.csv \
        --audio-dir /content/drive/MyDrive/TASA/sliced --out-dir examples \
        --soundscape-ir-dir /content

Requires: soundscape_IR (git clone https://github.com/schonkopf/soundscape_IR.git),
numpy, pandas, matplotlib, soundfile (installed with librosa).
"""
import argparse
import os
import re
import sys

import numpy as np
import pandas as pd


def list_recordings(audio_dir, prefix, ext):
    """All recordings in audio_dir with their start time, parsed from the file name."""
    # e.g. 6543.251126122657.wav -> 2025-11-26 12:26:57
    pat = re.compile(re.escape(prefix) + r'(\d{12})' + re.escape(ext) + '$')
    rows = []
    for name in os.listdir(audio_dir):
        m = pat.match(name)
        if m:
            rows.append((name, pd.to_datetime('20' + m.group(1), format='%Y%m%d%H%M%S')))
    if not rows:
        raise SystemExit(f'no files like {prefix}yymmddHHMMSS{ext} in {audio_dir}')
    rec = pd.DataFrame(rows, columns=['file', 'start']).sort_values('start').reset_index(drop=True)
    return rec


def file_duration(path):
    """Length of a recording in seconds (reads only the header)."""
    import soundfile as sf
    return sf.info(path).duration


def locate(times, rec, audio_dir, max_len):
    """For each time: the recording that contains it and the offset (s) into that file."""
    starts = rec['start'].to_numpy()
    out = []
    dur_cache = {}
    for t in times:
        # the last recording that starts at or before t
        i = np.searchsorted(starts, np.datetime64(t), side='right') - 1 # why not set to 'left'? 
        if i < 0:
            out.append((None, np.nan, np.nan))
            continue
        name = rec['file'].iloc[i]
        offset = (t - rec['start'].iloc[i]).total_seconds()
        if offset > max_len:              # far beyond any file length: no recording covers t
            out.append((None, offset, np.nan))
            continue
        if name not in dur_cache:
            dur_cache[name] = file_duration(os.path.join(audio_dir, name))
        dur = dur_cache[name]
        out.append((name if offset <= dur else None, offset, dur))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--examples', required=True, help='cluster_examples.csv (columns Cluster, Time)')
    p.add_argument('--audio-dir', required=True, help='folder with the 5-minute .wav recordings')
    p.add_argument('--out-dir', default='examples')
    p.add_argument('--prefix', default='6543.', help='file name part before yymmddHHMMSS')
    p.add_argument('--ext', default='.wav')
    p.add_argument('--before', type=float, default=0.5, help='seconds shown before the detection time')
    p.add_argument('--after', type=float, default=1.5, help='seconds shown after the detection time')
    p.add_argument('--fft-size', type=int, default=4096)
    p.add_argument('--window-overlap', type=float, default=0.5)
    p.add_argument('--f-range', type=float, nargs=2, default=[0, 1500])
    p.add_argument('--prewhiten-percent', type=float, default=25)
    p.add_argument('--max-file-length', type=float, default=300,
                   help='seconds; times further than this after a file start count as not recorded')
    p.add_argument('--soundscape-ir-dir', default='./',
                   help='folder that contains the cloned soundscape_IR repository')
    a = p.parse_args()

    sys.path.insert(0, a.soundscape_ir_dir)
    from soundscape_IR.soundscape_viewer import audio_visualization
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.cm as cm

    os.makedirs(a.out_dir, exist_ok=True)
    ex = pd.read_csv(a.examples, parse_dates=['Time'])
    rec = list_recordings(a.audio_dir, a.prefix, a.ext)
    print(f'{len(rec):,} recordings, {rec.start.min()} to {rec.start.max()}', flush=True)

    loc = locate(ex['Time'], rec, a.audio_dir, a.max_file_length)
    ex['File'] = [x[0] for x in loc]
    ex['Offset_s'] = np.round([x[1] for x in loc], 3)
    ex['File_length_s'] = [x[2] for x in loc]
    ex.to_csv(os.path.join(a.out_dir, 'example_locations.csv'), index=False)
    missing = ex['File'].isna().sum()
    if missing:
        print(f'{missing} example(s) not inside any recording (listed with empty File)', flush=True)

    for c, grp in ex.groupby('Cluster'):
        k = len(grp)
        ncol = min(5, k)
        nrow = int(np.ceil(k / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.0 * nrow), squeeze=False)
        for ax, (_, r) in zip(axes.ravel(), grp.iterrows()):
            ax.set_title(f"{r['Time']:%m-%d %H:%M:%S}", fontsize=9)
            if r['File'] is None or pd.isna(r['File']):
                ax.text(0.5, 0.5, 'no recording\nat this time', ha='center', va='center',
                        transform=ax.transAxes)
                ax.set_xticks([]); ax.set_yticks([])
                continue
            # window around the detection, kept inside the file
            start = max(0.0, r['Offset_s'] - a.before)
            end = min(r['File_length_s'], r['Offset_s'] + a.after)
            try:
                s = audio_visualization(filename=r['File'], path=a.audio_dir,
                                        offset_read=start, duration_read=end - start,
                                        FFT_size=a.fft_size, window_overlap=a.window_overlap,
                                        f_range=a.f_range, prewhiten_percent=a.prewhiten_percent,
                                        plot_type=None)
            except Exception as e:        # unreadable file or too short a window: note it, go on
                ax.text(0.5, 0.5, f'error:\n{e}', ha='center', va='center', fontsize=7,
                        transform=ax.transAxes, wrap=True)
                continue
            d = s.data                    # column 0 = time (s in file), others = spectrogram
            ax.imshow(d[:, 1:].T, origin='lower', aspect='auto', cmap=cm.jet,
                      extent=[d[0, 0], d[-1, 0], s.f[0], s.f[-1]], interpolation='none')
            ax.axvline(r['Offset_s'], color='white', lw=1, ls='--')   # the detection time
            ax.set_xlabel(f"{r['File']}  (s)", fontsize=7)
            ax.tick_params(labelsize=7)
        for ax in axes.ravel()[k:]:
            ax.axis('off')
        axes[0, 0].set_ylabel('Hz')
        name = 'noise (cluster 0)' if c == 0 else f'cluster {c}'
        fig.suptitle(f'{name}: {k} random examples (dashed line = detection time)')
        fig.tight_layout()
        out = os.path.join(a.out_dir, f'cluster_{c}_examples.png')
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f'saved {out}', flush=True)


if __name__ == '__main__':
    main()