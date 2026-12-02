# fish-umap

UMAP + HDBSCAN call-type clustering of fish-sound detections (soundscape_IR feature files),
run on [Modal](https://modal.com), on CPU or GPU, started from Google Colab.

## Files

| File | What it does |
|---|---|
| `umap_cluster.py` | The analysis: load `.mat` feature files, scale, sample, 1-D UMAPs, HDBSCAN, CSV + HTML figure |
| `modal_umap_gpu.py` | Runs it on Modal: UMAP on an L4 GPU (cuml.accel), then HDBSCAN on CPU |
| `modal_umap.py` | Runs it on Modal on CPU only |
| `modal_drive_copy.py` | Optional: copies `.mat` files from Google Drive into the Modal volume with rclone |
| `requirements.txt` | Packages for running `umap_cluster.py` locally/in Colab (e.g. `--from-umap`) |

Data (`.mat`, `.npz`) and results (`.csv`, `.html`) are **not** in this repository
(see `.gitignore`). Input files live in the Modal volume `fish-umap`; results are written there too.

## Common commands

```bash
modal run --detach modal_umap_gpu.py --n-fit 5000000 --n-neighbors 15
modal run --detach modal_umap.py --umap-seed 42                 # CPU, reproducible
modal volume ls fish-umap
modal volume get fish-umap /UMAP_coordinates_<tag>.csv .
```

Re-cluster a saved UMAP result without Modal (any machine; `pip install -r requirements.txt`):

```bash
python umap_cluster.py --from-umap umap_<tag>.npz --cluster-all --min-cluster-size 1000 \
    --out UMAP_coordinates_mcs1000.csv --html Fish_sound_diversity_mcs1000.html
```
