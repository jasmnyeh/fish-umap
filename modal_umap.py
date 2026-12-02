"""
Run umap_cluster.py on Modal.

One-time setup (on any computer, or in Colab):
    pip install modal
    modal setup                       # or: modal token set --token-id ... --token-secret ...
    modal volume create fish-umap
    modal volume put fish-umap test1.mat /test1.mat
    modal volume put fish-umap test2.mat /test2.mat

Run (keep umap_cluster.py in the same folder as this file):
    modal run modal_umap.py
    modal run --detach modal_umap.py --n-fit 300000 --n-neighbors 100 --min-cluster-size 150
    modal run --detach modal_umap.py --sample-method hour --n-fit 300000 --cluster-all
    modal run --detach modal_umap.py --sample-method every --every 5 --cluster-all

Each run's outputs are named after its settings (or --tag NAME), so several runs
can go in parallel without overwriting each other. Download the results:
    modal volume ls fish-umap
    modal volume get fish-umap /UMAP_coordinates_day300000_nn100_mcs150.csv .
    modal volume get fish-umap /Fish_sound_diversity_day300000_nn100_mcs150.html .
"""
import os

import modal

app = modal.App("fish-umap")
volume = modal.Volume.from_name("fish-umap", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy", "scipy", "pandas", "plotly",
                 # pinned to the versions your Colab used, so results can be reproduced
                 "umap-learn==0.5.12", "hdbscan==0.8.44")
    .add_local_file(os.path.join(os.path.dirname(os.path.abspath(__file__)), "umap_cluster.py"),
                    "/root/umap_cluster.py")
)


def code_version():
    """Git commit of the folder this file is in, e.g. "3f2a9c1", or "3f2a9c1-modified" if
    there are uncommitted changes. Runs on YOUR side (Colab), where the git repo is."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                               capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-modified" if dirty else "")
    except Exception:                     # not a git folder, or git not installed
        return "unknown"


def write_run_info(path, info):
    """Save a small JSON record of a run (code version, settings, times) next to its results."""
    import json
    with open(path, "w") as fh:
        json.dump(info, fh, indent=2)


@app.function(
    image=image,
    volumes={"/data": volume},
    cpu=8.0,              # physical cores; UMAP/NNDescent uses them in parallel
    memory=32768,         # MiB = 32 GiB; raise if the log shows an out-of-memory error
    timeout=24 * 3600,    # seconds; the run is long
)
def run_umap(files: list, n_fit: int, n_neighbors: int, min_cluster_size: int,
             cluster_all: bool, plot_points: int, tag: str, sample_method: str, every: int, umap_seed: int,
             code_ver: str, settings: dict):
    import subprocess
    import sys
    import time
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Code version (git commit): {code_ver}", flush=True)

    print(f"Outputs: /UMAP_coordinates_{tag}.csv and /Fish_sound_diversity_{tag}.html", flush=True)
    cmd = [sys.executable, "-u", "/root/umap_cluster.py",
           *[f"/data/{f.lstrip('/')}" for f in files],
           "--out", f"/data/UMAP_coordinates_{tag}.csv",
           "--html", f"/data/Fish_sound_diversity_{tag}.html",
           "--n-fit", str(n_fit),
           "--n-neighbors", str(n_neighbors),
           "--min-cluster-size", str(min_cluster_size),
           "--plot-points", str(plot_points),
           "--sample-method", sample_method,
           "--code-version", code_ver]
    if every > 0:
        cmd += ["--every", str(every)]
    if umap_seed >= 0:
        cmd += ["--umap-seed", str(umap_seed)]
    if cluster_all:
        cmd.append("--cluster-all")
    subprocess.run(cmd, check=True)
    write_run_info(f"/data/run_info_{tag}.json",
                   dict(tag=tag, code_version=code_ver, settings=settings, gpu=None,
                        started=started, finished=time.strftime("%Y-%m-%d %H:%M:%S")))
    volume.commit()       # make the outputs visible to `modal volume get`


@app.local_entrypoint()
def main(files: str = "final_7k.mat,final_13k.mat", n_fit: int = 300_000, n_neighbors: int = 100,
         min_cluster_size: int = 150, cluster_all: bool = False, plot_points: int = 200_000,
         tag: str = "", sample_method: str = "day", every: int = 0,
         umap_seed: int = -1):
    # Name outputs after the settings so parallel runs never overwrite each other,
    # e.g. UMAP_coordinates_fit600000_nn15_mcs150.csv
    if not tag:
        fit = f"every{every}" if (sample_method == "every" and every > 0) else f"{sample_method}{n_fit}"
        tag = f"{fit}_nn{n_neighbors}_mcs{min_cluster_size}" + ("_all" if cluster_all else "") \
            + (f"_seed{umap_seed}" if umap_seed >= 0 else "")
    ver = code_version()
    print(f"Output tag: {tag} | code version: {ver}")
    if ver.endswith("-modified"):
        print("Warning: uncommitted changes; this run can't be traced to an exact commit.")
    settings = dict(files=files, n_fit=n_fit, n_neighbors=n_neighbors,
                    min_cluster_size=min_cluster_size, cluster_all=cluster_all,
                    sample_method=sample_method, every=every, umap_seed=umap_seed)
    run_umap.remote([f.strip() for f in files.split(",")], n_fit, n_neighbors,
                    min_cluster_size, cluster_all, plot_points, tag, sample_method, every, umap_seed,
                    ver, settings)
    print("Done. Download with:\n"
          f"  modal volume get fish-umap /UMAP_coordinates_{tag}.csv .\n"
          f"  modal volume get fish-umap /Fish_sound_diversity_{tag}.html .\n"
          f"  modal volume get fish-umap /run_info_{tag}.json .")
