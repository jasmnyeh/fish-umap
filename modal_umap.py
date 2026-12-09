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
    .pip_install("numpy", "scipy", "pandas", "plotly", "matplotlib",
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
             code_ver: str, settings: dict,
             min_dist: float, min_samples: int, cluster_selection: str, umap_only: bool,
             f_keep: str, pi_bin: float, pi_max: float, pi_pool: str):
    import subprocess
    import sys
    import time
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Code version (git commit): {code_ver}", flush=True)

    print(f"Outputs: /UMAP_coordinates_{tag}.csv and /Fish_sound_diversity_{tag}.html", flush=True)
    # optional feature reduction (see reduce_features in umap_cluster.py)
    red = []
    if f_keep:
        red += ["--f-keep", *f_keep.split(",")]          # "50,600" -> --f-keep 50 600
    if pi_bin > 0:
        red += ["--pi-bin", str(pi_bin), "--pi-pool", pi_pool]
    if pi_max > 0:
        red += ["--pi-max", str(pi_max)]
    cmd = [sys.executable, "-u", "/root/umap_cluster.py",
           *[f"/data/{f.lstrip('/')}" for f in files],
           "--out", f"/data/UMAP_coordinates_{tag}.csv",
           "--html", f"/data/Fish_sound_diversity_{tag}.html",
           "--n-fit", str(n_fit),
           "--n-neighbors", str(n_neighbors),
           "--min-dist", str(min_dist),
           "--cluster-selection", cluster_selection,
           "--diag-png", f"/data/umap_diag_{tag}.png",
           "--min-cluster-size", str(min_cluster_size),
           "--plot-points", str(plot_points),
           "--sample-method", sample_method,
           "--code-version", code_ver,
           "--save-umap", f"/data/umap_{tag}.npz",   # keep UMAP results for --from-umap
           *red]
    if umap_only:
        cmd.append("--umap-only")         # stop after UMAP (testing UMAP settings)
    if every > 0:
        cmd += ["--every", str(every)]
    if umap_seed >= 0:
        cmd += ["--umap-seed", str(umap_seed)]
    if min_samples > 0:
        cmd += ["--min-samples", str(min_samples)]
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
         umap_seed: int = -1, min_dist: float = 0.1, min_samples: int = 0,
         cluster_selection: str = "eom", umap_only: bool = False,
         f_keep: str = "", pi_bin: float = 0, pi_max: float = 0, pi_pool: str = "mean"):
    # Stop before starting anything on Modal if HDBSCAN would need impossible memory
    # (min_samples defaults to min_cluster_size; see umap_cluster.py).
    if not umap_only and min_samples == 0 and min_cluster_size > 1000:
        raise SystemExit(f"--min-cluster-size {min_cluster_size} needs --min-samples too "
                         f"(e.g. --min-samples 50), or use --umap-only to skip clustering.")
    # feature part of the output name, e.g. "_f50-600_pi2.5" (empty when features are unchanged)
    feat = (f"_f{f_keep.replace(',', '-')}" if f_keep else "") \
        + (f"_pi{pi_bin:g}" + ("max" if pi_pool == "max" else "") if pi_bin > 0 else "") \
        + (f"_lag{pi_max:g}" if pi_max > 0 else "")
    if not tag and umap_only:
        fit = f"every{every}" if (sample_method == "every" and every > 0) else f"{sample_method}{n_fit}"
        tag = f"{fit}{feat}_nn{n_neighbors}" \
            + (f"_md{min_dist:g}" if min_dist != 0.1 else "") \
            + (f"_seed{umap_seed}" if umap_seed >= 0 else "") + "_umap"
    # Name outputs after the settings so parallel runs never overwrite each other,
    # e.g. UMAP_coordinates_fit600000_nn15_mcs150.csv
    if not tag:
        fit = f"every{every}" if (sample_method == "every" and every > 0) else f"{sample_method}{n_fit}"
        tag = f"{fit}{feat}_nn{n_neighbors}" \
            + (f"_md{min_dist:g}" if min_dist != 0.1 else "") \
            + f"_mcs{min_cluster_size}" + (f"_ms{min_samples}" if min_samples > 0 else "") \
            + ("_leaf" if cluster_selection == "leaf" else "") + ("_all" if cluster_all else "") \
            + (f"_seed{umap_seed}" if umap_seed >= 0 else "")
    ver = code_version()
    print(f"Output tag: {tag} | code version: {ver}")
    if ver.endswith("-modified"):
        print("Warning: uncommitted changes; this run can't be traced to an exact commit.")
    settings = dict(files=files, n_fit=n_fit, n_neighbors=n_neighbors,
                    min_cluster_size=min_cluster_size, cluster_all=cluster_all,
                    sample_method=sample_method, every=every, umap_seed=umap_seed,
                    min_dist=min_dist, min_samples=min_samples, cluster_selection=cluster_selection,
                    umap_only=umap_only, f_keep=f_keep, pi_bin=pi_bin, pi_max=pi_max,
                    pi_pool=pi_pool)
    run_umap.remote([f.strip() for f in files.split(",")], n_fit, n_neighbors,
                    min_cluster_size, cluster_all, plot_points, tag, sample_method, every, umap_seed,
                    ver, settings, min_dist, min_samples, cluster_selection, umap_only,
                    f_keep, pi_bin, pi_max, pi_pool)
    print("Done. Download with:\n"
          f"  modal volume get fish-umap /UMAP_coordinates_{tag}.csv .\n"
          f"  modal volume get fish-umap /Fish_sound_diversity_{tag}.html .\n"
          f"  modal volume get fish-umap /run_info_{tag}.json .\n"
          f"  modal volume get fish-umap /umap_diag_{tag}.png .")