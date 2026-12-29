"""
GPU version of modal_umap.py: runs UMAP under NVIDIA cuML's zero-code-change accelerator
(python -m cuml.accel) on the GPU, then HDBSCAN on the CPU (faster there for 2-D points).

Uses the same Modal volume ("fish-umap") and the same options as modal_umap.py. Keep
umap_cluster.py in the same folder.

    modal run --detach modal_umap_gpu.py --cluster-all
    modal run --detach modal_umap_gpu.py --n-fit 5000000 --cluster-all      # fit on all detections

Outputs get a "_gpu" suffix, e.g. /UMAP_coordinates_day300000_nn100_mcs150_all_gpu.csv

How it fits together
--------------------
1. You type `modal run modal_umap_gpu.py ...` in Colab. Modal runs main() (bottom of this
   file) on YOUR side (Colab); it only builds the output name and asks Modal to start the job.
2. Modal starts a cloud machine with an L4 GPU, using the software environment ("image")
   defined below, and with the "fish-umap" volume (your .mat files) attached at /data.
3. On that machine, run_umap_gpu() runs umap_cluster.py twice: first through cuml.accel,
   which makes umap-learn run on the GPU (UMAP results saved as /data/umap_<tag>.npz), then
   as plain Python for HDBSCAN on the CPU. Results are written back to the volume.

To redo only the clustering (e.g. another --min-cluster-size) without repeating UMAP, run
umap_cluster.py --from-umap on the saved .npz (see the reply that came with this file).
"""
import os                                 # file paths

import modal                              # Modal's Python library

# An "App" groups the functions Modal runs; the name appears on the Modal website.
app = modal.App("fish-umap-gpu")
# The storage volume holding your .mat files (and where results go). The same volume
# as the CPU version; create_if_missing makes it if it does not exist yet.
volume = modal.Volume.from_name("fish-umap", create_if_missing=True)

# ---------------------------------------------------------------------------
# The software environment ("image") the cloud machine runs.
# Built once on the first run; later runs reuse it (that's why the first run is slower).
# ---------------------------------------------------------------------------
# Base image as in the RAPIDS-on-Modal guide: CUDA runtime + Ubuntu's Python (Modal's own
# Python build is not compatible with numba, which umap-learn and cuML need).
setup = [
    # install Ubuntu's Python 3, pip and curl (a download tool)
    "RUN apt-get update && apt-get install -y python3 python3-pip python3-venv curl",
    # make the command `python` point to Python 3
    "RUN ln -sf /usr/bin/python3 /usr/bin/python",
    # install uv, a fast Python package installer Modal uses for uv_pip_install below
    "RUN curl -LsSf https://astral.sh/uv/install.sh | env INSTALLER_DIR=/usr/local/bin sh",
]
image = (
    # Start from NVIDIA's official image with the CUDA 13 runtime (the libraries GPU programs
    # need) on Ubuntu 24.04, and run the setup commands above on top of it.
    modal.Image.from_registry("nvidia/cuda:13.1.1-runtime-ubuntu24.04",
                              setup_dockerfile_commands=setup)
    .entrypoint([])                       # don't run NVIDIA's start-up banner (keeps logs clean)
    .uv_pip_install(                      # install the Python packages:
        "cuml-cu13==26.10.*",             # NVIDIA cuML for CUDA 13 (contains cuml.accel)
        # versions inside cuml.accel's tested ranges; cuML recommends numba<0.62
        "umap-learn>=0.5.7,<=0.5.12", "hdbscan>=0.8.39,<=0.8.44", "numba<0.62",
        "scipy", "pandas", "plotly", "matplotlib",   # .mat files, CSV, HTML figure, diagnostic PNG
        "psutil",                         # CPU and memory readings for the monitor
    )
    # copy umap_cluster.py (from the same folder as this file) into the image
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


def start_monitor(every_s):
    """Print GPU, CPU and memory use to the log every `every_s` seconds (runs in the background).

    How to read it: "GPU 0% busy" with "CPU 100%" for a long time means the work is running on
    ONE CPU core, not on the GPU (e.g. a CPU fallback); "GPU 90% busy" means the GPU is working.
    CPU is in % of one core: 400% = 4 cores fully busy."""
    import subprocess
    import threading
    import time
    try:
        import psutil
    except ImportError:
        psutil = None
    procs = {}                            # keep Process objects, so cpu_percent() measures between calls

    def one_line():
        parts = []
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=30).stdout.strip().split(",")
            parts.append(f"GPU {q[0].strip()}% busy, GPU memory {int(q[1]) / 1024:.1f}/{int(q[2]) / 1024:.1f} GB")
        except Exception:
            parts.append("GPU: no reading")
        if psutil:
            try:
                me = psutil.Process()
                alive = [me] + me.children(recursive=True)
                cpu = rss = 0.0
                for pr in alive:
                    pr = procs.setdefault(pr.pid, pr)
                    try:
                        cpu += pr.cpu_percent(None)
                        rss += pr.memory_info().rss
                    except psutil.Error:
                        pass
                parts.append(f"CPU {cpu:.0f}% of one core, RAM {rss / 2**30:.1f} GB")
            except Exception:
                parts.append("CPU/RAM: no reading")
        return " | ".join(parts)

    def loop():
        one_line()                        # first call only starts the CPU measurement
        while True:
            time.sleep(every_s)
            print(f"[monitor {time.strftime('%H:%M:%S')}] {one_line()}", flush=True)

    threading.Thread(target=loop, daemon=True).start()


def write_run_info(path, info):
    """Save a small JSON record of a run (code version, settings, times) next to its results."""
    import json
    with open(path, "w") as fh:
        json.dump(info, fh, indent=2)


# ---------------------------------------------------------------------------
# The function that runs IN THE CLOUD. The decorator says what machine it gets.
# ---------------------------------------------------------------------------
@app.function(
    image=image,                          # the environment defined above
    gpu="L4",             # default GPU (24 GB); change per run with --gpu-type (see main)
    cpu=4.0,                              # 4 physical CPU cores (loading, scaling, saving run on CPU)
    memory=32768,         # MiB; system RAM is still needed to load the .mat files
    volumes={"/data": volume},            # your volume appears as the folder /data
    timeout=12 * 3600,                    # stop after 12 hours at most (seconds)
)
def run_umap_gpu(files: list, n_fit: int, n_neighbors: int, min_cluster_size: int,
                 cluster_all: bool, plot_points: int, tag: str, sample_method: str, every: int, umap_seed: int,
                 code_ver: str, settings: dict,
                 min_dist: float, min_samples: int, cluster_selection: str, umap_only: bool,
                 f_keep: str, pi_bin: float, pi_max: float, pi_pool: str, hide_noise: bool = False,
                 gpu_type: str = "L4", accel_verbose: bool = True, monitor_s: int = 120):
    import subprocess                     # lets Python start another program (the script)
    import time
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    if monitor_s > 0:                     # GPU/CPU/memory use in the log every monitor_s seconds
        start_monitor(monitor_s)
    print(f"Code version (git commit): {code_ver}", flush=True)

    # Print the GPU's name and memory at the top of the log (e.g. "NVIDIA L4, 23034 MiB").
    # check=False: don't stop if this informational command fails.
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    # with --hide-noise the figure gets its own name, so it does not replace the full one
    html = f"Fish_sound_diversity_{tag}" + ("_nonoise" if hide_noise else "") + ".html"
    print(f"Outputs: /UMAP_coordinates_{tag}.csv and /{html}", flush=True)
    # The work runs in TWO steps, as two separate programs:
    #   Step 1 (GPU): load the files, run both UMAPs under cuml.accel, save the results to an
    #                 .npz file in the volume, and stop before clustering (--umap-only).
    #   Step 2 (CPU): plain Python, WITHOUT cuml.accel, reads that .npz and runs HDBSCAN.
    # Why: cuML's GPU HDBSCAN compares every pair of points (brute force), which takes many
    # hours for millions of points; the normal CPU HDBSCAN uses a k-d tree on 2-D points and
    # takes minutes. A bonus: the UMAP results are saved before clustering starts.
    npz = f"/data/umap_{tag}.npz"         # where step 1 saves the UMAP results
    # optional feature reduction (see reduce_features in umap_cluster.py)
    red = []
    if f_keep:
        red += ["--f-keep", *f_keep.split(",")]          # "50,600" -> --f-keep 50 600
    if pi_bin > 0:
        red += ["--pi-bin", str(pi_bin), "--pi-pool", pi_pool]
    if pi_max > 0:
        red += ["--pi-max", str(pi_max)]

    # ---- step 1 command. Equivalent to typing:
    #   python -u -m cuml.accel /root/umap_cluster.py /data/a.mat /data/b.mat --gpu ... --umap-only
    #   -u            : print log lines immediately (unbuffered)
    #   -m cuml.accel : switch on GPU acceleration, THEN run umap_cluster.py; from then on,
    #                   `import umap` inside the script gets the GPU version
    #   -v            : cuml.accel logs whether each UMAP call "ran on GPU" or fell back to CPU (and why)
    step1 = ["python", "-u", "-m", "cuml.accel", *(["-v"] if accel_verbose else []), "/root/umap_cluster.py",
             *[f"/data/{f.lstrip('/')}" for f in files],   # each input file, as a path in the volume
             "--gpu",                     # tells the script to use its GPU path (cosine, no low_memory)
             "--html", "unused.html",     # makes step 1 compute the heatmap data (figure is made in step 2)
             "--n-fit", str(n_fit),       # all numbers must be text on a command line, hence str()
             "--n-neighbors", str(n_neighbors),
             "--min-dist", str(min_dist),     # UMAP packing (0 = tight)
             "--diag-png", f"/data/umap_diag_{tag}.png",   # histograms + 2-D density
             "--sample-method", sample_method,
             "--save-umap", npz,          # save the UMAP results ...
             "--umap-only",               # ... and stop before clustering
             "--code-version", code_ver,  # recorded in the log and the .npz
             *red]                        # feature reduction, if any
    if every > 0:                         # optional settings are only added when used
        step1 += ["--every", str(every)]
    if umap_seed >= 0:                    # -1 (the default) means "no seed"
        step1 += ["--umap-seed", str(umap_seed)]
    # Run step 1 and wait. check=True: if it fails, this function fails too, so the run is
    # shown as failed on Modal (with the error in the log).
    subprocess.run(step1, check=True)
    volume.commit()                       # keep the .npz even if step 2 fails

    if umap_only:                         # --umap-only: testing UMAP settings, no clustering
        write_run_info(f"/data/run_info_{tag}.json",
                       dict(tag=tag, code_version=code_ver, settings=settings, gpu=gpu_type,
                            started=started, finished=time.strftime("%Y-%m-%d %H:%M:%S")))
        volume.commit()
        return

    # ---- step 2 command: plain `python` (no -m cuml.accel), so HDBSCAN runs on the CPU
    step2 = ["python", "-u", "/root/umap_cluster.py",
             "--from-umap", npz,          # start from step 1's results
             "--out", f"/data/UMAP_coordinates_{tag}.csv",        # results go into the volume
             "--html", f"/data/{html}",
             "--min-cluster-size", str(min_cluster_size),
             "--cluster-selection", cluster_selection,   # 'eom' or 'leaf'
             "--plot-points", str(plot_points),
             "--code-version", code_ver]
    if min_samples > 0:                   # 0 (the default) = same as min_cluster_size
        step2 += ["--min-samples", str(min_samples)]
    if cluster_all:
        step2.append("--cluster-all")
    if hide_noise:                        # leave cluster 0 (noise) out of the HTML scatter
        step2.append("--hide-noise")
    subprocess.run(step2, check=True)
    # a small JSON record of this run, next to its results
    write_run_info(f"/data/run_info_{tag}.json",
                   dict(tag=tag, code_version=code_ver, settings=settings, gpu=gpu_type,
                        started=started, finished=time.strftime("%Y-%m-%d %H:%M:%S")))
    volume.commit()                       # save the new files in the volume permanently


# ---------------------------------------------------------------------------
# The function that runs ON YOUR SIDE when you type `modal run modal_umap_gpu.py ...`.
# Each parameter becomes a command-line option: n_fit -> --n-fit, cluster_all -> --cluster-all.
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(files: str = "final_7k.mat,final_13k.mat", n_fit: int = 300_000, n_neighbors: int = 100,
         min_cluster_size: int = 150, cluster_all: bool = True, plot_points: int = 200_000,
         tag: str = "", sample_method: str = "day", every: int = 0,
         umap_seed: int = -1, min_dist: float = 0.1, min_samples: int = 0,
         cluster_selection: str = "eom", umap_only: bool = False,
         f_keep: str = "", pi_bin: float = 0, pi_max: float = 0, pi_pool: str = "mean",
         hide_noise: bool = False, gpu_type: str = "L4", cpu: float = 4.0, memory: int = 32768,
         accel_verbose: bool = True, monitor_s: int = 120):
    # Stop before starting anything on Modal if HDBSCAN would need impossible memory
    # (min_samples defaults to min_cluster_size; see umap_cluster.py).
    if not umap_only and min_samples == 0 and min_cluster_size > 1000:
        raise SystemExit(f"--min-cluster-size {min_cluster_size} needs --min-samples too "
                         f"(e.g. --min-samples 50), or use --umap-only to skip clustering.")
    # feature part of the output name, e.g. "_f50-600_pi2.5" (empty when features are unchanged)
    feat = (f"_f{f_keep.replace(',', '-')}" if f_keep else "") \
        + (f"_pi{pi_bin:g}" + ("max" if pi_pool == "max" else "") if pi_bin > 0 else "") \
        + (f"_lag{pi_max:g}" if pi_max > 0 else "")
    if not tag and umap_only:             # UMAP test: name only the UMAP settings
        fit = f"every{every}" if (sample_method == "every" and every > 0) else f"{sample_method}{n_fit}"
        tag = f"{fit}{feat}_nn{n_neighbors}" \
            + (f"_md{min_dist:g}" if min_dist != 0.1 else "") \
            + (f"_seed{umap_seed}" if umap_seed >= 0 else "") + "_umap_gpu"
    if not tag:                           # no --tag given: name the outputs after the settings
        # sample part, e.g. "day300000" or "every5"
        fit = f"every{every}" if (sample_method == "every" and every > 0) else f"{sample_method}{n_fit}"
        # e.g. "day300000_nn100_mcs150_all_seed42_gpu"
        tag = f"{fit}{feat}_nn{n_neighbors}" \
            + (f"_md{min_dist:g}" if min_dist != 0.1 else "") \
            + f"_mcs{min_cluster_size}" + (f"_ms{min_samples}" if min_samples > 0 else "") \
            + ("_leaf" if cluster_selection == "leaf" else "") + ("_all" if cluster_all else "") \
            + (f"_seed{umap_seed}" if umap_seed >= 0 else "") + "_gpu"
    ver = code_version()                  # git commit of the code being run
    print(f"Output tag: {tag} | code version: {ver}")
    if ver.endswith("-modified"):
        print("Warning: uncommitted changes; this run can't be traced to an exact commit.")
    settings = dict(files=files, n_fit=n_fit, n_neighbors=n_neighbors,
                    min_cluster_size=min_cluster_size, cluster_all=cluster_all,
                    sample_method=sample_method, every=every, umap_seed=umap_seed,
                    min_dist=min_dist, min_samples=min_samples, cluster_selection=cluster_selection,
                    umap_only=umap_only, f_keep=f_keep, pi_bin=pi_bin, pi_max=pi_max,
                    pi_pool=pi_pool, hide_noise=hide_noise, gpu_type=gpu_type, cpu=cpu, memory=memory)
    # .remote(...) = run run_umap_gpu on a cloud machine with these values and wait for it.
    # files.split(",") turns "a.mat,b.mat" into ["a.mat", "b.mat"].
    # with_options: this run's machine. --gpu-type L4 / L40S / A100-80GB / H100 ...,
    # --cpu (physical cores), --memory (MiB). Each run can use a different machine.
    print(f"Machine: GPU {gpu_type}, {cpu:g} CPU cores, {memory / 1024:g} GiB RAM")
    fn = run_umap_gpu.with_options(gpu=gpu_type, cpu=cpu, memory=memory)
    fn.remote([f.strip() for f in files.split(",")], n_fit, n_neighbors,
              min_cluster_size, cluster_all, plot_points, tag, sample_method, every, umap_seed,
              ver, settings, min_dist, min_samples, cluster_selection, umap_only,
              f_keep, pi_bin, pi_max, pi_pool, hide_noise, gpu_type, accel_verbose, monitor_s)
    if umap_only:
        print("Done (UMAP only). Download with:\n"
              f"  modal volume get fish-umap /umap_diag_{tag}.png .\n"
              f"  modal volume get fish-umap /umap_{tag}.npz .")
        return
    print("Done. Download with:\n"
          f"  modal volume get fish-umap /UMAP_coordinates_{tag}.csv .\n"
          f"  modal volume get fish-umap /Fish_sound_diversity_{tag}{'_nonoise' if hide_noise else ''}.html .\n"
          f"  modal volume get fish-umap /run_info_{tag}.json .\n"
          f"  modal volume get fish-umap /umap_diag_{tag}.png .")