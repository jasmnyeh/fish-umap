"""
Copy feature files from Google Drive into the Modal volume "fish-umap", using rclone.

Modal cannot mount Google Drive directly, so this function downloads the files
inside Modal (datacenter to datacenter) and writes them to the volume that
modal_umap.py reads from.

One-time setup on your own computer:
    1. Install rclone (https://rclone.org/install/), then run:  rclone config
         n) New remote  ->  name: gdrive  ->  storage: drive
         client_id / client_secret: leave blank
         scope: 2  (drive.readonly: read-only access is enough)
         everything else: defaults; log in to Google in the browser window that opens
    2. Store the resulting config as a Modal secret:
         modal secret create rclone-gdrive RCLONE_CONF="$(cat "$(rclone config file | tail -n 1)")"

Run:
    modal run modal_drive_copy.py
    modal run modal_drive_copy.py --drive-folder "TASA/final_data/test" --pattern "test*.mat"
"""
import modal

app = modal.App("fish-drive-copy")
volume = modal.Volume.from_name("fish-umap", create_if_missing=True)
image = modal.Image.debian_slim().apt_install("rclone")


@app.function(image=image, volumes={"/data": volume},
              secrets=[modal.Secret.from_name("rclone-gdrive")], timeout=3 * 3600)
def copy_from_drive(drive_folder: str, pattern: str):
    import os
    import subprocess

    conf = "/tmp/rclone.conf"
    with open(conf, "w") as fh:
        fh.write(os.environ["RCLONE_CONF"])
    subprocess.run(["rclone", "--config", conf, "copy", f"gdrive:{drive_folder}", "/data",
                    "--include", pattern, "--progress", "--stats-one-line"], check=True)
    volume.commit()
    subprocess.run(["ls", "-lh", "/data"], check=True)


@app.local_entrypoint()
def main(drive_folder: str = "TASA/final_data/test", pattern: str = "test*.mat"):
    copy_from_drive.remote(drive_folder, pattern)
