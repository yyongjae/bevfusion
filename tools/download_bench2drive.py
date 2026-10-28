"""Download and unpack the Bench2Drive Base set (1000 clips) and the HD maps.

Each clip is fetched from HuggingFace, checked against the sha256 in the
official file list, extracted into ``<root>/v1`` and its tarball deleted, so
peak disk use stays near the extracted size (~335 GB compressed). A
``<root>/_logs/done/<clip>`` marker makes the script resumable.

    python tools/download_bench2drive.py --root /data3/yongjae/bench2drive \
        --file-list /path/to/Bench2Drive/docs/bench2drive_base_1000.json
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from huggingface_hub import hf_hub_download

BASE_REPO = "rethinklab/Bench2Drive"
MAP_REPO = "rethinklab/Bench2Drive-Map"
MAP_FILES = [
    "Town01_HD_map.npz", "Town02_HD_map.npz", "Town03_HD_map.npz",
    "Town04_HD_map.npz", "Town05_HD_map.npz", "Town06_HD_map.npz",
    "Town07_HD_map.npz", "Town10HD_HD_map.npz", "Town11_HD_map.npz",
    "Town12_HD_map.npz", "Town13_HD_map.npz", "Town15_HD_map.npz",
]


def sha256sum(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch_clip(name, meta, root, retries=3):
    clip = name[: -len(".tar.gz")]
    done = os.path.join(root, "_logs", "done", clip)
    if os.path.exists(done):
        return name, "skip"
    tar_dir = os.path.join(root, "_tars")
    for attempt in range(retries):
        try:
            path = hf_hub_download(
                BASE_REPO, name, repo_type="dataset", local_dir=tar_dir
            )
            if os.path.getsize(path) != meta["size"] or sha256sum(path) != meta["sha256"]:
                os.remove(path)
                raise RuntimeError("size/sha256 mismatch")
            subprocess.run(
                ["tar", "-xzf", path, "-C", os.path.join(root, "v1")], check=True
            )
            # The folder comes from the archive, not its name: the file list
            # has VehicleTurningRoutePedestrian_Town15_Route523_Weathe.tar.gz
            # holding ./..._Weather2/.
            folder = None
            with tarfile.open(path, "r:gz") as tar:
                for member in tar:
                    top = os.path.normpath(member.name).split(os.sep)[0]
                    if top not in (".", ""):
                        folder = top
                        break
            if folder is None or not os.path.isdir(os.path.join(root, "v1", folder)):
                raise RuntimeError("archive did not unpack to v1/%s" % folder)
            os.remove(path)
            open(done, "w").close()
            return name, "ok"
        except Exception as e:  # noqa: BLE001 - retried, then reported
            err = "%s: %s" % (type(e).__name__, e)
            time.sleep(10 * (attempt + 1))
    return name, "FAIL " + err


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--file-list", required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--skip-maps", action="store_true")
    args = p.parse_args()

    for d in ("v1", "maps", "_tars", "_logs/done"):
        os.makedirs(os.path.join(args.root, d), exist_ok=True)

    if not args.skip_maps:
        for m in MAP_FILES:
            hf_hub_download(
                MAP_REPO, m, repo_type="dataset",
                local_dir=os.path.join(args.root, "maps"),
            )
        print("maps done", flush=True)

    with open(args.file_list) as f:
        files = json.load(f)
    failed = []
    n = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch_clip, k, v, args.root) for k, v in files.items()]
        for fut in as_completed(futs):
            name, status = fut.result()
            n += 1
            print("[%4d/%d] %s %s" % (n, len(files), status, name), flush=True)
            if status.startswith("FAIL"):
                failed.append(name)
    print("finished: %d failed" % len(failed), flush=True)
    for name in failed:
        print("FAILED", name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
