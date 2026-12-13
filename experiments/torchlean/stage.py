"""Prepare locked Git objects for the offline TorchLean/Lake run. Run in a new directory."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

TORCHLEAN = "41562cf021e8419ecc57f18065d2d4485a5444a6"
PROJECT = "https://github.com/lean-dojo/TorchLean"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args], timeout=180)


def archive_objects(name, url, rev, output, local=None):
    with tempfile.TemporaryDirectory() as directory:
        repo = Path(directory)
        git(repo, "init", "-q", "--bare")
        git(repo, "fetch", "-q", "--depth=1", local or url, rev)
        if git(repo, "rev-parse", "FETCH_HEAD").decode().strip() != rev:
            raise ValueError(f"{name} revision mismatch")
        with tarfile.open(output / (name + ".tar.gz"), "w:gz") as archive:
            for path in [repo / "shallow", repo / "objects"]:
                if path.exists():
                    archive.add(path, arcname=path.name)
        print(f"{name}: {rev}", flush=True)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("torchlean_checkout", type=Path)
    args.add_argument("new_directory", type=Path)
    opts = args.parse_args()
    dst = opts.new_directory.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    root = opts.torchlean_checkout.resolve()
    manifest = json.loads(git(root, "show", TORCHLEAN + ":lake-manifest.json"))
    archive_objects("TorchLean", PROJECT, TORCHLEAN, dst, local=root)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(archive_objects, p["name"].strip("«»"), p["url"], p["rev"], dst)
                 for p in manifest["packages"]]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
