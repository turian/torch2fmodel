"""Prepare devbox input bytes from the SASSEC archive and two upstream Git checkouts."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tomllib
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
SASSEC = "775de730c19f325043748a87db518d4385433238a5d5a9fd3b017efbc957d865"


def stage_crate(package, vendor):
    name, version = package["name"], package["version"]
    tag = f"{name}-{version}"
    url = f"https://static.crates.io/crates/{name}/{tag}.crate"
    with urllib.request.urlopen(url, timeout=90) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != package["checksum"]:
        raise ValueError(f"Cargo.lock checksum mismatch for {tag}")
    hashes = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as crate:
        for entry in crate:
            path = PurePosixPath(entry.name)
            if not path.parts or path.parts[0] != tag or ".." in path.parts:
                raise ValueError(entry.name)
            if entry.isdir():
                continue
            if not entry.isfile():
                raise ValueError(entry.name)
            data = crate.extractfile(entry).read()
            dst = vendor / path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            hashes[str(path.relative_to(tag))] = hashlib.sha256(data).hexdigest()
    (vendor / tag / ".cargo-checksum.json").write_text(
        json.dumps({"files": hashes, "package": package["checksum"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sassec_zip", "pyeval_checkout", "rust_checkout", "new_directory"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    manifest = json.loads((HERE / "inputs.json").read_text())
    repos = {"PyEvalAudio": args.pyeval_checkout, "audioeval-rs": args.rust_checkout}
    with args.sassec_zip.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SASSEC:
            raise ValueError("Unexpected SASSEC archive")
    dest = args.new_directory
    dest.mkdir()
    with zipfile.ZipFile(args.sassec_zip) as archive:
        for name, digest in manifest["sha256"].items():
            if name.endswith(".wav"):
                content = archive.read("SASSEC/Signals/" + name)
            else:
                repo, relative = name.split("/", 1)
                revision = manifest["revisions"][repo]
                content = subprocess.check_output(["git", "-C", repos[repo], "show", f"{revision}:{relative}"])
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Unexpected bytes for {name}")
            target = dest / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
    packages = tomllib.loads((HERE / "Cargo.lock").read_text())["package"]
    for package in packages:
        if "checksum" in package:
            stage_crate(package, dest / "vendor")


if __name__ == "__main__":
    main()
