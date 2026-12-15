"""Check a private release rehearsal against the intended Python-only payload."""
import hashlib
from email.parser import BytesParser
from pathlib import Path
import tarfile
import tomllib
import zipfile


def check_files(actual, expected):
    if sorted(actual) != sorted(expected):
        raise ValueError(f"Unexpected archive contents: {actual} (expected {sorted(expected)})")


def main():
    root = Path(__file__).resolve().parents[1]
    dist = root / "dist"
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    name = "torch2fmodel"
    version = project["version"]
    base = f"{name}-{version}"
    wheel = dist / f"{base}-py3-none-any.whl"
    source = dist / f"{base}.tar.gz"
    check_files(list(dist.iterdir()), [wheel, source])
    modules = {f"{name}/{part}.py" for part in (
        "__init__", "_basic_bands", "batch", "detection", "excitation", "frames",
        "modulation", "power", "read_plan", "reducers", "score", "temporal", "waveform",
    )}
    licenses = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    with tarfile.open(source) as sdist, zipfile.ZipFile(wheel) as whl:
        if any(not (item.isreg() or item.isdir()) for item in sdist):
            raise ValueError("Unexpected special file in source archive")
        sources = modules | licenses | {"pyproject.toml", "PACKAGE.md", "PKG-INFO"}
        check_files([item.name for item in sdist if item.isfile()], {f"{base}/{p}" for p in sources})
        info = f"{base}.dist-info"
        metadata = {"WHEEL", "METADATA", "RECORD"} | {f"licenses/{p}" for p in licenses}
        check_files([p.filename for p in whl.infolist() if not p.is_dir()],
                    modules | {f"{info}/{p}" for p in metadata})
        for path in sources - {"PKG-INFO"}:
            expected = (root / path).read_bytes()
            if sdist.extractfile(f"{base}/{path}").read() != expected:
                raise ValueError(f"Source archive differs in {path}")
            if path in modules | licenses:
                entry = path if path in modules else f"{info}/licenses/{path}"
                if whl.read(entry) != expected:
                    raise ValueError(f"Wheel differs in {path}")
        for data in (sdist.extractfile(f"{base}/PKG-INFO").read(), whl.read(f"{info}/METADATA")):
            meta = BytesParser().parsebytes(data)
            if (meta["Name"] != name or meta["Version"] != version
                    or meta.get_all("Requires-Dist") != ["torch>=2.13"]
                    or meta["Requires-Python"] != project["requires-python"]
                    or meta["License-Expression"] != "Apache-2.0"
                    or "Private :: Do Not Upload" not in meta.get_all("Classifier", [])):
                raise ValueError("Unexpected project metadata or missing private upload guard")
    for artifact in (source, wheel):
        print(f"{hashlib.sha256(artifact.read_bytes()).hexdigest()}  {artifact.name}")


if __name__ == "__main__":
    main()
