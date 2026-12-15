"""Check a private release rehearsal against the intended Python-only payload."""
import hashlib
from email.parser import BytesParser
from pathlib import Path
import tarfile
import tomllib
import zipfile

from packaging.metadata import Metadata


def check_metadata(data, description):
    """Validate every Core Metadata field and the exact Markdown shown on PyPI."""
    metadata = Metadata.from_email(data, validate=True)
    if metadata.description_content_type != "text/markdown":
        raise ValueError("Expected the Markdown content type")
    if not description.strip() or metadata.description != description:
        raise ValueError("Expected the complete description from PACKAGE.md")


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
        "__init__", "_basic_bands", "batch", "detection", "excitation", "frames", "functional", "metric",
        "modulation", "power", "read_plan", "reducers", "score", "temporal", "waveform",
    )}
    licenses = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    with tarfile.open(source) as sdist, zipfile.ZipFile(wheel) as whl:
        if any(not (item.isreg() or item.isdir()) for item in sdist):
            raise ValueError("Unexpected special file in source archive")
        sources = modules | licenses | {"pyproject.toml", "pyproject.toml.orig", "PACKAGE.md", "PKG-INFO"}
        check_files([item.name for item in sdist if item.isfile()], {f"{base}/{p}" for p in sources})
        info = f"{base}.dist-info"
        metadata = {"WHEEL", "METADATA", "RECORD"} | {f"licenses/{p}" for p in licenses}
        check_files([p.filename for p in whl.infolist() if not p.is_dir()],
                    modules | {f"{info}/{p}" for p in metadata})
        # uv preserves the original and emits a TOML 1.0-compatible copy.
        config = (root / "pyproject.toml").read_bytes()
        if sdist.extractfile(f"{base}/pyproject.toml.orig").read() != config:
            raise ValueError("Original packaging configuration differs in the sdist")
        archived = sdist.extractfile(f"{base}/pyproject.toml").read()
        if tomllib.loads(archived.decode()) != tomllib.loads(config.decode()):
            raise ValueError("Rewritten packaging configuration changed meaning")
        for path in modules | licenses | {"PACKAGE.md"}:
            expected = (root / path).read_bytes()
            if sdist.extractfile(f"{base}/{path}").read() != expected:
                raise ValueError(f"Source archive differs in {path}")
            if path in modules | licenses:
                entry = path if path in modules else f"{info}/licenses/{path}"
                if whl.read(entry) != expected:
                    raise ValueError(f"Wheel differs in {path}")
        for data in (sdist.extractfile(f"{base}/PKG-INFO").read(), whl.read(f"{info}/METADATA")):
            check_metadata(data, (root / "PACKAGE.md").read_text(encoding="utf-8"))
            meta = BytesParser().parsebytes(data)
            if (meta["Name"] != name or meta["Version"] != version
                    or meta.get_all("Author") != ["Joseph Turian"]
                    or meta.get_all("Maintainer") != ["Joseph Turian"]
                    or meta.get_all("Requires-Dist") != ["torch>=2.13"]
                    or meta["Requires-Python"] != project["requires-python"]
                    or meta["License-Expression"] != "Apache-2.0"
                    or "Private :: Do Not Upload" not in meta.get_all("Classifier", [])):
                raise ValueError(f"Unexpected project metadata or missing private upload guard: {meta.items()}")
    for artifact in (source, wheel):
        print(f"{hashlib.sha256(artifact.read_bytes()).hexdigest()}  {artifact.name}")


if __name__ == "__main__":
    main()
