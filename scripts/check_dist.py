"""Check the release archive pair against the checkout, release mode and optional prior digests."""
import argparse
from email import policy
from email.parser import BytesParser
import hashlib
from pathlib import Path
import stat
import tarfile
import tomllib
import zipfile

from packaging.metadata import Metadata


ROOT = Path(__file__).resolve().parents[1]
PRIVATE = "Private :: Do Not Upload"
GPU_CAPABILITIES = b'{"schema":"gpu-capabilities-v1","tier":"base","kernels":[]}\n'


def check_metadata(data, description):
    """Validate every Core Metadata field and the exact Markdown shown on PyPI."""
    metadata = Metadata.from_email(data, validate=True)
    if metadata.description_content_type != "text/markdown":
        raise ValueError("Expected the Markdown content type")
    if not description.strip() or metadata.description != description:
        raise ValueError("Expected the complete description from PACKAGE.md")


def check_project_metadata(data, project, mode):
    classifiers = project["classifiers"]
    private = [value for value in classifiers if value.startswith("Private ::")]
    if private != ([PRIVATE] if mode == "private" else []):
        raise ValueError(f"Unexpected private classifiers in {mode} project: {private}")
    expected = {
        "Name": ["torch2fmodel"],
        "Version": [project["version"]],
        "Summary": [project["description"]],
        "Keywords": [",".join(project["keywords"])],
        "Author": ["Joseph Turian"],
        "Maintainer": ["Joseph Turian"],
        "Provides-Extra": ["metrics"],
        "Requires-Dist": [
            "torch>=2.8 ; python_full_version < '3.15'",
            "torch>=2.15 ; python_full_version >= '3.15'",
            "torchmetrics>=1.7 ; extra == 'metrics'",
        ],
        "Requires-Python": [project["requires-python"]],
        "License-Expression": ["Apache-2.0"],
        "License-File": ["LICENSE", "THIRD_PARTY_NOTICES.md"],
        "Project-URL": [f"{label}, {url}" for label, url in project["urls"].items()],
        "Classifier": classifiers,
    }
    headers = BytesParser(policy=policy.default).parsebytes(data)
    allowed = {field.lower() for field in expected} | {"metadata-version", "description-content-type"}
    extra = {field.lower() for field in headers.keys()} - allowed
    if extra:
        raise ValueError(f"Unexpected metadata fields: {sorted(extra)}")
    for field, values in expected.items():
        actual = headers.get_all(field, [])
        if sorted(actual) != sorted(values):
            raise ValueError(f"Unexpected {field} metadata: {actual} (expected {values})")


def check_files(actual, expected):
    if sorted(actual) != sorted(expected):
        raise ValueError(f"Unexpected archive contents: {actual} (expected {sorted(expected)})")


def check_dist(root, dist, mode, checksums=None):
    if mode not in ("private", "public"):
        raise ValueError(f"Unknown distribution mode: {mode}")
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    name = "torch2fmodel"
    version = project["version"]
    base = f"{name}-{version}"
    wheel = dist / f"{base}-py3-none-any.whl"
    source = dist / f"{base}.tar.gz"
    artifacts = [source, wheel]
    inventory = artifacts.copy()
    if checksums is not None and checksums.parent.resolve() == dist.resolve():
        inventory.append(dist / checksums.name)
    check_files(list(dist.iterdir()), inventory)
    if any(p.is_symlink() or not p.is_file() for p in inventory):
        raise ValueError("Expected regular distribution files")
    receipt = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in artifacts)
    if checksums is not None and checksums.read_bytes() != receipt.encode("ascii"):
        raise ValueError("Distribution hashes differ from the qualified checksums")

    modules = {f"{name}/{part}.py" for part in (
        "__init__", "_basic_bands", "_compile", "batch", "detection", "excitation", "experimental", "frames", "functional",
        "metric", "modulation", "power", "read_plan", "reducers", "score", "temporal", "waveform",
    )}
    capabilities = f"{name}/gpu-capabilities.json"
    package_files = modules | {f"{name}/py.typed", capabilities}
    licenses = {"LICENSE", "THIRD_PARTY_NOTICES.md"}
    with tarfile.open(source) as sdist, zipfile.ZipFile(wheel) as whl:
        if any(not (item.isreg() or item.isdir()) for item in sdist):
            raise ValueError("Unexpected special file in source archive")
        sources = package_files | licenses | {"pyproject.toml", "pyproject.toml.orig", "PACKAGE.md", "PKG-INFO"}
        check_files([item.name for item in sdist if item.isfile()], {f"{base}/{p}" for p in sources})
        check_files([item.name for item in sdist if item.isdir()], {base, f"{base}/{name}"})
        info = f"{base}.dist-info"
        metadata = {"WHEEL", "METADATA", "RECORD"} | {f"licenses/{p}" for p in licenses}
        for item in whl.infolist():
            file_type = stat.S_IFMT(item.external_attr >> 16)
            if file_type and file_type != (stat.S_IFDIR if item.is_dir() else stat.S_IFREG):
                raise ValueError(f"Unexpected special file in wheel: {item.filename}")
        check_files([p.filename for p in whl.infolist() if not p.is_dir()],
                    package_files | {f"{info}/{p}" for p in metadata})
        check_files([p.filename for p in whl.infolist() if p.is_dir()],
                    {f"{name}/", f"{info}/", f"{info}/licenses/"})
        if (whl.read(capabilities) != GPU_CAPABILITIES
                or sdist.extractfile(f"{base}/{capabilities}").read() != GPU_CAPABILITIES):
            raise ValueError("Unexpected GPU capability manifest")
        # uv preserves the original and emits a TOML 1.0-compatible copy.
        config = (root / "pyproject.toml").read_bytes()
        if sdist.extractfile(f"{base}/pyproject.toml.orig").read() != config:
            raise ValueError("Original packaging configuration differs in the sdist")
        archived = sdist.extractfile(f"{base}/pyproject.toml").read()
        if tomllib.loads(archived.decode()) != tomllib.loads(config.decode()):
            raise ValueError("Rewritten packaging configuration changed meaning")
        for path in package_files | licenses | {"PACKAGE.md"}:
            expected = (root / path).read_bytes()
            if sdist.extractfile(f"{base}/{path}").read() != expected:
                raise ValueError(f"Source archive differs in {path}")
            if path in package_files | licenses:
                entry = path if path in package_files else f"{info}/licenses/{path}"
                if whl.read(entry) != expected:
                    raise ValueError(f"Wheel differs in {path}")
        for data in (sdist.extractfile(f"{base}/PKG-INFO").read(), whl.read(f"{info}/METADATA")):
            check_metadata(data, (root / "PACKAGE.md").read_text(encoding="utf-8"))
            check_project_metadata(data, project, mode)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("private", "public"), default="private")
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist")
    parser.add_argument("--checksums", type=Path, help="verify both archives against this prior checker output")
    args = parser.parse_args()
    print(check_dist(ROOT, args.dist_dir, args.mode, args.checksums), end="")


if __name__ == "__main__":
    main()
