"""Run in isolated mode outside the checkout using the clean wheel environment."""
import argparse
import base64
import csv
import hashlib
import doctest
from importlib import import_module, metadata, util
import io
from pathlib import Path
import platform
import sys
import zipfile

import torch
import torch2fmodel


def check_modules(wheel, dist):
    """Match installed modules and GPU manifest to the bytes and RECORD in the exact wheel."""
    with zipfile.ZipFile(wheel) as archive:
        record_name = f"torch2fmodel-{dist.version}.dist-info/RECORD"
        with archive.open(record_name) as data:
            rows = {name: (digest, size) for name, digest, size in csv.reader(io.TextIOWrapper(data))}
        modules = {name for name in archive.namelist() if name.startswith("torch2fmodel/") and name.endswith(".py")}
        manifest = "torch2fmodel/gpu-capabilities.json"
        if manifest not in archive.namelist():
            raise RuntimeError("Missing GPU manifest in wheel")
        paths = modules | {manifest}
        installed = {p.as_posix(): p for p in dist.files or () if p.as_posix() in paths}
        if "torch2fmodel/__init__.py" not in paths or set(installed) != paths:
            raise RuntimeError("Installed RECORD does not contain every module and the GPU manifest")
        for name in sorted(paths):
            fullname = name.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
            expected_origin = Path(installed[name].locate()).resolve()
            if name == manifest:
                origin = Path(torch2fmodel.__file__).with_name("gpu-capabilities.json").resolve()
            elif fullname == "torch2fmodel.metric" and util.find_spec("torchmetrics") is None:
                try:
                    import_module(fullname)
                except ModuleNotFoundError as exc:
                    if exc.name != "torchmetrics" or "torch2fmodel[metrics]" not in str(exc):
                        raise RuntimeError(f"Unexpected error importing {fullname}: {exc}") from exc
                else:
                    raise RuntimeError("Expected torch2fmodel.metric to require torch2fmodel[metrics]")
                origin = expected_origin
            else:
                origin = Path(import_module(fullname).__file__).resolve()
            if origin != expected_origin or Path(sys.prefix) not in origin.parents:
                raise RuntimeError(f"Wrong import origin for {fullname}: {origin}")
            data = origin.read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if (rows.get(name) != (f"sha256={digest}", str(len(data)))
                    or installed[name].hash is None or installed[name].hash.mode != "sha256"
                    or installed[name].hash.value != digest
                    or installed[name].size != len(data) or data != archive.read(name)):
                raise RuntimeError(f"Installed file differs from wheel RECORD or payload: {name}")
    return len(modules)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--torch", required=True)
    args = parser.parse_args()
    supported = {
        "3.13.18": ("2.14.1+cpu", "2.15.0+cpu"),
        "3.15.0": ("2.15.0+cpu",),
    }
    if args.torch not in supported.get(args.python, ("2.13.0+cpu",)):
        parser.error(f"Unexpected CPU job: Python {args.python} with Torch {args.torch}")
    root = Path(__file__).resolve().parents[1]
    dist = metadata.distribution("torch2fmodel")
    wheel, = (root / "dist").glob("*.whl")
    module = Path(torch2fmodel.__file__).resolve()
    if (root in module.parents or root in Path.cwd().parents or root == Path.cwd()
            or Path(sys.prefix) not in module.parents
            or dist.locate_file("torch2fmodel/__init__.py").resolve() != module
            or wheel.name != f"torch2fmodel-{dist.version}-py3-none-any.whl"):
        raise RuntimeError(f"Wrong installation or checkout import: {module}")
    count = check_modules(wheel, dist)
    print(f"Verified {count} installed module origins and wheel RECORD digests, plus the GPU manifest")
    print(f"Python {sys.version}, Torch {torch.__version__}, torch2fmodel {dist.version} at {module}")
    expected = (args.python, args.torch)
    actual = (platform.python_version(), torch.__version__)
    if actual != expected:
        raise RuntimeError(f"Expected Python and Torch {expected}, found {actual}")
    print(f"{platform.system()} {platform.machine()}, Torch threads {torch.get_num_threads()}")
    failed, attempted = doctest.testfile(str(root / "README.md"), module_relative=False)
    if failed or not attempted:
        raise RuntimeError(f"Quickstart failed {failed} of {attempted} examples")
    print(f"Installed scorer passed {attempted} quickstart examples")
    description = dist.read_text("METADATA").split("```python\n")
    if len(description) != 2:
        raise RuntimeError("Expected one package quickstart")
    exec(compile(description[1].split("```")[0], "PACKAGE.md", "exec"), {})


if __name__ == "__main__":
    main()
