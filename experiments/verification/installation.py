"""Check the isolated installation before reading any observation inputs.

The observers also share their recipe check, their first observation fields, their entry point and
their number encoder here. This file imports neither the package nor, at its top, Torch.
"""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import struct
import sys
import tomllib

_RELEASE_VERSION_RE = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")


def check_version(installed, wheel=None):
    # Verify selects the version before installing the original or a mutation.
    # Torch's own smoke job builds from the reviewed checkout beside this probe.
    expected = os.environ.get("TORCH2FMODEL_EXPECTED_VERSION")
    if expected is None:
        project = Path(__file__).resolve().parents[2] / "pyproject.toml"
        expected = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
    if not isinstance(expected, str) or not _RELEASE_VERSION_RE.fullmatch(expected):
        raise RuntimeError(f"Unsupported torch2fmodel version pin {expected!r}")
    if installed != expected:
        raise RuntimeError(f"Expected torch2fmodel {expected}, installed {installed}")
    if wheel is not None and wheel.name != f"torch2fmodel-{expected}-py3-none-any.whl":
        raise RuntimeError(f"Expected the torch2fmodel {expected} wheel")


def check_installation(wheel=None):
    if not sys.flags.isolated or sys.byteorder != "little":
        raise RuntimeError("Expected an isolated little-endian interpreter")
    dist = metadata.distribution("torch2fmodel")
    check_version(dist.version, wheel)
    owned = {dist.locate_file(file).resolve() for file in dist.files or ()}
    prefix = Path(sys.prefix).resolve()
    loaded = {Path(mod.__file__).resolve() for name, mod in sys.modules.items()
              if name == "torch2fmodel" or name.startswith("torch2fmodel.")}
    if not loaded or not loaded <= owned or not all(path.is_relative_to(prefix) for path in loaded):
        raise RuntimeError("Unexpected torch2fmodel import origin")
    return owned


def load_recipe(raw, schema):
    recipe = json.loads(raw)
    if recipe.get("schema") != schema:
        raise ValueError(f"Unsupported recipe schema: {recipe.get('schema')!r}")
    return recipe


def receipt(schema, raw, **libraries):
    """Return the fields an observation starts with, in order."""
    import torch

    return {"schema": schema, "recipe_sha256": sha256(raw).hexdigest(), "python": platform.python_version(),
            "torch": str(torch.__version__), **libraries,
            "torch2fmodel_version": metadata.version("torch2fmodel")}


def f64_bits(value):
    """Return the 16 hex digits of the binary64 encoding."""
    return struct.pack(">d", float(value)).hex()


def encode_f64(value):
    """JSON has no NaN or infinity, so we name them and always report the bits."""
    x = float(value)
    kind = "finite" if x - x == 0 else "nan" if x != x else "+inf" if x > 0 else "-inf"
    return {"value": x if kind == "finite" else None, "bits": f64_bits(x), "kind": kind}


def run(observe_recipe, description, observer=None):
    """Print what observe_recipe sees for the recipe on stdin, after checking the installation.

    Given the observer's own path, also take --commit and name the observer and the wheel.
    """
    import torch

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--wheel", type=Path, default=None)
    if observer is not None:
        parser.add_argument("--commit", help="source commit the caller built the wheel from, recorded as given")
    args = parser.parse_args()

    check_installation(args.wheel)
    torch.set_num_threads(1)
    observation = observe_recipe(sys.stdin.buffer.read())
    if observer is not None:
        observation["observer_sha256"] = sha256(Path(observer).read_bytes()).hexdigest()
        if args.wheel is not None:
            observation["wheel_sha256"] = sha256(args.wheel.read_bytes()).hexdigest()
        if args.commit is not None:
            observation["source_commit"] = args.commit
    print(json.dumps(observation, allow_nan=False))
