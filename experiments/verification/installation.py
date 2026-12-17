"""Check the isolated installation before reading any observation inputs."""
from importlib import metadata
import os
from pathlib import Path
import re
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
