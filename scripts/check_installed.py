"""Run in isolated mode outside the checkout using the clean wheel environment."""
import argparse
import doctest
from importlib import metadata
from pathlib import Path
import platform
import sys

import torch
import torch2fmodel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--torch", required=True, choices=("2.13.0+cpu", "2.14.1+cpu"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    dist = metadata.distribution("torch2fmodel")
    module = Path(torch2fmodel.__file__).resolve()
    if (root in module.parents or root in Path.cwd().parents or root == Path.cwd()
            or Path(sys.prefix) not in module.parents
            or dist.locate_file("torch2fmodel/__init__.py").resolve() != module
            or str(next(root.glob("dist/*.whl")).name) != f"torch2fmodel-{dist.version}-py3-none-any.whl"):
        raise RuntimeError(f"Wrong installation or checkout import: {module}")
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
