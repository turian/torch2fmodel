"""Exercise a wrongly resolved scorer module inside a genuine installed-wheel environment."""
from importlib import metadata, util
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


def main():
    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "scripts/check_installed.py"))["check_modules"]
    wheel, = (root / "dist").glob("*.whl")
    dist = metadata.distribution("torch2fmodel")
    observe = runpy.run_path(str(root / "experiments/verification/installation.py"))["check_installation"]
    count = check(wheel, dist)
    observe(wheel)
    name = "torch2fmodel.power"
    spec = util.spec_from_file_location(name, root / "torch2fmodel/power.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with patch.dict(sys.modules, {name: module}):
        try:
            check(wheel, dist)
        except RuntimeError as exc:
            if f"Wrong import origin for {name}:" not in str(exc):
                raise
        else:
            raise AssertionError("A checkout module passed as an installed module")
        try:
            observe(wheel)
        except RuntimeError as exc:
            if str(exc) != "Unexpected torch2fmodel import origin":
                raise
        else:
            raise AssertionError("The observer accepted a checkout module")
    observe(wheel)
    if check(wheel, dist) != count:
        raise AssertionError("Restored runtime did not verify the same module inventory")
    print(f"Rejected checkout {name} and verified all {count} restored wheel modules")


if __name__ == "__main__":
    main()
