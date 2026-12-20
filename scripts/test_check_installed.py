"""Exercise a wrongly resolved scorer module inside a genuine installed-wheel environment."""
from importlib import metadata, util
from pathlib import Path
import runpy
import sys
import tempfile
from unittest.mock import patch
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    check = runpy.run_path(str(root / "scripts/check_installed.py"))["check_modules"]
    wheel, = (root / "dist").glob("*.whl")
    dist = metadata.distribution("torch2fmodel")
    observe = runpy.run_path(str(root / "experiments/verification/installation.py"))["check_installation"]
    count = check(wheel, dist)
    observe(wheel)
    # Change only the wheel copy. Keep the installed package and both RECORDs intact.
    manifest = "torch2fmodel/gpu-capabilities.json"
    with tempfile.TemporaryDirectory() as tmp:
        altered = Path(tmp) / wheel.name
        with zipfile.ZipFile(wheel) as original, zipfile.ZipFile(altered, "w") as changed:
            for entry in original.infolist():
                data = original.read(entry)
                if entry.filename == manifest:
                    data = data.replace(b'"base"', b'"test"')
                changed.writestr(entry, data)
        try:
            check(altered, dist)
        except RuntimeError as exc:
            if str(exc) != f"Installed file differs from wheel RECORD or payload: {manifest}":
                raise
        else:
            raise AssertionError("A changed GPU manifest passed as the installed file")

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
