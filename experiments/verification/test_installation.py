"""Exercise the version pins without installing a wheel or importing Torch."""
import os
from pathlib import Path
import sys
import tomllib
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from installation import check_version


class Installation(unittest.TestCase):
    def test_release_and_historical_controls(self):
        for expected, other in (("0.9.1", "0.9.0"), ("0.9.0", "0.9.1")):
            with self.subTest(expected=expected), patch.dict(os.environ, TORCH2FMODEL_EXPECTED_VERSION=expected):
                wheel = Path(f"torch2fmodel-{expected}-py3-none-any.whl")
                swapped = Path(f"torch2fmodel-{other}-py3-none-any.whl")
                check_version(expected)  # Stereo replay has no wheel argument.
                check_version(expected, wheel)
                check_version(expected, "wrong" / wheel)  # Rust preserves the name of a mutation.
                for archive in (None, wheel, swapped):
                    with self.assertRaises(RuntimeError) as error:
                        check_version(other, archive)
                    self.assertEqual(str(error.exception), f"Expected torch2fmodel {expected}, installed {other}")
                with self.assertRaises(RuntimeError) as error:
                    check_version(expected, swapped)
                self.assertEqual(str(error.exception), f"Expected the torch2fmodel {expected} wheel")
                check_version(expected, wheel)

    def test_unsupported_pin_cannot_approve_itself(self):
        for version in ("", "0.9.2", "0.9.1+local"):
            with self.subTest(version=version), patch.dict(os.environ, TORCH2FMODEL_EXPECTED_VERSION=version):
                with self.assertRaisesRegex(RuntimeError, "^Unsupported torch2fmodel version pin"):
                    check_version(version, Path(f"torch2fmodel-{version}-py3-none-any.whl"))

    def test_smoke_uses_reviewed_project_metadata(self):
        with patch.dict(os.environ):
            os.environ.pop("TORCH2FMODEL_EXPECTED_VERSION", None)
            project = Path(__file__).resolve().parents[2] / "pyproject.toml"
            version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
            check_version(version)
            with self.assertRaisesRegex(RuntimeError, "^Expected torch2fmodel "):
                check_version("0.9.0" if version == "0.9.1" else "0.9.1")


if __name__ == "__main__":
    unittest.main()
