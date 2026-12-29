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
        versions = ("0.9.0", "0.9.1", "0.9.2", "0.9.3", "0.9.4", "0.9.5", "0.9.6", "0.9.7", "0.9.8", "0.9.9", "0.9.10", "0.10.0")
        for expected in versions:
            for other in versions:
                if other == expected:
                    continue
                with (
                    self.subTest(expected=expected, other=other),
                    patch.dict(os.environ, TORCH2FMODEL_EXPECTED_VERSION=expected),
                ):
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

    def test_malformed_pin_cannot_approve_itself(self):
        invalid_pins = (
            "",
            "0.9",
            "0.9.2a1",
            "0.9.2+local",
            "../0.9.2",
            "01.0.0",
            "0.9.2 ",
            " 0.9.2",
            "0.9.2\n",
            "latest",
            "0.9.2.0",
            "1\u0660.0.0",  # Arabic-Indic zero, which \d would accept.
        )
        for version in invalid_pins:
            with self.subTest(version=version), patch.dict(os.environ, TORCH2FMODEL_EXPECTED_VERSION=version):
                with self.assertRaisesRegex(RuntimeError, "^Unsupported torch2fmodel version pin"):
                    check_version(version, Path(f"torch2fmodel-{version}-py3-none-any.whl"))

    def test_non_string_project_version_is_rejected(self):
        # An environment pin is always a string; only pyproject.toml can supply another type.
        with patch.dict(os.environ), patch.object(tomllib, "loads", return_value={"project": {"version": 1}}):
            os.environ.pop("TORCH2FMODEL_EXPECTED_VERSION", None)
            with self.assertRaisesRegex(RuntimeError, "^Unsupported torch2fmodel version pin 1$"):
                check_version(1)

    def test_smoke_uses_reviewed_project_metadata(self):
        with patch.dict(os.environ):
            os.environ.pop("TORCH2FMODEL_EXPECTED_VERSION", None)
            project = Path(__file__).resolve().parents[2] / "pyproject.toml"
            version = tomllib.loads(project.read_text(encoding="utf-8"))["project"]["version"]
            check_version(version)
            with self.assertRaisesRegex(RuntimeError, "^Expected torch2fmodel "):
                check_version("0.9.0" if version != "0.9.0" else "0.9.1")


if __name__ == "__main__":
    unittest.main()
