"""Run the CPU comparison controls, which otherwise run only by hand before a measurement."""
import importlib.util
from pathlib import Path
import sys
import unittest

# The comparison reads Linux process facts, and NumPy arrives with the metrics extra.
if not sys.platform.startswith("linux") or importlib.util.find_spec("numpy") is None:
    raise unittest.SkipTest("the CPU comparison needs Linux and NumPy")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "batch"))
from compare_checks import Controls  # noqa: E402, F401
