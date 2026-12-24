"""A McGill Octave timeout names the recording and the time it took."""
import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


def _load_matrix():
    path = Path(__file__).resolve().parents[1] / "experiments/upstream-paper/matrix.py"
    spec = importlib.util.spec_from_file_location("_reference_matrix", path)
    module = importlib.util.module_from_spec(spec)
    # matrix.py adds the six-pairs folder to sys.path. Undo that after the import.
    with patch.object(sys, "path", list(sys.path)):
        spec.loader.exec_module(module)
    return module


class ReferenceTimeout(unittest.TestCase):
    def test_timeout_names_the_recording_and_keeps_the_original_exception(self):
        matrix = _load_matrix()
        original = subprocess.TimeoutExpired(["octave"], 120)
        for name, label in (("orig/speech.wav", "orig/speech.wav"), (None, "digest-folder")):
            with self.subTest(name=name), \
                    patch.object(matrix.subprocess, "run", side_effect=original), \
                    patch.object(matrix.time, "monotonic", side_effect=[10.0, 130.25]):
                original.__notes__ = []
                with self.assertRaises(subprocess.TimeoutExpired) as raised:
                    matrix.observe_mcgill(Path("."), Path("."), Path("digest-folder"), name)
                self.assertIs(raised.exception, original)
                self.assertEqual(raised.exception.__notes__,
                                 [f"McGill Octave timed out on {label} after 120.2s"])
