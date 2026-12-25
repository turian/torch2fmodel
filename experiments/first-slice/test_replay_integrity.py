"""Regression checks for complete-frame verdicts and assertion-based verification."""
from pathlib import Path
import subprocess
import sys
import unittest

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS / "upstream-paper"))
from matrix import compare


class ReplayIntegrity(unittest.TestCase):
    def test_complete_frame_verdict(self):
        case = {"bounds": [8192, 11264], "complete_frames": [7, 11]}
        row = {"bounds": case["bounds"], "details": {}, "status": "observed"}
        wanted = [7, 8, 9, 10, 11]

        def compare_frames(frames):
            return compare(case, dict(row, frames=frames))

        self.assertEqual(compare_frames(wanted)["frame_grid"], "match")
        padded = compare_frames(wanted + [15])
        self.assertEqual(padded["frame_grid"], "complete frames match; extra finite-file candidate")
        self.assertEqual(padded["outside_complete_grid"], [15])
        for frames, position, expected, observed, missing, extra in (
            ([7, 9, 8, 10, 11], 1, 8, 9, [], []),
            ([7, 8, 10, 11], 2, 9, 10, [9], []),  # a dropped interior frame
            ([7, 8, 9, 10], 4, 11, None, [11], []),  # a dropped final frame
            ([7, 8, 9, 10, 11, 11], 5, None, 11, [], [11]),
            ([7, 9, 8, 10, 11, 11], 1, 8, 9, [], [11]),
        ):
            with self.subTest(frames=frames):
                result = compare_frames(frames)
                self.assertEqual(result["frame_grid"], "different complete frames")
                self.assertEqual(result["missing_complete"], missing)
                self.assertEqual(result["extra_complete"], extra)
                self.assertEqual(result["first_complete_difference"],
                                 dict(position=position, expected=expected, observed=observed))

    def test_optimized_assertion_based_entry_points_refuse_to_run(self):
        for script in ("first-slice/run.py", "first-slice/power/replay.py",
                       "first-slice/temporal/replay.py", "first-slice/excitation/replay.py"):
            with self.subTest(script=script):
                run = subprocess.run([sys.executable, "-O", EXPERIMENTS / script], capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0)
                self.assertIn("Verification requires Python assertions", run.stderr)


if __name__ == "__main__":
    unittest.main()
