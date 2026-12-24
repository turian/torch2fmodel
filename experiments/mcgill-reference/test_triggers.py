"""Check which changed files start the reference workflows, without Torch or Octave."""
import ast
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
TRACE, WHEEL, PILOT = "mcgill-trace", "waveform-score", "frame-pilot"
# Directories that the experiment scripts put on sys.path.
IMPORT_DIRS = tuple(ROOT / "experiments" / name for name in
                    ("six-pairs", "first-slice/mcgill", "upstream-paper", "frozen-challenge", "batch",
                     "first-slice/waveform", "first-slice/temporal"))


def workflow(name):
    return (ROOT / ".github/workflows" / f"{name}.yml").read_text()


def path_lists(name):
    """Return the pull request and push path lists. A YAML alias repeats the first."""
    lists = [re.findall(r"- '([^']+)'", block) for block in
             re.findall(r"^    paths:(?: &inputs)?\n((?:      - .*\n)+)", workflow(name), re.M)]
    if "    paths: *inputs\n" in workflow(name):
        lists *= 2
    if len(lists) != 2 or not all(lists):
        raise ValueError(f"Cannot read both path lists of {name}")
    return lists


def selected(path, patterns):
    """GitHub path filter order: the last matching pattern decides."""
    result = False
    for pattern in patterns:
        parts = re.split(r"(\*\*|\*)", pattern.removeprefix("!"))
        expression = "".join({"**": ".*", "*": "[^/]*"}.get(part, re.escape(part)) for part in parts)
        if re.fullmatch(expression, path):
            result = not pattern.startswith("!")
    return result


def imported(*entries):
    """Follow local imports, including those inside functions."""
    found, todo = set(), [ROOT / entry for entry in entries]
    while todo:
        path = todo.pop()
        if path in found:
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                matches = [folder / f"{name}.py" for folder in (path.parent, *IMPORT_DIRS)
                           if (folder / f"{name}.py").is_file()]
                todo.extend(matches[:1])
    return sorted(str(path.relative_to(ROOT)) for path in found)


class TriggerPaths(unittest.TestCase):
    def check(self, name, path, expected):
        for event, patterns in zip(("pull_request", "push"), path_lists(name), strict=True):
            with self.subTest(workflow=name, event=event, path=path):
                self.assertEqual(selected(path, patterns), expected)

    def test_changed_path_table(self):
        # path: (regenerates the Octave observations, replays them against the wheel)
        table = {
            "torch2fmodel/score.py": (False, True),
            "experiments/frozen-challenge/challenge.py": (True, True),
            "experiments/first-slice/mcgill/PQtraceState.m": (True, True),
            "experiments/first-slice/mcgill/replay_frames.py": (False, True),
            # A new fixture and a removed one.
            "experiments/mcgill-reference/frozen-challenge/F.tsv": (True, True),
            "experiments/mcgill-reference/frozen-challenge/A.tsv": (True, True),
            ".github/workflows/mcgill-trace.yml": (True, True),
            ".github/workflows/release-qualification.yml": (True, True),
            ".github/workflows/waveform-score.yml": (False, True),
            # Observer dependencies. The observer control reads its pin from the publisher.
            ".github/actions/observer-control/action.yml": (False, True),
            "scripts/publish_candidate.py": (False, True),
            "scripts/ci_pair.sh": (True, True),
            "experiments/six-pairs/wavread.m": (True, True),
            "docs/research.md": (False, False),
        }
        for path, (trace, wheel) in table.items():
            self.check(TRACE, path, trace)
            self.check(WHEEL, path, wheel)

    def test_imports_of_the_reference_generators(self):
        paths = imported("experiments/first-slice/mcgill/trace.py",
                         "experiments/frozen-challenge/evaluate.py",
                         "experiments/mcgill-reference/check.py")
        self.assertIn("experiments/six-pairs/alternatives.py", paths)
        for path in paths:
            self.check(TRACE, path, True)
            self.check(WHEEL, path, True)

    def test_wheel_replays_and_their_imports(self):
        replays = ("mcgill-reference/test_check.py", "mcgill-reference/test_triggers.py",
                   "mcgill-reference/check.py", "frozen-challenge/native.py",
                   "first-slice/mcgill/replay_reducers.py", "first-slice/mcgill/replay_frames.py")
        for script in replays:
            # A step may name the script or run it through unittest discovery.
            with self.subTest(replay=script):
                self.assertIn(f'"$root/{script}"', workflow(WHEEL))
        self.assertIn("uses: ./.github/actions/observer-control", workflow(WHEEL))
        for job in (TRACE, WHEEL):
            self.assertIn(f"uses: ./.github/workflows/{job}.yml", workflow("release-qualification"))
        paths = imported(*(f"experiments/{script}" for script in replays))
        # replay_six.py reaches this through a sys.path entry; an unresolved name is skipped.
        self.assertIn("experiments/first-slice/temporal/fixture.py", paths)
        for path in paths:
            self.check(WHEEL, path, True)

    def test_frame_pilot_inputs(self):
        paths = imported("experiments/frame-pilot/pilot.py", "experiments/frame-pilot/block_law.py",
                         "torch2fmodel/frames.py")
        self.assertIn("torch2fmodel/reducers.py", paths)
        # Files that the pilot reads as data.
        paths += ["experiments/upstream-paper/predictions.json", "experiments/six-pairs/inputs.json",
                  "experiments/six-pairs/wavread.m", "experiments/frame-pilot/reference.jsonl",
                  "experiments/first-slice/results/blacksmith-49215899305.json"]
        for path in paths:
            self.check(PILOT, path, True)
        self.check(PILOT, "docs/research.md", False)


if __name__ == "__main__":
    unittest.main()
