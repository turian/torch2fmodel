"""Run one part of the suite: `ranks` or `rest`. The two parts together are every test.

`ranks` holds each test module that starts distributed ranks. CI runs it with nothing beside it,
because a two-rank Gloo test has aborted once while another test process ran on the same machine.
"""
from pathlib import Path
import re
import sys
import unittest

TESTS = Path(__file__).resolve().parents[1] / "tests"
STARTS_RANKS = re.compile(r"init_process_group|distributed_eval\.py|torch\.multiprocessing|mp\.spawn")


def cases(suite):
    for item in suite:
        yield from cases(item) if isinstance(item, unittest.TestSuite) else (item,)


def main():
    part, = sys.argv[1:]
    if part not in ("ranks", "rest"):
        sys.exit("expected ranks or rest")
    rank_modules = {path.stem for path in TESTS.glob("test_*.py") if STARTS_RANKS.search(path.read_text("utf-8"))}
    # A module that fails to import is not in rank_modules, so `rest` still reports it.
    suite = unittest.TestSuite(
        case for case in cases(unittest.defaultTestLoader.discover(str(TESTS)))
        if (type(case).__module__ in rank_modules) == (part == "ranks"))
    # The same warning filter as `python -m unittest`.
    result = unittest.TextTestRunner(verbosity=2, warnings=None if sys.warnoptions else "default").run(suite)
    sys.exit(not (result.wasSuccessful() and result.testsRun))


if __name__ == "__main__":
    main()
