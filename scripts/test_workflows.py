"""Check rules that every workflow must keep. Standard library only."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = {path.name: path.read_text() for path in sorted((ROOT / ".github/workflows").glob("*.yml"))}
# A group of its own for every run outside a pull request, so no later run can replace a pending one.
OWN_GROUP_PER_RUN = "github.event_name == 'pull_request' && github.ref || github.run_id }}"


class WorkflowRules(unittest.TestCase):
    def test_no_runner_from_the_retired_owner(self):
        for name, text in WORKFLOWS.items():
            with self.subTest(name):
                self.assertNotRegex(text, r"blacksmith-\d+vcpu|turian-2027")

    def test_no_workflow_hides_a_failed_step_or_job(self):
        # GitHub reports a failure that may continue as a success, and the release checks read that.
        hides = re.compile(r"continue-on-error", re.I)
        self.assertRegex("      - continue-on-error: true\n", hides)
        # Composite actions have steps too, and GitHub reads both endings.
        github = ROOT / ".github"
        files = [path for path in github.rglob("*.y*ml") if path.parent.parent in (github, github / "actions")]
        self.assertTrue({"publish.yml", "action.yml"} <= {path.name for path in files})
        for path in files:
            with self.subTest(str(path.relative_to(ROOT))):
                self.assertNotRegex(path.read_text(), hides)

    def test_devbox_recipes_name_this_repository(self):
        recipe = (ROOT / "experiments/six-pairs/README.md").read_text()
        self.assertIn('"turian/torch2fmodel@$twof_revision"', recipe)

    def test_runs_of_main_never_wait_in_a_shared_group(self):
        for name, text in WORKFLOWS.items():
            group = re.search(r"^concurrency:\n  group: (.*)$", text, re.M)
            if group and re.search(r"^  push:", text, re.M):
                with self.subTest(name):
                    self.assertTrue(group[1].endswith(OWN_GROUP_PER_RUN), group[1])

    def test_octave_jobs_fix_or_record_the_fftw_threads(self):
        for name, text in WORKFLOWS.items():
            top, _, jobs = text.partition("\njobs:\n")
            for job in re.split(r"^(?=  [\w-]+:$)", jobs, flags=re.M):
                if re.search(r"apt-get .*install .*\boctave\b", job):
                    with self.subTest(name, job=job.split(":")[0].strip()):
                        self.assertRegex(top + job, r"OMP_NUM_THREADS|fftw\('threads'\)")


if __name__ == "__main__":
    unittest.main()
