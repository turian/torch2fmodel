"""Verify that both external forms of GitHub Actions inputs have immutable pins."""
import unittest

from dependencies import remote_ref


class DependencyRefs(unittest.TestCase):
    def test_workflow_commits_and_marketplace_actions(self):
        sha = "ab" * 20
        workflow = "org/reader/.github/workflows/verify.yml"
        self.assertEqual(remote_ref(workflow + "@" + sha), ("org/reader", True, sha))
        self.assertEqual(remote_ref("actions/checkout@" + sha), ("actions/checkout", False, sha))
        for ref in (workflow + "@main", workflow + "@v1.0.0", workflow + "@" + sha[:12],
                    "org/reader/verify.yml@" + sha, "actions/checkout@v7"):
            with self.subTest(ref=ref), self.assertRaises(SystemExit):
                remote_ref(ref)


if __name__ == "__main__":
    unittest.main()
