"""Verify immutable GitHub Actions pins and setup-uv SHA-256 checksum enforcement."""
import unittest

from dependencies import remote_ref, require_setup_uv_checksum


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

    def test_setup_uv_checksum_accepts_literal_and_matrix_pins(self):
        digest_a = "0123456789abcdef" * 4
        digest_b = "fedcba9876543210" * 4
        step = {"with": {"version": "0.13.10", "checksum": digest_a}}
        self.assertEqual(require_setup_uv_checksum(step, {}, "ci.yml"), (digest_a,))

        matrix_step = {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}}
        include_job = {
            "strategy": {
                "matrix": {
                    "include": [
                        {"os": "macos-latest", "uv_checksum": digest_a},
                        {"os": "windows-latest", "uv_checksum": digest_b},
                    ]
                }
            }
        }
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, include_job, "platform-smoke.yml"),
            (digest_a, digest_b),
        )

        list_job = {"strategy": {"matrix": {"uv_checksum": [digest_a, digest_b]}}}
        self.assertEqual(
            require_setup_uv_checksum(matrix_step, list_job, "platform-smoke.yml"),
            (digest_a, digest_b),
        )

    def test_setup_uv_checksum_rejects_missing_and_malformed_controls(self):
        valid = "0123456789abcdef" * 4
        bad_cases = [
            ("missing-checksum", {"with": {"version": "0.13.10"}}, {}),
            ("missing-with", {}, {}),
            ("empty-checksum", {"with": {"version": "0.13.10", "checksum": ""}}, {}),
            ("whitespace-checksum", {"with": {"version": "0.13.10", "checksum": "   "}}, {}),
            ("uppercase-hex", {"with": {"version": "0.13.10", "checksum": valid.upper()}}, {}),
            ("short-hex", {"with": {"version": "0.13.10", "checksum": valid[:-1]}}, {}),
            ("long-hex", {"with": {"version": "0.13.10", "checksum": valid + "0"}}, {}),
            ("non-hex", {"with": {"version": "0.13.10", "checksum": "g" * 64}}, {}),
            ("non-matrix-expr", {"with": {"version": "0.13.10", "checksum": "${{ vars.UV_CHECKSUM }}"}}, {}),
            ("matrix-missing-strategy", {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}}, {}),
            (
                "matrix-include-missing-entry",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": [{"os": "macos-latest", "uv_checksum": valid}, {"os": "windows-latest"}]}}},
            ),
            (
                "matrix-include-bad-hex",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": [{"os": "macos-latest", "uv_checksum": valid.upper()}]}}},
            ),
            (
                "matrix-empty-include",
                {"with": {"version": "0.13.10", "checksum": "${{ matrix.uv_checksum }}"}},
                {"strategy": {"matrix": {"include": []}}},
            ),
        ]
        for label, step, job in bad_cases:
            with self.subTest(control=label), self.assertRaises(SystemExit):
                require_setup_uv_checksum(step, job, "planted.yml")


if __name__ == "__main__":
    unittest.main()
