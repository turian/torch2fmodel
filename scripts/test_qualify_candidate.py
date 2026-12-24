"""Exercise the independent handoff binding on both original archives and its CPU receipt."""
import json
import os
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

from qualify_candidate import qualify, sha256


class CandidateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dist = Path(tmp.name) / "dist"
        self.dist.mkdir()
        project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
        base = f"{project['name']}-{project['version']}"
        self.files = [self.dist / (base + ext) for ext in (".tar.gz", "-py3-none-any.whl")]
        for path in self.files:
            path.write_bytes(path.name.encode())
        digests = {p.name: sha256(p) for p in self.files}
        manifest = self.dist / "checksums.sha256"
        manifest.write_text("".join(f"{h}  {n}\n" for n, h in digests.items()))
        self.manifest_hash = sha256(manifest)
        commit = "d" * 40
        self.env = patch.dict(os.environ, GITHUB_SHA=commit, GITHUB_REPOSITORY="turian/torch2fmodel",
                              GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="1")
        self.env.start()
        self.addCleanup(self.env.stop)
        self.receipt = Path(tmp.name) / "evidence.json"
        self.evidence = dict(commit=commit, version=project["version"], artifacts=digests,
                             build_manifest_sha256=self.manifest_hash, reference_cpu={"status": "passed"},
                             environment={"private_rehearsal": True})
        self.pin = "turian/verify2fmodel/.github/workflows/verify-candidate.yml@" + "c" * 40

    def handoff(self):
        self.receipt.write_text(json.dumps(self.evidence))
        return qualify(self.dist, self.receipt, self.manifest_hash, "private", self.pin)

    def test_different_archives(self):
        for path in self.files:
            with self.subTest(filename=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.assertRaisesRegex(ValueError, "differs from the tested bytes"):
                    self.handoff()
                path.write_bytes(original)
                self.assertEqual(self.handoff()["artifacts"][path.name]["sha256"], sha256(path))

    def test_wrong_wheel_name_in_evidence(self):
        # Same digests, but the evidence says it tested a differently named wheel.
        sdist, wheel = (path.name for path in self.files)
        artifacts = self.evidence["artifacts"]
        renamed = {sdist: artifacts[sdist], wheel.replace("-py3-", "-cp312-"): artifacts[wheel]}
        with patch.dict(self.evidence, artifacts=renamed):
            with self.assertRaisesRegex(ValueError, "CPU evidence belongs to another"):
                self.handoff()
        self.assertIn(wheel, self.handoff()["artifacts"])

    def test_wrong_receipt(self):
        for key, value in (("artifacts", {}), ("commit", "e"*40), ("reference_cpu", {"status": "skipped"}),
                           ("environment", {"private_rehearsal": False})):
            with self.subTest(key=key), patch.dict(self.evidence, {key: value}):
                with self.assertRaisesRegex(ValueError, "CPU"):
                    self.handoff()
        self.assertEqual(self.handoff()["verifier"]["revision"], self.pin.split("@")[1])


if __name__ == "__main__":
    unittest.main()
