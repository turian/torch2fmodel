"""Local negative controls for the reference inputs, without Torch or Octave."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import check


class Evidence(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.data = self.root / "mcgill-reference"
        for name in check.PINNED | {"mcgill-reference/inputs.sha256"}:
            dest = self.root / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(check.EXPERIMENTS / name, dest)

    def test_digest_and_inventory(self):
        check.check_pins(self.root)
        p = self.data / "frozen-challenge/A.tsv"
        p.write_bytes(p.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check.check_pins(self.root)
        p.unlink()
        with self.assertRaisesRegex(ValueError, "inventory"):
            check.check_pins(self.root)
        manifest = self.data / "inputs.sha256"
        manifest.write_text("\n".join(manifest.read_text().splitlines()[1:]))
        with self.assertRaisesRegex(ValueError, "Missing"):
            check.check_pins(self.root)

    def test_new_revision_and_changed_frame(self):
        runs = self.data / "frozen-challenge/runs.json"
        saved = json.loads(runs.read_bytes())
        saved["provenance"]["revision"] = "a" * 40
        runs.write_text(json.dumps(saved))
        check.compare(self.data)
        saved["cases"]["C"]["warmup"] += 1
        runs.write_text(json.dumps(saved))
        with self.assertRaisesRegex(ValueError, "runs.json"):
            check.compare(self.data)
        frames = self.data / "mcgill-frame-trace.json"
        payload = json.loads(frames.read_bytes())
        payload["anchors"][2]["driver_reads"][0][0] += 1
        frames.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "pair 2 changed driver_reads"):
            check.compare(self.data)


if __name__ == "__main__":
    unittest.main()
