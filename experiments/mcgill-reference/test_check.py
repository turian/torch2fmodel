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

    def test_duplicated_and_unknown_records(self):
        manifest = self.data / "inputs.sha256"
        records = manifest.read_text()
        for extra in (records.splitlines()[0], "0" * 64 + "  six-pairs/unknown.json"):
            manifest.write_text(records + extra + "\n")
            with self.assertRaisesRegex(ValueError, "duplicated or unknown"):
                check.check_pins(self.root)
        manifest.write_text(records)
        check.check_pins(self.root)
        (self.data / "frozen-challenge/F.tsv").touch()
        with self.assertRaisesRegex(ValueError, "inventory"):
            check.check_pins(self.root)

    def test_symlink_in_place_of_a_pinned_input(self):
        pinned = self.root / "six-pairs/inputs.json"
        copy = self.root / "inputs-copy.json"
        pinned.rename(copy)
        pinned.symlink_to(copy)
        self.assertEqual(pinned.read_bytes(), copy.read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            check.check_pins(self.root)

    def test_changed_tsv_word(self):
        check.compare(self.data)
        trace = self.data / "frozen-challenge/B.tsv"
        rows = trace.read_text().splitlines()
        words = rows[3].split("\t")
        words[1] = f"{int(words[1], 16) ^ 1:016x}"
        rows[3] = "\t".join(words)
        trace.write_text("\n".join(rows) + "\n")
        with self.assertRaisesRegex(ValueError, "differ in B.tsv"):
            check.compare(self.data)

    def test_reordered_six_pair_observations(self):
        frames = self.data / "mcgill-frame-trace.json"
        payload = json.loads(frames.read_bytes())
        payload["anchors"][:2] = payload["anchors"][1::-1]
        frames.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "pair 0 changed"):
            check.compare(self.data)


if __name__ == "__main__":
    unittest.main()
