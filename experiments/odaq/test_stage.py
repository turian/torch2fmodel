"""Offline controls with artificial PCM. No ODAQ material or listening grades."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

import torch
from torch2fmodel.waveform import score as waveform_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_stage as adapter


def encode(stage, samples):
    data = struct.pack(f"<{len(samples)}f", *(s / 32768 for s in samples))
    digest = hashlib.sha256(data).hexdigest()
    (stage / f"{digest}.f32le").write_bytes(data)
    return digest


class Stage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name)
        self.pairs = []
        for trial in range(30):
            n = (4 + trial % 2) * 1024
            left = [-32768, 32767] + [400] * (n - 2)
            right = [0] * 1504 + [500] * (n - 1504)
            reference = encode(self.stage, left + right)
            changed = encode(self.stage, left + [0] * n)
            for k in range(7):
                self.pairs.append(dict(id=f"trial{trial}/condition{k}.wav", channels=2,
                                       reference_sha256=reference, samples_per_channel=n,
                                       estimate_sha256=changed if k % 2 else reference))

    def run_stage(self, wheel=None, manifest_sha256=None):
        manifest = dict(version="odaq-v1-bsu", sample_rate=48000, pairs=self.pairs)
        raw = json.dumps(manifest).encode()
        (self.stage / "manifest.json").write_bytes(raw)
        adapter.run(READER, wheel or WHEEL, self.stage, manifest_sha256 or hashlib.sha256(raw).hexdigest(),
                    self.stage / "out.json")

    def test_installed_modules_must_match_the_wheel(self):
        with zipfile.ZipFile(WHEEL) as wheel:
            members = {name: wheel.read(name) for name in wheel.namelist()}
        module = "torch2fmodel/score.py"
        for label, changed in (("changed module", {module: members[module] + b"# changed\n"}),
                               ("extra module", {"torch2fmodel/extra.py": b""})):
            altered = self.stage / "altered.whl"
            with zipfile.ZipFile(altered, "w") as wheel:
                for name, data in {**members, **changed}.items():
                    wheel.writestr(name, data)
            with self.subTest(label), self.assertRaisesRegex(ValueError, "installed modules differ"):
                self.run_stage(wheel=altered)
            self.assertFalse((self.stage / "out.json").exists())

    def test_wrong_digests_leave_no_receipt(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch for manifest.json"):
            self.run_stage(manifest_sha256="0" * 64)
        changed = self.stage / f"{self.pairs[-2]['estimate_sha256']}.f32le"
        data = bytearray(changed.read_bytes())
        data[-1] ^= 1
        changed.write_bytes(data)
        with self.assertRaisesRegex(ValueError, f"SHA-256 mismatch for {changed.name}"):
            self.run_stage()
        self.assertFalse((self.stage / "out.json").exists())

    def test_invalid_feature_names_its_pair(self):
        # Artificial features stand in for a waveform that the scorer cannot reduce.
        target = self.pairs[1]["id"]
        nan, zero = (torch.tensor(v, dtype=torch.float64) for v in (float("nan"), 0.0))
        calls = []

        def scalar(ref, test):
            calls.append(None)
            return (nan, zero) if len(calls) == 2 else adapter_scalar(ref, test)

        def batch(refs, tests):
            features = adapter_batch(refs, tests)
            features[0][1] = nan
            return features

        adapter_scalar, adapter_batch = adapter.waveform_features, adapter.features_batch
        for name, broken, message in (("waveform_features", scalar, "must be finite"),
                                      ("features_batch", batch, "nonfinite batch feature")):
            with self.subTest(name), mock.patch.object(adapter, name, broken):
                with self.assertRaisesRegex(ValueError, f"^{target}: .*{message}"):
                    self.run_stage()
            self.assertFalse((self.stage / "out.json").exists())

    def test_order_and_joint_stereo(self):
        self.run_stage()
        saved = json.loads((self.stage / "out.json").read_bytes())
        self.assertEqual(saved["wheel_sha256"], hashlib.sha256(WHEEL.read_bytes()).hexdigest())
        rows = saved["rows"]
        self.assertEqual([r["id"] for r in rows], [p["id"] for p in self.pairs])
        for i in (1, 8):
            n = self.pairs[i]["samples_per_channel"]
            ref = torch.tensor([[-32768, 32767] + [400] * (n - 2),
                                [0] * 1504 + [500] * (n - 1504)], dtype=torch.int16)
            test = ref.clone()
            test[1].zero_()
            expected = waveform_score(ref, test).raw.item()
            self.assertEqual(rows[i]["scalar"]["raw"], expected)
            self.assertNotEqual(expected, rows[i - 1]["scalar"]["raw"])
        with self.assertRaises(FileExistsError):
            self.run_stage()

    def test_invalid_inputs_leave_no_receipt(self):
        self.pairs[-1]["estimate_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "regular file"):
            self.run_stage()
        n = self.pairs[-1]["samples_per_channel"]
        for invalid in (0.5, 32768, -32769, float("nan")):
            self.pairs[0]["estimate_sha256"] = encode(self.stage, [invalid] * (2 * self.pairs[0]["samples_per_channel"]))
            with self.assertRaisesRegex(ValueError, "exact PCM16"):
                self.run_stage()
        self.pairs[0]["estimate_sha256"] = encode(self.stage, [0] * (2 * n - 1))
        with self.assertRaisesRegex(ValueError, "wrong PCM length"):
            self.run_stage()
        self.pairs.pop()
        with self.assertRaisesRegex(ValueError, "210 ODAQ pairs"):
            self.run_stage()
        with self.assertRaisesRegex(ValueError, "unexpected torchzimtohrli"):
            adapter.load_reader(self.stage / "manifest.json")
        self.assertFalse((self.stage / "out.json").exists())


if __name__ == "__main__":
    READER, WHEEL = map(Path, sys.argv[1:])
    unittest.main(argv=[sys.argv[0], "-v"])
