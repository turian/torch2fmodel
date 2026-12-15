"""Exercise the release collector against archived numerical rows without running the scorer."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('release_evidence', ROOT / 'scripts/release_evidence.py')
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


class ReleaseEvidence(unittest.TestCase):
    def setUp(self):
        self.profile, *self.native = evidence.rows(evidence.ORACLE.read_text())
        path = ROOT / 'experiments/six-pairs/results/sassec-native-torch.jsonl'
        self.header, *self.observed, self.summary = evidence.rows(path.read_text())

    def test_published_rows_and_mutations(self):
        record = evidence.corpus(self.observed, self.native, 'scalar')
        self.assertEqual((record['pairs'], record['identities']), (182, 14))
        self.assertEqual(record['max_abs_published'], self.summary['max_absolute_error'])
        for change in ('missing', 'reordered', 'nonfinite', 'out_of_budget', 'wrong_pcm', 'wrong_identity'):
            with self.subTest(change=change):
                rows = copy.deepcopy(self.observed)
                if change == 'missing':
                    rows.pop()
                elif change == 'reordered':
                    rows[0], rows[1] = rows[1], rows[0]
                elif change == 'nonfinite':
                    rows[0]['raw'] = float('nan')
                elif change == 'out_of_budget':
                    rows[0]['adb'] += 2e-9
                elif change == 'wrong_pcm':
                    rows[0]['pcm_sha256'][0] = '0' * 64
                else:
                    rows[0]['score'] -= 1e-9
                with self.assertRaises(ValueError):
                    evidence.corpus(rows, self.native, 'scalar')

    def test_changed_summary(self):
        def encode(items):
            return '\n'.join(map(json.dumps, items))
        observations = [{**r, 'clipped': r['score']} for r in self.observed]
        result = evidence.corpus(observations, self.native, 'batch')
        summary = dict(original_max_abs=result['max_abs_original'], device='cpu', pairs=182, references=14,
                       identities=14, corpus_sha256=self.header['corpus_sha256'])
        batch = [dict(batch_observation=r) for r in observations]
        batch += [dict(native_traces=6, retained_rows=2748, device='cpu'), dict(cross_item_nonzero=0)]
        batch += [dict(device='cpu', order=['sustained'], chunk=i+1, strided=False) for i in range(11)]
        logs = {'scalar.jsonl': encode([self.header,*self.observed,self.summary]), 'batch.log': encode([*batch,summary])}
        self.assertEqual(evidence.corpus_records(logs, self.header['revision'])[1]['pairs'], 182)
        summary['original_max_abs']['raw'] += 1e-16
        logs['batch.log'] = encode([*batch,summary])
        with self.assertRaisesRegex(ValueError, 'Batch summary differs'):
            evidence.corpus_records(logs, self.header['revision'])
        with self.assertRaisesRegex(ValueError, 'another revision'):
            evidence.corpus_records(logs, '0'*40)

    def test_substituted_build_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            dist = Path(temp)
            manifest = dist / 'checksums.sha256'
            artifacts = [dist / evidence.WHEEL, dist / (evidence.BASE+'.tar.gz')]
            for path in artifacts:
                path.write_bytes(path.name.encode())
            manifest.write_text(''.join(f'{evidence.digest(p)}  {p.name}\n' for p in artifacts))
            trusted = evidence.digest(manifest)
            self.assertEqual(evidence.archives(dist, trusted)[evidence.WHEEL], evidence.digest(artifacts[0]))
            artifacts[0].write_bytes(b'other')
            with self.assertRaisesRegex(ValueError, 'archives differ'):
                evidence.archives(dist, trusted)
            manifest.write_text(''.join(f'{evidence.digest(p)}  {p.name}\n' for p in artifacts))
            with self.assertRaisesRegex(ValueError, 'manifest SHA-256 mismatch'):
                evidence.archives(dist, trusted)


if __name__ == '__main__':
    unittest.main()
