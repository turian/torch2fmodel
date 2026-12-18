"""Exercise the release collector against archived numerical rows without running the scorer."""
import copy
from importlib.metadata import Distribution
import importlib.util
import json
from pathlib import Path
import runpy
import shutil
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

    def test_backward_record_keeps_tie_disagreement(self):
        # Exercise the same five result families on a deliberately small parser fixture.
        frames = json.loads((evidence.EXPERIMENTS / 'mcgill-reference/mcgill-frame-trace.json').read_bytes())
        six = [('synthetic-early-distortion-float-counts', 63)]
        six.extend((r['test'], len(r['stored_frames'])) for r in frames['anchors'])
        mono = [f'MONO_CASE {case} ' + json.dumps(dict(native=[0.]*4, scalar=[0.]*4, batch=[0.]*4,
                channels=2 if case=='duplicated-stereo' else 1, retained=4)) for case in evidence.MONO]
        mono.append('MONO_PASS 6 pairs; restored preroll and final-frame controls')
        challenge = dict(device='cpu', cases=list('ABCDE'), processed_frames=[184]*5, chunk_frames=16,
                         retained_frames=[173]*4+[71], retained_total=763)
        gradient = [dict(fixture=name, active=active, device='cpu', gradients={'raw': {'failed': failures}},
                         full_gradient_trial='FAIL' if failures else 'PASS')
                    for name, active, failures in [('sustained', 0, 3), ('asymmetric', 0, 0), ('asymmetric', 1, 0)]]
        gradient += [dict(autograd=-2, bilateral_steps=[dict(fixed=True, centered=-2)]*2),
                     dict(cross_chunk=[{'mode':m} for m in ['connected', 'detached', 'restored']]),
                     dict(rejected_gradient_faults=['invalid'])]
        scalar_gradient = dict(autograd=-2, sweep=[dict(stable=True, centered=-2)]*2, detached_score=3, clipped=3)
        logs = {'six.log': '\n'.join('WAVEFORM_PARITY '+json.dumps(dict(case=n,frames=f)) for n,f in six),
                'mono.log': '\n'.join(mono), 'gradients.log': '\n'.join(map(json.dumps, gradient)),
                'challenge.log': '\n'.join(f'{tag} {case} {{}}' for tag in ['FROZEN_BATCH_ORIGINAL',
                                 'FROZEN_BATCH_SCALAR_BRANCHES'] for case in 'ABCDE')+'\nFROZEN_BATCH_PASS '+json.dumps(challenge),
                'scalar-gradient.log': '::notice title=Waveform gradient::'+json.dumps(scalar_gradient)}
        self.assertEqual(evidence.other_checks(logs)['gradient_diagnostics'][0]['full_gradient_trial'], 'FAIL')
        for name in logs:
            with self.subTest(name=name), self.assertRaises(ValueError):
                evidence.other_checks({**logs, name: ''})

    def test_standalone_release_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cpu = root / "scripts/release_evidence.py"
            cuda = root / "experiments/cuda/check_wheel.py"
            for script in (cpu, cuda):
                script.parent.mkdir(parents=True)
                shutil.copyfile(ROOT / script.relative_to(root), script)
            install = root / "installed"
            module = install / "torch2fmodel/__init__.py"

            def distribution(version):
                info = install / f"torch2fmodel-{version}.dist-info"
                info.mkdir(parents=True, exist_ok=True)
                (info / "METADATA").write_text(f"Name: torch2fmodel\nVersion: {version}\n")
                return Distribution.at(info)

            for version, other in (
                ("0.9.0", "0.9.1"),
                ("0.9.1", "0.9.2"),
                ("0.9.2", "0.9.1"),
                ("0.9.2", "0.9.3"),
                ("0.9.3", "0.9.2"),
                ("0.9.3", "0.9.4"),
                ("0.9.4", "0.9.3"),
            ):
                with self.subTest(version=version, other=other):
                    (root / "pyproject.toml").write_text(f'[project]\nname = "torch2fmodel"\nversion = "{version}"\n')
                    base = f"torch2fmodel-{version}"
                    collector = runpy.run_path(str(cpu))
                    self.assertEqual(collector["BASE"], base)
                    self.assertEqual(collector["WHEEL"], f"{base}-py3-none-any.whl")
                    check = runpy.run_path(str(cuda))["check_installation"]
                    with self.assertRaisesRegex(ValueError, "Wrong installed scorer"):
                        check(distribution(other), module, install)
                    check(distribution(version), module, install)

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
