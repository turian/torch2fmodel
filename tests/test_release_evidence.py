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
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('release_evidence', ROOT / 'scripts/release_evidence.py')
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


# Trimmed 0.9.4 CPU records from the wheel job and its archived scalar-gradient receipt.
# https://github.com/turian/torch2fmodel/actions/runs/50313467236/job/155197687268
# https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/evidence.json
# We replay the mono and six-pair observations from the later qualification.
# https://github.com/turian/torch2fmodel/actions/runs/50524438135/job/155897220072
def records(prefix):
    lines = Path(__file__).with_name("release_cpu_records.txt").read_text().splitlines()
    return "\n".join(line for line in lines if line.startswith(prefix))


def experiments():
    gradients = evidence.rows(records('{"fixture"'))
    # Historical summaries omitted the absolute peaks and worst isclose operands.
    # Supply consistent synthetic coordinates here. CI exercises real probe outputs.
    for row in gradients:
        for metric in row.get('gradients', {}).values():
            metric.update(peak_scalar=0.001, peak_batch=0.001, worst=[0., 0.])
    gradients[1]['rejected_gradient_faults'] = ['nan', 'infinity', 'over_budget']
    return {'six.log': records('WAVEFORM_PARITY '), 'mono.log': records('MONO_'),
            'gradients.log': '\n'.join(map(json.dumps, gradients)),
            'scalar-gradient.log': records('::notice'), 'challenge.log': records('FROZEN_BATCH_')}


class ReleaseEvidence(unittest.TestCase):
    def setUp(self):
        self.profile, *self.native = evidence.rows(evidence.ORACLE.read_text())
        path = ROOT / 'experiments/six-pairs/results/sassec-native-torch.jsonl'
        self.header, *self.observed, self.summary = evidence.rows(path.read_text())

    def test_exact_clipping_boundaries(self):
        import math
        import torch
        from torch2fmodel.functional import _clipping_status

        region = runpy.run_path(str(ROOT / "experiments/six-pairs/clipping.py"))["clip_branch"]
        values = [-1e-12, 0., 1e-12, math.nextafter(100., 0.), 100., math.nextafter(100., 101.)]
        self.assertEqual([region(v) for v in values],
                         ["low", "at_zero", "interior", "interior", "at_hundred", "high"])
        self.assertEqual(_clipping_status(torch.tensor(values, dtype=torch.float64)).tolist(),
                         [-2, -1, 0, 0, 1, 2])
        for before, after in ((0., -1e-12), (0., 1e-12), (100., values[3]), (100., values[5])):
            with self.subTest(before=before, after=after):
                self.native[0]["raw"] = before
                self.observed[0]["raw"] = after
                with self.assertRaisesRegex(ValueError, "clipping decision"):
                    evidence.corpus(self.observed, self.native, "scalar")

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
        batch.append(dict(native_traces=6, retained_rows=2748, device='cpu'))
        batch.extend(evidence.rows(records('{"device"')))
        logs = {'scalar.jsonl': encode([self.header,*self.observed,self.summary]), 'batch.log': encode([*batch,summary])}
        self.assertEqual(evidence.corpus_records(logs, self.header['revision'])[1]['pairs'], 182)
        summary['original_max_abs']['raw'] += 1e-16
        logs['batch.log'] = encode([*batch,summary])
        with self.assertRaisesRegex(ValueError, 'Batch summary differs'):
            evidence.corpus_records(logs, self.header['revision'])
        with self.assertRaisesRegex(ValueError, 'another revision'):
            evidence.corpus_records(logs, '0'*40)

    def test_layout_and_isolation_mutations(self):
        matrix = evidence.rows(records('{"device"'))
        self.assertEqual(len(evidence.layouts(matrix)), 11)
        for field, wrong in (('order', ['other']), ('strided', 0), ('device', 'cuda'),
                             ('samples', 65535), ('processed', [64, 55]), ('chunk', 1)):
            bad = copy.deepcopy(matrix)
            bad[0][field] = wrong
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.layouts(bad)
        for bad in (matrix[:-2]+matrix[-1:], matrix[:1]+matrix, [matrix[1], matrix[0], *matrix[2:]]):
            with self.assertRaises(ValueError):
                evidence.layouts(bad)
        for field, wrong in (('cross_item_nonzero', 1), ('directional_derivatives', [1, 1]),
                             ('retained', [[1, 64], [30, 54], [0, 1]])):
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.layouts([*matrix[:-1], {**matrix[-1], field: wrong}])

    def test_experiment_records(self):
        logs = experiments()
        self.assertEqual(evidence.other_checks(logs)['frozen_observations']['E']['frames'], 71)
        for name in logs:
            with self.subTest(name=name), self.assertRaises(ValueError):
                evidence.other_checks({**logs, name: ''})
        for data in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e999}'):
            with self.assertRaises(ValueError):
                evidence.decode_record(data)

    def test_named_gradient_budgets(self):
        sustained = evidence.rows(experiments()['gradients.log'])[0]
        limits = {key: evidence.LIMITS[key] for key in ('adb', 'clipped', 'avg_mod_diff1', 'raw')}
        with patch.object(evidence, 'LIMITS', limits):
            for field, tolerance in [('AvgModDiff1B', 1e-8), ('ADBB', 1e-9), ('raw', 4e-8)]:
                with self.subTest(field=field):
                    row = copy.deepcopy(sustained)
                    row['scalar'][field] += 0.8 * tolerance
                    evidence.vector(row, 'sustained', 0)
                    row['scalar'][field] += 0.4 * tolerance
                    with self.assertRaises(ValueError):
                        evidence.vector(row, 'sustained', 0)

    def test_mono_and_six_pair_controls(self):
        for check, prefix in [(evidence.mono_checks, 'MONO_'), (evidence.six_checks, 'WAVEFORM_PARITY ')]:
            text = records(prefix)
            check(text)
            lines = text.splitlines()
            for bad in (lines[:-1], lines[1:], lines[:1]+lines, [lines[1], lines[0], *lines[2:]]):
                with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                    check('\n'.join(bad))

    def test_mono_fields(self):
        lines = records('MONO_').splitlines()
        for index, line in enumerate(lines[:-1]):
            marker, case, data = line.split(' ', 2)
            row = json.loads(data)
            def reject(**change):
                bad = lines.copy()
                bad[index] = f'{marker} {case} ' + json.dumps({**row, **change})
                with self.subTest(case=case, change=change), self.assertRaises(ValueError):
                    evidence.mono_checks('\n'.join(bad))
            reject(channels=True)
            reject(retained=row['retained'] + 1)
            for path in ('native', 'scalar', 'batch'):
                reject(**{path: row[path][:-1]})
                for i, budget in enumerate((1e-8, 1e-9, 4e-8, 4e-8)):
                    changed = row[path].copy()
                    changed[i] += 2 * budget
                    reject(**{path: changed})
                # Still within tolerance, but no longer exactly clipped.
                reject(**{path: [*row[path][:-1], row[path][-1] - 1e-10]})

    def test_six_trace_fields(self):
        lines = records('WAVEFORM_PARITY ').splitlines()
        for index in (0, 1, 6):  # synthetic, real, real identity
            row = json.loads(lines[index].removeprefix('WAVEFORM_PARITY '))
            def reject(**change):
                bad = lines.copy()
                bad[index] = 'WAVEFORM_PARITY ' + json.dumps({**row, **change})
                with self.subTest(case=row['case'], change=change), self.assertRaises(ValueError):
                    evidence.six_checks('\n'.join(bad))
            reject(first_mismatch='branch')
            reject(case='other')
            reject(frames=float(row['frames']))
            reject(frames=row['frames'] - 1)
            for field, budget in [('modulation', 1e-8), ('adb', 1e-9), ('raw', 4e-8), ('clipped', 4e-8)]:
                reject(**{'native_'+field: row['native_'+field] + budget/2})
                reject(**{'torch_'+field: row['torch_'+field] + budget*2})
            reject(torch_clipped=row['torch_clipped'] - 1e-10)
            errors = row['max_abs_precursor_errors']
            for key in errors:
                reject(max_abs_precursor_errors={**errors, key: 1.0})
            reject(max_abs_precursor_errors={})
            reject(max_abs_precursor_errors={**errors, 'pc': -1e-12})

    def test_frozen_cases(self):
        lines = experiments()['challenge.log'].splitlines()
        def reject(index, replacement):
            bad = lines.copy()
            bad[index] = replacement
            with self.subTest(line=replacement), self.assertRaises(ValueError):
                evidence.frozen_checks('\n'.join(bad))

        for index in (0, 1):
            reject(index, lines[index].split('{')[0] + '{}')
            reject(index, lines[index+2])
        original = json.loads(lines[0].split(' ', 2)[2])
        for group, fields in original.items():
            for key in fields:
                bad = copy.deepcopy(original)
                bad[group][key] += 1
                reject(0, 'FROZEN_BATCH_ORIGINAL A '+json.dumps(bad))
        reject(1, lines[1].replace('173', '71'))
        reject(1, lines[1].replace('signed_dB', 'other'))
        for old in ('196608', '184', '173', '763', '16', 'cpu'):
            reject(-1, lines[-1].replace(old, '0'))

    def test_gradient_controls(self):
        logs = experiments()
        rows = evidence.rows(logs['gradients.log'])
        scalar = evidence.rows(logs['scalar-gradient.log'], '::notice title=Waveform gradient::')[0]
        evidence.gradient_checks(rows, scalar)

        def reject(path, value):
            modified = copy.deepcopy([*rows, scalar])
            obj = modified
            for key in path[:-1]:
                obj = obj[key]
            obj[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                evidence.gradient_checks(modified[:-1], modified[-1])

        for index in (0, 4, 5):
            for key, value in [('fixture', 'fake'), ('active', True), ('device', 'cuda'),
                               ('full_gradient_trial', 'FAIL')]:
                reject([index, key], value)
            for field in ('AvgModDiff1B', 'ADBB', 'raw'):
                for mode in ('scalar', 'batch'):
                    reject([index, mode, field], 0)
                for key, value in [('failed', 1), ('failed', -1), ('max_abs', 1), ('scalar', 1),
                                   ('batch', 1), ('index', [1, 65536]), ('index', [2, 0]),
                                   ('peak_scalar', 0), ('peak_batch', -1), ('worst', [0, 1])]:
                    reject([index, 'gradients', field, key], value)
        reject([4, 'branch_changes'], {'signed dB': {}})
        reject([0, 'branch_changes'], {'unexpected': {}})
        reject([1, 'signed_prefix_derivatives', 0], 2)
        for index in range(3):
            reject([1, 'rejected_gradient_faults', index], 'invalid')
        for key, value in [('count', -1), ('strict_rule_changes', 1), ('max_level_ulps', 5), ('first', [{}])]:
            reject([1, 'sustained_db_ties', key], value)
        for index, steps, flag in [(2, 'bilateral_steps', 'fixed'), (6, 'sweep', 'stable')]:
            reject([index, 'autograd'], 0)
            reject([index, steps, 2], (rows[2] if index == 2 else scalar)[steps][1])
            reject([index, steps, 0, 'centered'], 0)
            reject([index, steps, 0, 'changes', 'minus'], {})
            reject([index, steps, 1, 'centered'], 0)
            reject([index, steps, 1, flag], False)
            reject([index, steps, 1, 'changes', 'plus'], {'hidden': 1})
        for field in ('raw', 'clipped', 'detected', 'detached_score'):
            reject([6, field], 0)
        for field in ('test_left_band', 'chunk_frames', 'absolute_frame'):
            reject([3, field], 2)
        for index in range(3):
            for field, value in [('slope', 1), ('mode', 'invalid'), ('neighbor_nonzero', 1), ('band', 1)]:
                reject([3, 'cross_chunk', index, field], value)
            reject([3, 'cross_chunk', index, 'scores', 0, 0], 0)

    def test_no_sustained_difference_is_accepted(self):
        original = evidence.rows(experiments()['gradients.log'])[0]
        original['branch_changes'] = {'modulation difference':
                                      dict(first=[0, 0, 0], count=1, baseline=0., other=1e-16)}
        evidence.vector(original, 'sustained', 0)
        for keys, delta, message in ((['raw'], 1e-6, 'gradient changed'),
                                     (['AvgModDiff1B'], 1e-6, 'gradient changed'),
                                     (['AvgModDiff1B', 'raw'], 1e-6, 'gradient changed'),
                                     (['ADBB'], 1e-6, 'ADBB failure'),
                                     (['AvgModDiff1B'], 5e-6, 'ceiling'), (['raw'], 5e-6, 'ceiling')):
            sustained = copy.deepcopy(original)
            for key in keys:
                sustained['gradients'][key].update(scalar=0., batch=delta, max_abs=delta, worst=[0., delta], failed=3)
            sustained['full_gradient_trial'] = 'FAIL' if 'raw' in keys else 'PASS'
            # A changed sign excuses nothing, and a difference without one is refused too.
            for changes in (original['branch_changes'], {}):
                sustained['branch_changes'] = changes
                with self.subTest(keys=keys, delta=delta, changes=changes), self.assertRaisesRegex(ValueError, message):
                    evidence.vector(sustained, 'sustained', 0)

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
                ("0.9.4", "0.9.5"),
                ("0.9.5", "0.9.4"),
                ("0.9.5", "0.9.6"),
                ("0.9.6", "0.9.5"),
                ("0.9.6", "0.9.7"),
                ("0.9.7", "0.9.6"),
                ("0.9.7", "0.9.8"),
                ("0.9.8", "0.9.7"),
                ("0.9.8", "0.9.9"),
                ("0.9.9", "0.9.8"),
                ("0.9.9", "0.9.10"),
                ("0.9.10", "0.9.9"),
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
