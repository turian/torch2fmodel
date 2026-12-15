"""Collect the installed reference CPU run into a digest-bound JSON record."""
import argparse
from fractions import Fraction
from email.parser import BytesParser
import hashlib
from importlib.metadata import distribution
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import tomllib
import zipfile


ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
BASE = f"torch2fmodel-{VERSION}"
WHEEL = f"{BASE}-py3-none-any.whl"
LIMITS = {"avg_mod_diff1": 1e-8, "adb": 1e-9, "raw": 4e-8, "clipped": 4e-8}
EXPERIMENTS = ROOT / "experiments"
ORACLE = EXPERIMENTS / "original-mcgill-182/results.jsonl"
MONO = ["identity", "broadband", "delayed-identity", "preroll", "padded-eof", "duplicated-stereo"]
LOGS = ["scalar.jsonl", "batch.log", "mono.log", "challenge.log", "gradients.log", "scalar-gradient.log", "six.log"]


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archives(dist, trusted_manifest):
    manifest = dist / "checksums.sha256"
    require(digest(manifest) == trusted_manifest, "Build manifest SHA-256 mismatch")
    actual = {name: digest(dist / name) for name in (f"{BASE}.tar.gz", WHEEL)}
    require(sorted(manifest.read_text().splitlines()) == sorted(f"{h}  {n}" for n, h in actual.items()),
            "Candidate archives differ from the trusted build manifest")
    return actual


def rows(text, prefix=""):
    return [json.loads(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix + "{")]


def one(records, key):
    matches = [row for row in records if key in row]
    require(len(matches) == 1, f"Expected exactly one {key} record, observed {len(matches)}")
    return matches[0]


def corpus(observations, expected, path):
    require(len(expected) == len(observations) == 182, f"{path}: expected 182 ordered observations")
    maxima = dict.fromkeys(LIMITS, 0.0)
    printed_max = 0.0
    identities = 0
    for ref, obs in zip(expected, observations, strict=True):
        pair = (ref["reference"], ref["test"])
        require(all(obs[k] == ref[k] for k in ("reference", "test", "target", "pcm_sha256")),
                f"{path} {pair}: changed order, target or PCM digest")
        for key, limit in LIMITS.items():
            value = obs["score" if path == "scalar" and key == "clipped" else key]
            err = abs(value - ref[key])
            require(math.isfinite(err) and err <= limit, f"{path} {pair} {key}: {err} exceeds {limit}")
            maxima[key] = max(err, maxima[key])
        require((obs['raw'] < 0, obs['raw'] > 100) == (ref['raw'] < 0, ref['raw'] > 100),
                f"{path} {pair}: clipping decision differs")
        identity = pair[0] == pair[1]
        clipped = obs['score' if path == 'scalar' else 'clipped']
        delta = abs(Fraction(clipped) - Fraction(ref['target']))
        require(clipped == 100 if identity else delta <= Fraction(1, 2000), f"{path} {pair}: published score")
        printed_max = max(printed_max, abs(clipped - float(ref['target'])))
        identities += identity
    refs = len({row['reference'] for row in expected})
    require((refs, identities) == (14, 14), f"{path}: wrong reference or identity count")
    return dict(pairs=182, references=refs, identities=identities, interior=182-identities,
                max_abs_original=maxima, max_abs_published=printed_max)


def corpus_records(logs, commit):
    require(digest(ORACLE) == ORACLE.with_suffix('.sha256').read_text().strip(), 'Pinned McGill receipt changed')
    profile, *expected = rows(ORACLE.read_text())
    scalar = rows(logs['scalar.jsonl'])
    header, *observations, summary = scalar
    require((header['revision'], header['threads'], header['torch']) == (commit, 1, '2.13.0+cpu'),
            'Scalar result comes from another revision or runtime')
    source = profile['profile']
    require((header['corpus_sha256'], header['csv_sha256']) == (source['sassec_sha256'], source['csv_sha256']),
            'Scalar source identities differ from pinned McGill corpus')
    scalar_result = corpus(observations, expected, 'scalar')
    require(summary['historical_regression'] == 'passed' and summary['wrong_identity_rejected'] is True and
            summary['max_absolute_error'] == scalar_result['max_abs_published'], 'Scalar summary differs from rows')
    batch = rows(logs['batch.log'])
    batch_result = corpus([r['batch_observation'] for r in batch if 'batch_observation' in r], expected, 'batch')
    summary = one(batch, 'original_max_abs')
    require((summary['pairs'], summary['references'], summary['identities'], summary['device'], summary['corpus_sha256'])
            == (182, 14, 14, 'cpu', header['corpus_sha256']) and
            summary['original_max_abs'] == batch_result['max_abs_original'], 'Batch summary differs from rows')
    trace = one(batch, 'native_traces')
    require((trace['native_traces'], trace['retained_rows'], trace['device']) == (6, 2748, 'cpu'), 'Batch trace coverage')
    matrix = [r for r in batch if 'order' in r]
    # Record distinct exercised layouts, including rows repeated in the same batch.
    layout = [(tuple(r['order']), r['chunk'], r['strided']) for r in matrix]
    require(len(set(layout)) == len(layout) == 11 and all(r['device'] == 'cpu' for r in matrix),
            'Missing or duplicated batch order/chunk comparison')
    isolation = one(batch, 'cross_item_nonzero')
    require(isolation['cross_item_nonzero'] == 0, 'Cross-item gradient leakage')
    return scalar_result, {**batch_result, 'order_chunk_matrix': matrix}, source


def fixed_sweep(record, steps, flag):
    stable = [step for step in record[steps] if step[flag]]
    slope = record['autograd']
    require(math.isfinite(slope) and slope != 0 and len(stable) >= 2 and
            all(math.isclose(step['centered'], slope, abs_tol=1e-8, rel_tol=2e-4) for step in stable),
            'Invalid fixed-branch derivative evidence')


def other_checks(logs):
    six = rows(logs['six.log'], 'WAVEFORM_PARITY ')
    manifest = json.loads((EXPERIMENTS / 'mcgill-reference/mcgill-frame-trace.json').read_bytes())
    expected = [(r['test'], len(r['stored_frames'])) for r in manifest['anchors']]
    require([(r['case'], r['frames']) for r in six] == [('synthetic-early-distortion-float-counts', 63), *expected]
            and not any('first_mismatch' in r for r in six), 'Incomplete six-pair waveform comparison')
    mono = {}
    mono_lines = [l for l in logs['mono.log'].splitlines() if l.startswith('MONO_CASE ')]
    require([l.split(' ', 2)[1] for l in mono_lines] == MONO and
            'MONO_PASS 6 pairs; restored preroll and final-frame controls' in logs['mono.log'].splitlines(),
            'Incomplete genuine mono and duplicated-stereo controls')
    for line in mono_lines:
        _, case, data = line.split(' ', 2)
        record = json.loads(data)
        require(record['channels'] == (2 if case == 'duplicated-stereo' else 1), f'{case}: wrong channel count')
        for path in ('scalar', 'batch'):
            for native, observed, tol in zip(record['native'], record[path], LIMITS.values(), strict=True):
                require(math.isclose(native, observed, rel_tol=0, abs_tol=tol), f'{case}: {path} mono comparison')
        mono[case] = {k: record[k] for k in ('native', 'scalar', 'batch', 'channels', 'retained')}
    for marker in ('FROZEN_BATCH_ORIGINAL', 'FROZEN_BATCH_SCALAR_BRANCHES'):
        cases = [line.split(' ', 2)[1] for line in logs['challenge.log'].splitlines() if line.startswith(marker+' ')]
        require(cases == list('ABCDE'), f'Missing or reordered {marker} outputs')
    challenge = one(rows(logs['challenge.log'], 'FROZEN_BATCH_PASS '), 'cases')
    require(challenge['device'] == 'cpu' and challenge['cases'] == list('ABCDE') and
            challenge['chunk_frames'] == 16 and challenge['processed_frames'] == [184]*5 and
            challenge['retained_frames'] == [173, 173, 173, 173, 71] and challenge['retained_total'] == 763,
            'Incomplete A–E frozen batch comparison')
    gradients = rows(logs['gradients.log'])
    vectors = [r for r in gradients if 'full_gradient_trial' in r]
    require([(r['fixture'], r['active'], r['device']) for r in vectors] ==
            [('sustained', 0, 'cpu'), ('asymmetric', 0, 'cpu'), ('asymmetric', 1, 'cpu')], 'Missing gradient vectors')
    for r in vectors:
        require(r['full_gradient_trial'] == ('FAIL' if r['gradients']['raw']['failed'] else 'PASS') and
                (r['fixture'] == 'sustained' or r['full_gradient_trial'] == 'PASS'), 'Inconsistent vector verdict')
    fixed = one(gradients, 'bilateral_steps')
    fixed_sweep(fixed, 'bilateral_steps', 'fixed')
    scalar_grad = one(rows(logs['scalar-gradient.log'], '::notice title=Waveform gradient::'), 'autograd')
    fixed_sweep(scalar_grad, 'sweep', 'stable')
    require(scalar_grad['clipped'] == scalar_grad['detached_score'], 'Scalar graph cut changed the forward score')
    restored = one(gradients, 'cross_chunk')['cross_chunk']
    require([r['mode'] for r in restored] == ['connected', 'detached', 'restored'], 'Missing carried-state control')
    one(gradients, 'rejected_gradient_faults')
    return dict(six_pairs=dict(pairs=6, retained=sum(n for _, n in expected), synthetic=six[0]['frames']),
                mono=mono, frozen_challenge=challenge, scalar_gradient=scalar_grad, gradient_diagnostics=gradients)


def environment(wheel):
    import torch
    dist = distribution('torch2fmodel')
    require(dist.version == VERSION and torch.__version__ == '2.13.0+cpu' and platform.python_version() == '3.12.12',
            'Requires installed reference CPU environment')
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith('torch2fmodel/') and name.endswith('.py'):
                require(dist.locate_file(name).read_bytes() == archive.read(name), f'Installed module differs: {name}')
        metadata = BytesParser().parsebytes(archive.read(f'{BASE}.dist-info/METADATA'))
        require(metadata.get_all("Name") == ["torch2fmodel"] and metadata.get_all("Version") == [VERSION],
                "Wheel metadata differs from the reviewed project")
    return dict(python=platform.python_version(), torch=torch.__version__, platform=platform.platform(),
                architecture=platform.machine(), threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_environment={k: os.environ.get(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS')},
                torch_build=torch.__config__.show(), private_rehearsal='Private :: Do Not Upload' in metadata.get_all('Classifier', []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('results','dist','output'):
        parser.add_argument('--'+arg, type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--commit', required=True)
    args = parser.parse_args()
    revision = subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip()
    require(args.commit == revision, 'Receipt source differs from candidate commit')
    artifacts = archives(args.dist, args.manifest_sha256)
    paths = {n: args.results/n for n in LOGS}
    logs = {n: p.read_text() for n, p in paths.items()}
    scalar, batch, profile = corpus_records(logs, revision)
    record = dict(schema=1, version=VERSION, commit=revision, artifacts=artifacts, build_manifest_sha256=args.manifest_sha256,
                  environment=environment(args.dist / WHEEL), observed_sha256={n: digest(p) for n,p in paths.items()},
                  oracle=dict(sha256=digest(ORACLE), profile=profile),
                  reference_cpu=dict(status='passed', absolute_budgets=LIMITS, scalar=scalar, batch=batch, **other_checks(logs)),
                  candidate_cuda=dict(status='unmeasured', scope='CPU qualification job'),
                  known_gradient_exception=dict(status='mismatch', commit='0f779b4fb6cd460d84bda3eb82fbfbb87956e2fa',
                      torch='2.13.0+cu126', device='NVIDIA A100-SXM4-40GB', fixture='sustained',
                      failed=59804, total=131072, raw_max_abs=2.1523105738757883e-6,
                      source='https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172'))
    encoded = json.dumps(record, indent=2, allow_nan=False) + '\n'
    with args.output.open('x') as out:
        out.write(encoded)
    print('Reference CPU evidence SHA-256', digest(args.output))


if __name__ == '__main__':
    main()
