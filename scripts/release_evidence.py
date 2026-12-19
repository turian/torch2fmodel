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
import struct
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


def decode_record(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'Duplicate JSON key')
        return result

    def finite(value):
        return number(float(value))

    record = json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    require(type(record) is dict, 'Expected JSON record')
    return record


def rows(text, prefix=""):
    return [decode_record(line[len(prefix):]) for line in text.splitlines() if line.startswith(prefix + "{")]


def one(records, key):
    matches = [row for row in records if key in row]
    require(len(matches) == 1, f"Expected exactly one {key} record, observed {len(matches)}")
    return matches[0]


def clip_region(raw):
    # Independently distinguish the two exact boundaries, both plateaus and the interior.
    number(raw)
    return raw < 0, raw == 0, raw == 100, raw > 100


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
        require(clip_region(obs['raw']) == clip_region(ref['raw']),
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
    matrix = layouts(batch)
    return scalar_result, {**batch_result, 'order_chunk_matrix': matrix}, source


# Independent expectations for the installed CPU experiments. These are the inputs
# and acceptance criteria, not imports from the scorer or its probes.
SLOPE = -2.804049439
FORWARD = {
    'sustained': dict(AvgModDiff1B=3.714800321448587e-5, ADBB=2.2581646474889836, raw=57.23275430556345),
    'asymmetric': dict(AvgModDiff1B=4.751776003475112, ADBB=2.5307342087771896, raw=45.8116733874772),
}
COMPONENTS = {'AvgModDiff1B': 'avg_mod_diff1', 'ADBB': 'adb', 'raw': 'raw'}
MONO_FIELDS = ('avg_mod_diff1', 'adb', 'raw', 'clipped')
CAPS = {'AvgModDiff1B': 4.80e-6, 'raw': 4.31e-6}
COLUMNS = ('mt_left', 'mt_right', 'wt_left', 'wt_right', 'pc', 'qc')


def exact(actual, expected, message):
    # Python's == alone silently accepts JSON true for 1 and false for 0.
    require(json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True), message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), f'Expected finite number, got {value!r}')
    return value


def integer(value, low, high):
    require(type(value) is int and low <= value <= high, f'Expected integer in [{low}, {high}], got {value!r}')
    return value


def close(observed, expected, absolute=1e-8, relative=2e-4):
    require(math.isclose(number(observed), expected, abs_tol=absolute, rel_tol=relative),
            f'Expected {expected}, got {observed}')


def layouts(batch):
    names = ('sustained', 'late-identity', 'silent-reference')
    lengths = (64, 54, 0)
    schedule = (
        ('01', 16, False), ('0', 16, False), ('012', 16, False),
        ('210', 16, False), ('101', 16, False), ('012', 16, True),
        ('0', 1, False), ('0', 7, False), ('0', 65, False),
        ('012', 8, False), ('210', 5, False),
    )
    expected = [dict(device='cpu', order=[names[int(i)] for i in order], samples=65536,
                     chunk=chunk, strided=strided, processed=[lengths[int(i)] for i in order])
                for order, chunk, strided in schedule]
    matrix = [r for r in batch if 'order' in r]
    exact(matrix, expected, 'Wrong batch order, chunk, stride or frame counts')
    isolation = one(batch, 'cross_item_nonzero')
    slopes = isolation['directional_derivatives']
    require(len(slopes) == 2, 'Missing isolation direction')
    for value in slopes:
        close(value, SLOPE)
    exact(isolation, dict(device='cpu', retained=[[1, 64], [30, 54], [0, 0]],
                          directional_derivatives=slopes, cross_item_nonzero=0), 'Invalid cross-item control')
    return matrix


def fixed_sweep(record, steps, flag):
    values = record[steps]
    exact([step['h'] for step in values], [1e-4, 1e-5, 1e-6], 'Wrong finite-difference steps')
    slope = record['autograd']
    close(slope, SLOPE)
    stable = 0
    for step in values:
        sides = step['changes']
        require(set(sides) == {'minus', 'plus'} and all(type(x) is dict for x in sides.values()),
                'Expected bilateral branch fingerprints')
        # The largest perturbation crosses the known truncation boundary.
        expected = {'minus': {}, 'plus': {}}
        if step['h'] == 1e-4:
            operands = dict(base=-11, side=-10) if flag == 'stable' else dict(baseline=-11.0, other=-10.0)
            expected['minus']['truncated dB'] = dict(count=1, first=[1, 0, 66], **operands)
            close(step['centered'], -107.93076951522096)
        exact(sides, expected, 'Unexpected finite-difference branch changes')
        fixed = not any(sides.values())
        require(step[flag] is fixed, 'Branch-stability flag disagrees with fingerprints')
        if fixed:
            stable += 1
            close(step['centered'], slope)
    require(stable >= 2, 'Expected two distinct fixed-branch steps')


def component(metric, samples):
    failed = integer(metric['failed'], 0, 2 * samples)
    channel, sample = metric['index']
    integer(channel, 0, 1)
    integer(sample, 0, samples-1)
    a, b = number(metric['scalar']), number(metric['batch'])
    error = number(metric['max_abs'])
    require(error == abs(a-b), 'Maximum absolute error disagrees with its operands')
    x, y = map(number, metric['worst'])
    # torch.isclose(actual, expected) puts the relative tolerance on expected.
    maximum_excess = abs(x-y) - (1e-10 + 1e-6 * abs(x))
    require(abs(x-y) <= error and maximum_excess >= error - (1e-10 + 1e-6 * abs(a))
            and (maximum_excess > 0) == (failed > 0), 'Inconsistent gradient error or failure count')
    peaks = (number(metric['peak_scalar']), number(metric['peak_batch']))
    require(peaks[0] >= max(abs(a), abs(x)) and peaks[1] >= max(abs(b), abs(y))
            and abs(peaks[0]-peaks[1]) <= error, 'Invalid gradient peaks')
    return min(peaks)


def vector(record, fixture, active):
    exact([record[k] for k in ('fixture', 'active', 'device')], [fixture, active, 'cpu'],
          'Wrong gradient fixture, active row or device')
    scalar, batch, metrics = (record[k] for k in ('scalar', 'batch', 'gradients'))
    require(set(scalar) == set(batch) == set(metrics) == set(COMPONENTS), 'Gradient field inventory')
    for key, field in COMPONENTS.items():
        target, tol = FORWARD[fixture][key], LIMITS[field]
        close(scalar[key], target, tol, 0)
        close(batch[key], target, tol, 0)
        close(batch[key], scalar[key], tol, 0)
        peak = component(metrics[key], 32768 if fixture == 'asymmetric' else 65536)
        if fixture == 'asymmetric':
            require(peak > 1e-10 and not metrics[key]['failed'], f'Invalid asymmetric {key} gradient')
        elif key in CAPS:
            require(metrics[key]['max_abs'] <= CAPS[key], f'Sustained {key} ceiling')
    failed = metrics['raw']['failed']
    require(record['full_gradient_trial'] == ('FAIL' if failed else 'PASS'), 'Inconsistent vector verdict')
    changes = record['branch_changes']
    require(type(changes) is dict and not metrics['ADBB']['failed'], 'Unexpected ADBB failure or branch format')
    if fixture == 'asymmetric':
        require(not changes, 'Asymmetric branch mismatch')
        return
    # Preserve an explained sustained tie as a full-vector FAIL, never relabel it PASS.
    allowed = {'modulation difference': [64, 2, 109], 'envelope change': [64, 2, 2, 109],
               'signed dB': [63, 2, 109]}
    require(changes.keys() <= allowed.keys(), 'Unexpected sustained branch mismatch')
    for name, change in changes.items():
        integer(change['count'], 1, math.prod(allowed[name]))
        for pos, size in zip(change['first'], allowed[name], strict=True):
            integer(pos, 0, size-1)
        a, b = number(change['baseline']), number(change['other'])
        require((a > 0) != (b > 0) or (name != 'signed dB' and (a < 0) != (b < 0)),
                'Branch witness did not change decision')
    if failed:
        require(metrics['AvgModDiff1B']['failed'] and changes.keys() & {'modulation difference', 'envelope change'},
                'Unexplained sustained raw-gradient difference')


def cross_chunk(record):
    exact([record[k] for k in ('fixture', 'device', 'chunk_frames', 'absolute_frame', 'test_left_band')],
          ['sustained', 'cpu', 1, 1, 63], 'Wrong carried-state fixture')
    rows = record['cross_chunk']
    exact([r['mode'] for r in rows], ['connected', 'detached', 'restored'], 'Wrong carried-state modes')
    first = rows[0]
    close(first['slope'], 46338071.166, 0, 1e-6)
    close(first['band'], 25207463.72034062, 0, 1e-6)
    for field, scores, target in zip(('raw', 'clipped'), first['scores'], (118.53089282462454, 100.), strict=True):
        active, other = scores
        close(active, FORWARD['sustained']['raw'], LIMITS[field], 0)
        close(other, target, LIMITS[field], 0)
    for r in rows:
        exact([r['scores'], r['band'], r['neighbor_nonzero']], [first['scores'], first['band'], 0],
              'Carried-state forward value or neighbor changed')
    require(number(rows[1]['slope']) == 0 and number(rows[2]['slope']) == first['slope'],
            'Expected a zero detached slope and exact restoration')


def gradient_checks(gradients, scalar):
    require(len(gradients) == 6, 'Wrong gradient record count')
    for key in ('rejected_gradient_faults', 'bilateral_steps', 'cross_chunk'):
        one(gradients, key)
    require(sum('full_gradient_trial' in row for row in gradients) == 3, 'Wrong vector record count')
    sustained, controls, fixed, carried, normal, reversed_order = gradients
    vector(sustained, 'sustained', 0)
    vector(normal, 'asymmetric', 0)
    vector(reversed_order, 'asymmetric', 1)
    require(controls['fixture'] == fixed['fixture'] == 'sustained' and fixed['device'] == 'cpu',
            'Wrong gradient control fixture')
    exact(controls['rejected_gradient_faults'], ['nan', 'infinity', 'over_budget'], 'Missing injected gradient fault')
    ties = controls['sustained_db_ties']
    count = integer(ties['count'], 0, 63*2*109)
    changed = sustained['branch_changes'].get('signed dB', {}).get('count', 0)
    require(integer(ties['strict_rule_changes'], 0, count) == changed
            and 0 <= number(ties['max_level_ulps']) <= (4 if count else 0)
            and len(ties['first']) == min(count, 5), 'Invalid sustained dB tie coverage')
    for witness in ties['first']:
        frame, lane, band = witness['index']
        integer(frame, 0, 62)
        integer(lane, 0, 1)
        integer(band, 0, 108)
        a, b = number(witness['scalar']), number(witness['batch'])
        require((a > 0) != (b > 0) or (a < 0) != (b < 0), 'Expected changing dB sign')
    fixed_sweep(fixed, 'bilateral_steps', 'fixed')
    fixed_sweep(scalar, 'sweep', 'stable')
    left, right = controls['signed_prefix_derivatives']
    close(left, SLOPE)
    close(right, SLOPE)
    close(left, scalar['autograd'])
    require(right == fixed['autograd'], 'Wrong batch prefix derivative')
    close(scalar['clipped'], FORWARD['sustained']['raw'], LIMITS['clipped'], 0)
    require(number(scalar['raw']) == scalar['clipped'] == number(scalar['detached_score'])
            and integer(scalar['detected'], 0, 63) == 5, 'Scalar fixture or graph cut changed')
    cross_chunk(carried)


def decode_word(word):
    return struct.unpack('>d', bytes.fromhex(word))[0]


def precursor_errors(case, errors, columns):
    # Maxima do not identify a frame. Bound each by the largest possible
    # allowance in the pinned column. The live probe checks every frame.
    require(set(errors) == set(COLUMNS), f'{case}: wrong precursor fields')
    for key, values, atol in zip(COLUMNS, columns, (1e-9, 1e-9, 1e-10, 1e-10, 1e-10, 1e-9), strict=True):
        limit = atol if key == 'pc' else atol + atol * max(map(abs, values))
        require(0 <= number(errors[key]) <= limit, f'{case}: excessive {key} error')


def frozen_checks(text):
    folder = EXPERIMENTS / 'mcgill-reference/frozen-challenge'
    expected = json.loads((folder / 'runs.json').read_bytes())['cases']
    observations = {}
    summary = dict(device='cpu', cases=list('ABCDE'), processed_frames=[184]*5, chunk_frames=16,
                   retained_frames=[173]*4+[71], retained_total=763, physical_samples=196608)
    outputs = [line.split(' ', 2) for line in text.splitlines()
               if line.startswith(('FROZEN_BATCH_ORIGINAL ', 'FROZEN_BATCH_SCALAR_BRANCHES '))]
    exact([row[:2] for row in outputs], [[marker, case] for case in 'ABCDE'
          for marker in ('FROZEN_BATCH_ORIGINAL', 'FROZEN_BATCH_SCALAR_BRANCHES')], 'Wrong frozen records')
    for i, case in enumerate('ABCDE'):
        original = decode_record(outputs[2*i][2])
        branches = decode_record(outputs[2*i+1][2])
        exact(branches, dict(frames=summary['retained_frames'][i], fields=[
            'level_branch', 'probability_winners', 'signed_dB', 'step_winners', 'truncated_dB']),
            f'{case}: wrong frozen branch evidence')
        require(set(original) == {'scalars', 'max_abs_original_precursor_errors'}, f'{case}: frozen fields')
        scalars = original['scalars']
        require(set(scalars) == set(LIMITS), f'{case}: frozen scalar inventory')
        for name, tol in LIMITS.items():
            close(scalars[name], expected[case]['features_and_score'][name], tol, 0)
        require(0 < scalars['raw'] == scalars['clipped'] < 100, f'{case}: expected interior score')
        frames = [line.split()[1:] for line in (folder / f'{case}.tsv').read_text().splitlines()]
        precursor_errors(case, original['max_abs_original_precursor_errors'],
                         (map(decode_word, words) for words in zip(*frames, strict=True)))
        observations[case] = {**original, **branches}
    exact(rows(text, 'FROZEN_BATCH_PASS '), [summary], 'Incomplete A–E frozen batch comparison')
    return summary, observations


def experiment_checks(logs):
    challenge, observations = frozen_checks(logs['challenge.log'])
    gradients = rows(logs['gradients.log'])
    scalar_rows = rows(logs['scalar-gradient.log'], '::notice title=Waveform gradient::')
    require(len(scalar_rows) == 1, 'Expected one scalar gradient record')
    scalar_grad = scalar_rows[0]
    gradient_checks(gradients, scalar_grad)
    return dict(frozen_challenge=challenge, frozen_observations=observations,
                scalar_gradient=scalar_grad, gradient_diagnostics=gradients)


def six_checks(text):
    six = [decode_record(line.removeprefix('WAVEFORM_PARITY ')) for line in text.splitlines()
           if line.startswith('WAVEFORM_PARITY ')]
    manifest = json.loads((EXPERIMENTS / 'mcgill-reference/mcgill-frame-trace.json').read_bytes())
    expected = [(r['test'], len(r['stored_frames'])) for r in manifest['anchors']]
    exact([(r['case'], r['frames']) for r in six], [('synthetic-early-distortion-float-counts', 63), *expected],
          'Incomplete six-pair waveform comparison')
    require(not any('first_mismatch' in r for r in six), 'Reported waveform mismatch')
    folder = EXPERIMENTS / 'first-slice/results'
    trace = json.loads((folder / 'mcgill-trace-49228900211.json').read_bytes())
    synthetic = trace['sustained']['historical']
    native = {}
    for line in (folder / 'sassec-reducer-inputs.tsv').read_text().splitlines()[1:]:
        case, frame, *words = line.split()
        native[int(case), int(frame)] = words
    for i, (row, source) in enumerate(zip(six, [synthetic, *trace['anchors']], strict=True)):
        if i == 0:
            columns = [*source['modulation'], *source['weights'], source['pc'], source['qc']]
        else:
            require(source['test'] == row['case'], 'Reordered native waveform traces')
            frames = [native[i-1, f] for f in manifest['anchors'][i-1]['stored_frames']]
            columns = (map(decode_word, words) for words in zip(*frames, strict=True))
        precursor_errors(row['case'], row['max_abs_precursor_errors'], columns)
        adb, modulation = map(decode_word, source.get('feature_bits') or source['original_reducer_bits'])
        raw = source['raw']
        targets = dict(modulation=modulation, adb=adb, raw=raw, clipped=min(100., max(0., raw)))
        for field, target in targets.items():
            require(number(row['native_' + field]) == target, 'Wrong native waveform result')
            close(row['torch_' + field], target, LIMITS['avg_mod_diff1' if field == 'modulation' else field], 0)
        require(clip_region(row['torch_raw']) == clip_region(raw), 'Six-pair clipping decision differs')
        require(row['torch_clipped'] == min(100., max(0., row['torch_raw'])), 'Wrong waveform clipping')
    return dict(pairs=6, retained=sum(n for _, n in expected), synthetic=six[0]['frames'])


def mono_checks(text):
    mono = {}
    retained = dict(zip(MONO, (61, 61, 53, 53, 64, 61), strict=True))
    lines = [line for line in text.splitlines() if line.startswith(('MONO_CASE ', 'MONO_PASS '))]
    require(lines and lines[-1] == 'MONO_PASS 6 pairs; restored preroll and final-frame controls' and
            [line.split(' ', 2)[:2] for line in lines[:-1]] == [['MONO_CASE', case] for case in MONO],
            'Incomplete genuine mono and duplicated-stereo controls')
    for line in lines[:-1]:
        _, case, data = line.split(' ', 2)
        record = decode_record(data)
        exact([record['channels'], record['retained']], [2 if case == 'duplicated-stereo' else 1, retained[case]],
              f'{case}: wrong channels or retained frames')
        for path in ('native', 'scalar', 'batch'):
            values = record[path]
            require(type(values) is list and len(values) == len(MONO_FIELDS), f'{case}: wrong {path} shape')
            for field, native, observed in zip(MONO_FIELDS, record['native'], values, strict=True):
                close(observed, number(native), LIMITS[field], 0)
            require(clip_region(values[-2]) == clip_region(record['native'][-2]),
                    f'{case}: mono clipping decision differs')
            require(values[-1] == min(100., max(0., values[-2])), f'{case}: incorrect clipping')
        mono[case] = {k: record[k] for k in ('native', 'scalar', 'batch', 'channels', 'retained')}
    return mono


def other_checks(logs):
    return dict(six_pairs=six_checks(logs['six.log']), mono=mono_checks(logs['mono.log']), **experiment_checks(logs))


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
