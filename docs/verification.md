# What the 2f-model checks establish

The historical profile reproduces the two PEAQ Basic features used by the
April 2020 AudioLabs calibration. The reference is McGill PQevalAudio Basic
v1r0 running under GNU Octave with a WAV compatibility adapter. The comparison
covers neither the remaining PEAQ features nor ITU conformance.

## What passed on 0.9.0?

The [release record](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0)
ties the published files to the installed CPU and A100 measurements,
including disagreements. The [public reinstall](https://github.com/turian/torch2fmodel/actions/runs/49610755898/job/152780027081)
checked both file hashes, installed the served wheel and ran the examples.
The earlier research runs below explain individual stages and controls.

## Evidence from the research runs

| Claim | Evidence | Scope |
| --- | --- | --- |
| Calibration | [Six McGill and 182 Rust feature pairs](../experiments/first-slice/README.md) | Supplied features bypass the auditory model. |
| Reference frames | [14 original-driver reference schedules](../experiments/reference-census/README.md), [12 fixed probes](../research/next-port-and-fuzzing.md) and [32 structured cases](../experiments/frame-pilot/README.md) | Reference-only gating, including a stereo onset discontinuity. |
| Waveform computation | [Six-pair replay](../experiments/first-slice/waveform/README.md) | 2,748 retained observations. Processing also advances state on preroll frames. |
| CPU comparisons | [Original-driver receipt](../experiments/original-mcgill-182/README.md), [scalar results](../experiments/six-pairs/results/sassec-native-torch.jsonl) and [batch run](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7716098608) | 182 ordered pairs share 14 references. The six development pairs are included. |
| CUDA batches | [A100 forward results](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929) and [gradient comparison](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172) | Historical run on one GPU configuration. A later wheel needs its own CUDA measurement. |
| Waveform autograd | [Fixed-branch checks and detachment control](../experiments/first-slice/waveform/gradient.py) | Derivatives are local. Absolute-value ties can change samplewise gradients. Listener benefit remains unmeasured. |
| Formal refinement | [Extracted historical Rust onset](../experiments/first-slice/aeneas/mcgill/README.md). For aligned PCM16 channels of at least five samples, the historical onset can lag the earliest qualifying complete window by at most 2,043 samples. | This quantified theorem assumes the pinned extraction and primitive models. The publication examples, [reverse search](https://github.com/turian/verify2fmodel/issues/5) and empirical Torch comparisons have separate evidence. |

The [stage-by-stage results](stages.md) identify the tests and remaining gaps for each computation.

## Test an installed wheel

Run the [wheel workflow](../.github/workflows/waveform-score.yml) on the
revision being evaluated. It builds the source archive and its wheel once,
checks metadata and file contents, and records SHA-256 values in the build
summary. Each test job verifies those hashes, installs the wheel into a clean
CPU environment, and runs the examples and API checks outside the
checkout. The optional timing study is separate from acceptance.

Our [shared CPU job](https://github.com/turian/torch2fmodel/issues/210)
targets CPython 3.13.18 and Torch 2.15.0+cpu on Linux x86-64. We replace
only Torch, require the [wheel SHA-256](../.github/workflows/waveform-score.yml)
and check dependencies and actual versions. We keep the
[earlier 2.14.1 result](https://github.com/turian/torch2fmodel/issues/136#issuecomment-7729094135)
separate. We check that the [sdist and wheel metadata](../scripts/test_check_dist.py)
retain Python ≥3.11 and Torch ≥2.13 without upper bounds. A permitted version
still needs its own execution evidence. We have yet to test both audio
packages installed together.

The [public tests](../tests/test_api.py) check a known score, batch results
and a finite, nonzero waveform gradient. In the shared job we also time
[the stereo replay](../experiments/first-slice/waveform/replay_six.py)
with `--synthetic-only`. We verify both WAV hashes, the 63 retained frames,
six precursor columns, both features and the raw and clipped scores against
the [McGill trace](../experiments/first-slice/results/mcgill-trace-49228900211.json).
Adding 0.00001 to the expected raw score preserves the displayed 57.233.
We require the comparison to reject that change and accept the restored
value with the existing absolute tolerance of 4 × 10⁻⁸.
At exactly 0 and 100 we [record Torch’s clamp gradients](../tests/test_score.py)
and compare the score head with that runtime’s rule.

We keep the other jobs on the project lock. CPython 3.12.12 with Torch
2.13.0+cpu remains our numerical reference. We run the full corpus once
so a compatibility check does not multiply the cost of the reference run.

On every scorer change, we check the [pinned McGill observations](../experiments/mcgill-reference/README.md)
and their SHA-256 digests. The installed wheel must reproduce all five
synthetic traces, all [14 reference schedules and final reads](../experiments/reference-census/README.md),
the six detailed read histories and three reducer policies.
The reference Python job also runs waveform and gradient probes and scores all
182 pairs individually and in batches. It fetches SASSEC separately. Input
archive, CSV, frozen original-driver receipt and decoded PCM hashes must match.
The [comparison](../experiments/six-pairs/torch_sassec.py) checks absolute
errors of at most 1e-8 for AvgModDiff1B, 1e-9 for ADBB and 4e-8 for raw and
clipped scores. It compares clipping decisions separately. All 168 interior
scores must fall within 0.0005 inclusive of the published values and all 14
identities must clip to exactly 100.

## Qualify a release

Dispatch [release qualification](../.github/workflows/release-qualification.yml)
on the candidate branch for a private rehearsal or on the reviewed main revision
for a public distribution. We build the wheel from its source archive and
require the installed-wheel tests, fresh McGill traces, the 14-reference census
and the independent verifier to pass on the same candidate. The tag identifies
the already qualified commit. Promotion uses its recorded archive digests.

For the full ODAQ noncommercial research comparison, select `include_odaq`
on the manual dispatch. The second independent job verifies the same artifact
and records its own receipt. The run summary identifies whether ODAQ executed.

For a release, cite the workflow run, source revision, environment and both
artifact hashes. Any rebuild needs new qualification. The research results
above do not qualify a new archive. [Release record](https://github.com/turian/torch2fmodel/issues/141)

### Read the versioned CPU record

We identify a run of `0.9.0` by the source commit and the SHA-256 of **both**
archives. In `evidence.json`, `reference_cpu.scalar` and `reference_cpu.batch`
give the maximum absolute differences from unrounded McGill features and
scores for the two paths separately. The collector recomputes them from 182
ordered waveform pairs, checks both decoded PCM hashes for every pair and
rejects a changed maximum. The six detailed traces share five of the 14
references. The 188 supplied-feature comparisons above use two overlapping
sources. The 182 waveform comparisons also include those six development
pairs. Acquire the original files as described in the [corpus instructions](../experiments/original-mcgill-182/README.md). The scalar census calls the public `features` and `score_from_features` functions. The six detailed pairs also exercise `score` directly.

**We report the two CUDA runs separately.** For the [published 0.9.0 wheel](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/cuda.json),
the A100 reproduced all 182 SASSEC scores. In a separate five-case comparison
we counted 189 sign differences and
141 changed detector decisions. The sustained samplewise gradient check
failed on CPU and A100. We report these results separately from the
earlier private build. The measurements do not isolate the cause of the different counts.

In the private build’s
[A100 replay of five frozen pairs](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7732519366),
180 of 166,334 channel and band observations differed in the sign of a dB
difference. This changed 138 detector branch choices. Each affected band
contributed zero probability and zero disturbance steps on both devices.
All five scores met their numerical bounds. We keep the branch check failing
and make no claim of identical CPU and CUDA decisions.

We preserve the full-vector gradient verdict alongside the fixed-branch
checks. At revision `0f779b4`, the historical A100 run matched the forward
scores but missed the sustained waveform's original coordinatewise tolerance
on 59,804 of 131,072 samples. The largest raw-score derivative difference was
2.15231 × 10⁻⁶. The asymmetric input passed. A CPU receipt labels candidate
CUDA **unmeasured**. A GPU claim requires a separate run on the same wheel.
[Historical input, environment and measurements](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172)

The reference CPU job runs the [collector](../scripts/release_evidence.py)
after all input-producing commands exit successfully. With their outputs in
`$results`, the build's manifest digest in `$manifest` and the candidate
commit in `$commit`, reproduce the record in that installed environment with

```sh
python -I scripts/release_evidence.py --results "$results" --dist dist \
  --manifest-sha256 "$manifest" --commit "$commit" --output evidence.json
```

A private rehearsal identifies its upload guard in `environment.private_rehearsal`.
Check the workflow's success and its digest of the record before relying on it.
A changed package, missing run or failed check requires new evidence. Agreement
with McGill on these inputs does not establish ITU conformance, a preferred
training loss or listener preference.
