# What the 2f-model checks establish

The historical profile reproduces the two PEAQ Basic features used by the
April 2020 AudioLabs calibration. The reference is McGill PQevalAudio Basic
v1r0 running under GNU Octave with a WAV compatibility adapter. The comparison
covers neither the remaining PEAQ features nor ITU conformance.

## What passed on 0.9.0?

We qualified [scorer commit `db8aaf3`](https://github.com/turian/torch2fmodel/tree/db8aaf3b7fcc9f891ed99d7ac1905360dbef516f)
in [attempt 1](https://github.com/turian/torch2fmodel/actions/runs/49541653586/attempts/1).
The [independent replay](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/independent.json)
used [verifier `ad8246a`](https://github.com/turian/verify2fmodel/tree/ad8246a21c2c8f405012b760e1a99446313bfd60).
The later [verify2fmodel v0.9.0 release](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0)
points to the [saved measurements](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0).

The [public reinstall](https://github.com/turian/torch2fmodel/actions/runs/49610755898/job/152780027081)
matched both PyPI downloads to the [qualified SHA-256 values](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/checksums.sha256).
We installed the wheel built from the source distribution (sdist) and ran
the examples outside the checkout. We did not separately install the
served sdist in a fresh environment.

On Linux x86-64 we reproduced the 182 published SASSEC scores on CPU and
A100. The [CPU ODAQ comparison](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/odaq.json)
used a [separately pinned observer](https://github.com/turian/torch2fmodel/tree/491f4d35d0210c5cdd0daead2003980547bd8a46)
for 210 trials with 194 distinct decoded pairs. The maximum errors in
both raw and clipped scores were below 2.85 × 10⁻¹⁴ points.
The [detector and gradient comparisons](#a100-comparisons) exposed differences
that these final scores do not show.

### A100 comparisons

We compared CPU scalar and CUDA batch decisions on five frozen pairs,
separately from SASSEC. Both runs used the A100-SXM4 40 GB, Python 3.12.3
and Torch 2.13.0+cu126. We count changes in the sign of the dB difference
and changes in the strict positive test that selects the detector exponent.

| Tested build and receipt | Sign differences | Exponent changes | Exact decision agreement |
| --- | ---: | ---: | --- |
| [Published 0.9.0 wheel](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/cuda.json) | 189 | 141 | Failed |
| [Earlier private rehearsal](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7732519366) | 180 | 138 | Failed |

- **Published wheel** — We ran the A100 check at
  [`7d41aac`](https://github.com/turian/torch2fmodel/commit/7d41aacdf1c23d6891f7e429d2929910298824c2).
  The public qualification produced the same wheel SHA-256
  `391fed8fa1bcb22439f8a30185ad85dbd3b9905523fa1c79abef211e6c847da3`.
  We did not repeat the GPU run at the release commit.
- **Private wheel** — We tested source
  [`78179c086d4a1267530e4525c047753bb6abe0ca`](https://github.com/turian/torch2fmodel/commit/78179c086d4a1267530e4525c047753bb6abe0ca)
  with wheel SHA-256
  `dea41c2e421426e915efe2585ac9cfd67f2b28456b779c7e763cff2151eef5ba`.
  The diagnostic covered 166,334 channel-band observations. All five
  scores met their numerical bounds.

Every affected band contributed zero probability and zero disturbance
steps on both devices. We have not isolated the cause of the different
counts. We keep both strict failures visible.

On the published wheel, fixed-branch gradient checks passed. For the sustained
waveform, the scalar and batch raw-score gradients missed the coordinatewise
tolerance at 29,165 of 131,072 samples on CPU and 59,804 on A100. The
asymmetric control passed. The [earlier development study](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172)
at `0f779b4` also found 59,804 A100 differences, with a maximum absolute
difference of 2.15231 × 10⁻⁶. Each new wheel needs its own GPU evidence.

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

For the [0.9.0 CPU reference](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373894)
we used Ubuntu 24.04 x86-64, CPython 3.12.12, Torch 2.13.0+cpu and one
Torch thread. The [pinned setup](https://github.com/turian/torch2fmodel/blob/v0.9.0/.github/actions/locked-python/action.yml)
uses uv 0.13.10 and the release lock. We set `OMP_NUM_THREADS=1` and
`MKL_NUM_THREADS=1`. The [six installed environments](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/matrix.json)
also cover Python 3.11.14, 3.13.9, 3.14.0 and 3.15.0 with Torch 2.13.0+cpu,
and Python 3.13.18 with Torch 2.15.0+cpu. Only the reference job runs the
full SASSEC comparison.

For development we run the [hosted wheel workflow](https://github.com/turian/torch2fmodel/actions/workflows/waveform-score.yml)
on the revision being evaluated. It builds the source archive and its wheel once,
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
retain Python ≥3.11 and Torch ≥2.13 without upper bounds. We use the
general Python 3 classifier and list the exact tested versions in the
matrix. The shared job exercises this package alone. It does not test
co-installation with torchzimtohrli.

The [public tests](../tests/test_api.py) check a known score, batch results
and a finite, nonzero waveform gradient. In the shared job we also time
[the stereo replay](../experiments/first-slice/waveform/replay_six.py)
with `--synthetic-only`. We verify both WAV hashes, the 63 retained frames,
six precursor columns, both features and the raw and clipped scores against
the [McGill trace](../experiments/first-slice/results/mcgill-trace-49228900211.json).
Adding 0.00001 to the expected raw score preserves the displayed 57.233.
We require the comparison to reject that change and accept the restored
value with the existing absolute tolerance of 4 × 10⁻⁸.
This checks the comparison. Separately, the original [independent replay](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152536616022)
rejected a deliberately wrong installed score and accepted the restored wheel.
At exactly 0 and 100 we [test Torch’s clamp gradients](../tests/test_score.py)
and compare the score head with that runtime’s rule. The [2.15.0+cpu job](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373898)
reported zero for both clamp slopes and both clipped ADBB derivatives.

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

We follow the [release runbook](release.md). The [qualification workflow](../.github/workflows/release-qualification.yml)
checks the installed wheel, fresh McGill traces, 14 reference schedules and
the independent replay for one candidate. The [metadata check](../scripts/check_dist.py)
requires the selected mode to match the checkout.

- **Private rehearsal** — A branch run requires `Private :: Do Not Upload`.
  The public checkout lacks this classifier. A branch rehearsal away from
  `main` stops before the [release reader](../scripts/release.py), which
  accepts only a manual qualification on `main`.
- **Public distribution** — Qualify reviewed `main` with public metadata
  and provide full 210-trial ODAQ evidence through one of two enforced paths:
  (1) an off-GitHub `schema_version: 2` `odaq.json` and `odaq.sha256` receipt
  produced by `make odaq-release` at pinned
  `verify2fmodel@45e503bca75abf91a4b5e00f4bb18bdb5660937a`, committed to
  verify2fmodel under `results/torch2fmodel/X.Y.Z/`, and verified during
  [publisher](../scripts/publish_candidate.py) preflight by calling pinned
  `replay_odaq --verify-receipt` and checking schema, verdict, version, source
  commit, both archive hashes, public mode, verifier and observer pins, and an
  earlier fresh receipt with matching `answers_sha256` whenever
  `mcgill.provenance == "reused"`; or (2) the hosted `include_odaq=true` job
  succeeding on the same qualification attempt (retained as fallback until an
  end-to-end devbox run completes). The publisher rejects any public promotion
  lacking valid ODAQ evidence, and requires the current `main` commit and its
  exact approved tag.

Before building, we check [candidate version and archive guards](https://github.com/turian/torch2fmodel/issues/276),
the citation date and the `pypi` environment rule. For a new version we
replace the previous allowed tag with the single exact new tag through the
reviewed settings process. We record the source, observer and verifier
revisions separately from the later evidence tag. We save the run, attempt,
environment, UTC expiry and both archive hashes. The handoff expires after
one day. An expired handoff or a rebuild needs fresh qualification. After
publication we compare both served hashes and test the downloaded wheel.

### Read the versioned CPU record

We identify a run of `0.9.0` by the source commit and the SHA-256 of **both**
archives. In [`evidence.json`](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/evidence.json), `reference_cpu.scalar` and `reference_cpu.batch`
give the maximum absolute differences from unrounded McGill features and
scores for the two paths separately. The collector recomputes them from 182
ordered waveform pairs, checks both decoded PCM hashes for every pair and
rejects a changed maximum. The six detailed traces share five of the 14
references. The 188 supplied-feature comparisons above use two overlapping
sources. The 182 waveform comparisons also include those six development
pairs. Acquire the original files as described in the [corpus instructions](../experiments/original-mcgill-182/README.md). The scalar census calls the public `features` and `score_from_features` functions. The six detailed pairs also exercise `score` directly.

The CPU record marks CUDA **unmeasured**. We use the [separate GPU
receipt](#a100-comparisons) for claims about the A100.

The reference CPU job runs the [collector](../scripts/release_evidence.py)
after all input-producing commands exit successfully. With their outputs in
`$results`, the build's manifest digest in `$manifest` and the candidate
commit in `$commit`, reproduce the record in that installed environment with

```sh
python -I scripts/release_evidence.py --results "$results" --dist dist \
  --manifest-sha256 "$manifest" --commit "$commit" --output evidence.json
```

The `environment.private_rehearsal` field records whether the wheel has the
private classifier.
Check the workflow's success and its digest of the record before relying on it.
A changed package, missing run or failed check requires new evidence. Agreement
with McGill on these inputs does not establish ITU conformance, a preferred
training loss or listener preference.
