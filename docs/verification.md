# What the 2f-model checks establish

The historical profile reproduces the two PEAQ Basic features (`AvgModDiff1B`
and `ADBB`) used by the [April 2020 AudioLabs recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
([Kastner & Herre, WASPAA 2019](https://doi.org/10.1109/WASPAA.2019.8937179);
[Kastner, 2024 PhD thesis, §§7.8.1–7.8.3](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content)).
The reference is McGill `PQevalAudio` Basic v1r0 (Kabal, 2002; v2, 2003;
derived from [ITU-R BS.1387-1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
later superseded by [ITU-R BS.1387-2 (2023)](https://www.itu.int/rec/R-REC-BS.1387-2-202305-we/en))
running under GNU Octave with a WAV compatibility adapter. Spectral power is
calibrated to a hardcoded **`L_p = 92 dB SPL`** full-scale sine level
([ITU-R BS.1387-1 §2.1.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
[`torch2fmodel/power.py:16`](../torch2fmodel/power.py#L16)) with no gain or
loudness normalization, so digital gain directly shifts masking thresholds and
scores. The SASSEC corpus (182 ordered pairs sharing 14 references) is the
AudioLabs / Kastner (2024) calibration table. Reproducing its published scores
therefore verifies numerical parity. It does not test perceptual generalization
to unseen audio. The comparison covers neither the remaining PEAQ features nor
ITU-R BS.1387 conformance.

## Release qualification matrix

For 0.9.10 see the [tested environments, numerical limits and wrong results](support-matrix.md)
and its [qualification report](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10).
Separate reports cover [0.9.9](https://github.com/turian/verify2fmodel/tree/v0.9.9/results/torch2fmodel/0.9.9),
[0.9.8](https://github.com/turian/verify2fmodel/tree/v0.9.8/results/torch2fmodel/0.9.8),
[0.9.7](https://github.com/turian/verify2fmodel/tree/v0.9.7/results/torch2fmodel/0.9.7),
[0.9.6](https://github.com/turian/verify2fmodel/tree/v0.9.6/results/torch2fmodel/0.9.6)
and [0.9.5](https://github.com/turian/verify2fmodel/tree/v0.9.5/results/torch2fmodel/0.9.5).
The table below covers the earlier wheels through 0.9.4.

Each published release has an archive-bound qualification record in
[verify2fmodel](https://github.com/turian/verify2fmodel/releases). From the
committed receipts, we classify every check strictly as **PASS**, **FAIL**,
**NOT RUN** or **NOT APPLICABLE**.

| Qualification check | [0.9.4](https://github.com/turian/verify2fmodel/tree/v0.9.4/results/torch2fmodel/0.9.4) | [0.9.3](https://github.com/turian/verify2fmodel/tree/v0.9.3/results/torch2fmodel/0.9.3) | [0.9.2](https://github.com/turian/verify2fmodel/tree/v0.9.2/results/torch2fmodel/0.9.2) | [0.9.1](https://github.com/turian/verify2fmodel/tree/v0.9.1/results/torch2fmodel/0.9.1) | [0.9.0](https://github.com/turian/verify2fmodel/tree/v0.9.0/results/torch2fmodel/0.9.0) |
| --- | --- | --- | --- | --- | --- |
| CPU SASSEC 182 (scalar & batch vs. McGill) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.84 × 10⁻¹⁴) |
| CPU ODAQ 210 trials (194 pairs, 121,191 frames) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) |
| CPU 6-env matrix & independent Rust replay | **PASS** (37 examples) | **PASS** (37 examples) | **PASS** (37 examples) | **PASS** (39 examples) | **PASS** (37 examples) |
| CPU sustained & asymmetric gradients | **PASS** (0 failed) | **PASS** (0 failed) | **PASS** (0 failed) | **FAIL** (41,495 / 131,072) | **FAIL** (29,165 / 131,072) |
| CUDA SASSEC 182 & native traces | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (A100 40/80 GB) | **PASS** (A100 40 GB) |
| CUDA frozen-challenge strict branch sign (A–C) | **FAIL** (frame 85, band 101, 8 GPUs) | **FAIL** (frame 85, band 101, 8 GPUs) | **FAIL** (frame 84, band 105, 8 GPUs) | **FAIL** (frame 84, 189 signs / 141 exp) | **FAIL** (frame 84, 189 signs / 141 exp) |
| CUDA sustained samplewise gradient parity | **FAIL** (41,954–46,720 / 131,072, 8 GPUs) | **FAIL** (41,954–46,720 / 131,072, 8 GPUs) | **FAIL** (46,063–47,412 / 131,072, 8 GPUs) | **FAIL** (59,804 / 131,072, A100) | **FAIL** (59,804 / 131,072, A100) |
| Multi-GPU `L4:2` wheel smoke (incl. `TwoFModel`) | **PASS** (`0.0` max abs) | **PASS** (`0.0` max abs) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Modal L4 5-section CUDA & `TwoFModel` audit ([cuda.md](cuda.md)) | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) audit **PASS**, 11/11) | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) audit **PASS**, 11/11) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Custom CUDA C++/NVRTC kernel sanitizer (`memcheck`/`racecheck`) | **NOT APPLICABLE** (pure ATen/cuFFT) | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** |

## What passed on 0.9.4?

We qualified [scorer commit `4d454a6`](https://github.com/turian/torch2fmodel/tree/4d454a62b067c794394d7c64a21aed7b0e818cf7)
in [qualification run `50313467236`](https://github.com/turian/torch2fmodel/actions/runs/50313467236/attempts/1),
verified the published PyPI archives in [reinstall run `50325212289`](https://github.com/turian/torch2fmodel/actions/runs/50325212289),
and published the full records in [verify2fmodel v0.9.4](https://github.com/turian/verify2fmodel/tree/v0.9.4/results/torch2fmodel/0.9.4).

- **Reference CPU, compatibility matrix, and ODAQ** — In the [0.9.4 CPU record](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/evidence.json)
  (Python 3.12.12, Torch 2.13.0+cpu, one Torch thread), scalar and batch calls
  matched all 182 published SASSEC calibration scores to three decimals
  (raw and clipped scores within 2.14 × 10⁻¹⁴ of unrounded McGill scores),
  and **full sustained and asymmetric CPU gradients passed with 0 failed
  coordinates and 0 branch changes**. All six environments in the
  [0.9.4 compatibility matrix](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/matrix.json)
  passed 37 quickstart examples outside the checkout and verified all 15
  installed module origins. On [210 ODAQ trials](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/odaq.json)
  (194 distinct decoded pairs, 121,191 retained frames, all fresh McGill Octave
  runs via off-GitHub `make odaq-release`), raw and clipped scores differed from
  McGill by at most 2.14 × 10⁻¹⁴ points (`AvgModDiff1B` ≤ 2.85 × 10⁻¹⁴,
  `ADBB` ≤ 4.45 × 10⁻¹⁶).
- **Eight-GPU CUDA sweep and `L4:2` multi-GPU smoke** — In the [0.9.4 CUDA record](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/cuda.json)
  (`T4`, `A10`, `A100-40GB`, `L40S`, `H200` on Torch 2.13.0+cu126; `B200`,
  `RTX-PRO-6000` and advisory `B300` on Torch 2.14.1+cu130), all eight GPUs
  matched all 182 published SASSEC calibration scores to three decimals (raw
  and clipped scores within 2.85 × 10⁻¹⁴ of unrounded McGill scores), all six
  native traces (2,748 rows), and both asymmetric gradient trials (0 failed
  coordinates). On the tie-sensitive sustained fixture, samplewise CUDA
  gradients differed from scalar gradients at 41,954 of 131,072 coordinates
  (max abs 2.22 × 10⁻⁶) on `T4`, `A100-40GB`, `L40S`, `H200`, `B200` and
  `B300`, and at 46,720 coordinates (max abs 2.63 × 10⁻⁶) on `A10` and
  `RTX-PRO-6000` (`ADBB` gradients and bilateral finite differences passed on
  all eight GPUs). On the frozen challenge, cases D and E passed on all eight
  GPUs while cases A, B and C failed strict `signed_dB` sign comparison at
  frame 85 (band 101) identically across all eight architectures. In the same
  `cuda.json` receipt, the `L4:2` multi-GPU smoke check verified `0.0` max
  absolute difference between non-current `cuda:1` and `cuda:0` across scoring,
  feature extraction, gradients, `TwoFModel`, and `score_from_features`.
  Separately, the five-section Modal L4 CUDA and `TwoFModel` audit (11/11 unit
  tests in `tests/test_cuda_metric.py`, 23/23 constant tables at `0 ULP`,
  `compute-sanitizer --tool initcheck`, deterministic NaN-fill, and 200
  heterogeneous batches) passed on [the audited development commit](cuda.md#modal-l4-verification-results).
  We draw the cases D and E, `ADBB` gradient and bilateral outcomes from
  the [0.9.4 qualification report](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/README.md).
  The archived CUDA JSON lacks these fields. We require
  [structured evidence](release.md#record-the-cuda-evidence-for-each-device)
  for future receipts.

## What passed on 0.9.3?

We qualified [scorer commit `151f265`](https://github.com/turian/torch2fmodel/tree/151f26571a025bab0f99623c0cbd24ce830db983)
in [qualification run `50221080753`](https://github.com/turian/torch2fmodel/actions/runs/50221080753/attempts/1)
and published the full records in [verify2fmodel v0.9.3](https://github.com/turian/verify2fmodel/tree/v0.9.3/results/torch2fmodel/0.9.3).

- **Reference CPU and ODAQ** — In the [0.9.3 CPU record](https://github.com/turian/verify2fmodel/blob/v0.9.3/results/torch2fmodel/0.9.3/evidence.json)
  (Python 3.12.12, Torch 2.13.0+cpu, one Torch thread), scalar and batch calls
  matched all 182 published SASSEC calibration scores to three decimals
  (with raw and clipped scores within 2.14 × 10⁻¹⁴ of unrounded McGill scores),
  and **full sustained and asymmetric CPU
  gradients passed with 0 failed coordinates and 0 branch changes**. On
  [210 ODAQ trials](https://github.com/turian/verify2fmodel/blob/v0.9.3/results/torch2fmodel/0.9.3/odaq.json)
  (194 distinct decoded pairs, 121,191 retained frames, all fresh McGill Octave
  runs), raw and clipped scores differed from McGill by at most 2.14 × 10⁻¹⁴
  points (`AvgModDiff1B` ≤ 2.85 × 10⁻¹⁴, `ADBB` ≤ 4.45 × 10⁻¹⁶).
- **Eight-GPU CUDA sweep** — In the [0.9.3 CUDA record](https://github.com/turian/verify2fmodel/blob/v0.9.3/results/torch2fmodel/0.9.3/cuda.json)
  (`T4`, `A10`, `A100-40GB`, `L40S`, `H200` on Torch 2.13.0+cu126; `B200`,
  `RTX-PRO-6000` and advisory `B300` on Torch 2.14.1+cu130), all eight GPUs
  matched all 182 published SASSEC calibration scores to three decimals (raw
  and clipped scores within 2.85 × 10⁻¹⁴ of unrounded McGill scores), all six
  native traces (2,748 rows) and both asymmetric gradient trials (0 failed
  coordinates). On the tie-sensitive sustained fixture, samplewise CUDA
  gradients still differed from scalar gradients at 41,954 of 131,072
  coordinates (max abs 2.22 × 10⁻⁶) on `T4`, `A100-40GB`, `H200`, `B200` and
  `B300`, and at 46,720 coordinates (max abs 2.63 × 10⁻⁶) on `A10`, `L40S` and
  `RTX-PRO-6000` (`ADBB` gradients and bilateral finite differences passed on
  all eight GPUs). On the frozen challenge, cases D and E passed on all eight
  GPUs while cases A, B and C failed strict `signed_dB` sign comparison at
  frame 85 (band 101) identically across all eight architectures.

## What passed on 0.9.0? (historical)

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

On Linux x86-64 we reproduced the 182 published SASSEC calibration scores on
CPU and A100. This verifies numerical parity with the AudioLabs / Kastner 2024
reference table. It does not test generalization to unseen audio. The [CPU ODAQ comparison](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/odaq.json)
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

On the historical 0.9.0 wheel, fixed-branch gradient checks passed. For the
sustained waveform, scalar and batch raw-score gradients missed the
coordinatewise tolerance at 29,165 of 131,072 samples on CPU and 59,804 on
A100. As recorded above, 0.9.3 later passed sustained CPU gradients with 0
failed coordinates, and its sustained CUDA gradients differed at 41,954–46,720
coordinates across eight GPUs. The asymmetric control passed. The [earlier development study](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172)
at `0f779b4` also found 59,804 A100 differences, with a maximum absolute
difference of 2.15231 × 10⁻⁶. Each new wheel needs its own GPU evidence.

## Evidence from the research runs

| Claim | Evidence | Scope |
| --- | --- | --- |
| Calibration | [Six McGill and 182 Rust feature pairs](../experiments/first-slice/README.md) | Supplied features bypass the auditory model. |
| Reference frames | [14 original-driver reference schedules](../experiments/reference-census/README.md), [12 fixed probes](../research/next-port-and-fuzzing.md) and [32 structured cases](../experiments/frame-pilot/README.md) | Reference-only gating, including a stereo onset discontinuity. |
| Waveform computation | [Six-pair replay](../experiments/first-slice/waveform/README.md) | 2,748 retained observations. Processing also advances state on preroll frames. |
| Genuine mono input | [Six per-case results](../experiments/mono/README.md#what-we-measured): five mono pairs and one duplicated stereo pair against the original McGill driver | Synthetic aligned 48 kHz cases on the CPU wheel. |
| Frozen stereo pairs | [Five-pair installed batch replay](../experiments/frozen-challenge/README.md#installed-batch-replay) | One synthetic anchor. All five scores are interior, and two pairs give identical observations. |
| CPU comparisons | [Original-driver receipt](../experiments/original-mcgill-182/README.md), [scalar results](../experiments/six-pairs/results/sassec-native-torch.jsonl) and [batch run](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7716098608) | 182 ordered pairs share 14 references. The six development pairs are included. |
| CUDA batches | [A100 forward results](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929) and [gradient comparison](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172) | Historical run on one GPU configuration. A later wheel needs its own CUDA measurement. |
| Waveform autograd | [Fixed-branch checks and detachment control](../experiments/first-slice/waveform/gradient.py), [sustained CPU intervention](../experiments/batch/tied-gradients.md) and [0.9.5 CUDA replay](../experiments/cuda/decisions.md) | Derivatives are local. Absolute-value ties can change samplewise gradients while scores stay within budget. Listener benefit remains unmeasured. |
| Formal refinement | [verify2fmodel formal suite](https://github.com/turian/verify2fmodel/tree/main/formal) and [archived extracted historical Rust onset](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/mcgill/README.md) ([verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311)). For aligned PCM16 channels of at least five samples, the historical onset can lag the earliest qualifying complete window by at most 2,043 samples. | This quantified theorem assumes the pinned extraction and primitive models. The publication examples, [reverse search](https://github.com/turian/verify2fmodel/issues/5) and empirical Torch comparisons have separate evidence. |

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
and check dependencies and actual versions. We also run Torch 2.14.1+cpu
on that interpreter. On Python 3.15.0 we install Torch 2.15.0+cpu from the
lock and require a Torch worker thread, concurrent scores and checkpoint
recomputation to succeed. This covers the
[worker crash](https://github.com/turian/torch2fmodel/issues/330) and
[related upstream report](https://github.com/pytorch/pytorch/issues/200779).
We check that the [sdist and wheel metadata](../scripts/test_check_dist.py)
require Torch ≥2.8 on Python 3.11–3.14 and ≥2.15 on Python ≥3.15. We use the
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
the independent replay for one candidate. It also installs that wheel on the
minimum Python and Torch, macOS arm64, Windows x86-64 and Linux arm64. The [metadata check](../scripts/check_dist.py)
requires the selected mode to match the checkout.

- **Private rehearsal** — A branch run requires `Private :: Do Not Upload`.
  The public checkout lacks this classifier. A branch rehearsal away from
  `main` stops before the [release reader](../scripts/release.py), which
  accepts only a manual qualification on `main`.
- **Public distribution** — Qualify reviewed `main` with public metadata
  and provide full 210-trial ODAQ evidence through one of two enforced paths.
  The publisher rejects any public promotion that lacks valid ODAQ evidence,
  and it requires the current `main` commit and its exact approved tag.
  1. An off-GitHub `schema_version: 2` `odaq.json` and `odaq.sha256` receipt
     produced by `make odaq-release` at the
     [pinned verifier revision](release.md#qualify-once-on-reviewed-torch-main) and committed to
     verify2fmodel under `results/torch2fmodel/X.Y.Z/`.
     [Publisher](../scripts/publish_candidate.py) preflight verifies it by
     calling pinned `replay_odaq --verify-receipt`. Preflight checks schema,
     verdict, version, source commit, both archive hashes, public mode and
     verifier and observer pins. Whenever `mcgill.provenance == "reused"`, it
     also requires an earlier fresh receipt with matching `answers_sha256` and
     `files_sha256`.
  2. The hosted `include_odaq=true` job succeeding on the same qualification
     attempt. We keep this as a fallback.

Before building, we check [candidate version and archive guards](https://github.com/turian/torch2fmodel/issues/276),
the citation date and the `pypi` environment rule. For a new version we
replace the previous allowed tag with the single exact new tag through the
reviewed settings process. We record the source, observer and verifier
revisions separately from the later evidence tag. We save the run, attempt,
environment, UTC expiry and both archive hashes. The handoff expires after
one day. An expired handoff or a rebuild needs fresh qualification. After
publication we compare both served hashes and test the downloaded wheel.

### Read the versioned CPU record

We identify each qualified release run (`0.9.0` through `0.9.4`) by the source
commit and the SHA-256 of **both** archives (for example, the latest
[0.9.4 `evidence.json`](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/evidence.json)
and the historical [0.9.0 `evidence.json`](https://github.com/turian/verify2fmodel/blob/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0/evidence.json)). In `evidence.json`, `reference_cpu.scalar` and `reference_cpu.batch`
give the maximum absolute differences from unrounded McGill features and
scores for the two paths separately. The collector recomputes them from 182
ordered waveform pairs, checks both decoded PCM hashes for every pair and
rejects a changed maximum. The six detailed traces share five of the 14
references. The 188 supplied-feature comparisons above use two overlapping
sources. The 182 waveform comparisons also include those six development
pairs. Acquire the original files as described in the [corpus instructions](../experiments/original-mcgill-182/README.md). The scalar census calls the internal `torch2fmodel.waveform.features` and `torch2fmodel.score.score_from_features` functions. The six detailed pairs also exercise `torch2fmodel.waveform.score` directly.

The CPU record marks CUDA **unmeasured** in its own JSON payload. For GPU
claims we use the per-release `cuda.json` receipts (such as the
[0.9.4 eight-GPU and `L4:2` receipt](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/cuda.json)
and the historical [0.9.0 A100 receipt](#a100-comparisons)) together with the
five-section L4 audit in [docs/cuda.md](cuda.md).

For new CPU receipts, we check the exact 11 ordered batch layouts, the frozen
A–E feature and score outputs against the pinned McGill records, and the
directional derivatives on both sides of each chunk-state intervention. The
largest finite-difference step changes a truncated dB value from −11 to −10.
We use only the two smaller steps to check the fixed-branch derivative.
We check NaN, infinity and over-budget rejection separately.

We record the operands at the largest absolute gradient error and at the
largest excess over the elementwise tolerance. We check both, the peak
magnitudes and the reported failure count for consistency. Since we gave
[tied differences a zero derivative](https://github.com/turian/torch2fmodel/pull/694), a changed sign
no longer excuses a sustained gradient difference, and the experiment and the collector both fail on one. The experiment checks every
coordinate and precursor frame. The collector can verify the recorded extrema
and their limits but cannot reconstruct every element from those summaries.
The [archived 0.9.4 experiment](https://github.com/turian/torch2fmodel/actions/runs/50313467236/job/155197687268)
provides regression inputs. Its original receipt predates these additional fields.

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
