# Where did we test torch2fmodel 0.9.6?

**Use the reference CPU environment for numerical comparisons.** On CUDA
we matched the 182 published SASSEC targets, but all eight devices failed the strict
branch and sustained gradient checks. We qualify only the configurations
and comparisons below. Other combinations remain unmeasured.

We recorded [this release](https://github.com/turian/torch2fmodel/releases/tag/v0.9.6)
in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/v0.9.6/results/torch2fmodel/0.9.6).
The wheel SHA-256 is `7fea34e7aa0f0e4c7074a2c9ff05ed06b271ae646525ae1cc4cdcc6f9e5ac12f`
and the source archive SHA-256 is `262ea57f54d0012d49f16189daa9c216b90b572f4b60e7fb4960e97dc905e869`.
On 24 December 2026 we downloaded both [PyPI files](https://pypi.org/project/torch2fmodel/0.9.6/#files)
and their bytes matched these digests.
The [published metadata](https://github.com/turian/torch2fmodel/blob/v0.9.6/pyproject.toml)
allows Python ≥3.11, Torch ≥2.8 and optional TorchMetrics ≥1.7. On Python
3.15 and later it requires Torch ≥2.15, because earlier builds can
[crash in a worker thread](https://github.com/turian/torch2fmodel/issues/330).
Torch wheel availability depends on the interpreter and platform.
The [0.9.5 results](https://github.com/turian/torch2fmodel/blob/v0.9.6/docs/support-matrix.md)
stay with that release.

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Reference Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/evidence.json) | 3.12.12 | 2.13.0+cpu | 182 SASSEC pairs, six traces, five frozen cases and both samplewise gradient fixtures passed |
| [Installed wheel on Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/matrix.json) | 3.11.14, 3.12.12, 3.13.9, 3.14.0 | 2.13.0+cpu | 41 examples and 336 tests passed in each environment |
| [Same wheel, newer Torch](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/matrix.json) | 3.13.18 | 2.14.1+cpu and 2.15.0+cpu | 41 examples and 336 tests passed in each environment |
| [Same wheel, Python 3.15](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/matrix.json) | 3.15.0 | 2.15.0+cpu | 41 examples and 335 tests passed, including a Torch operation on a worker thread and scoring from a thread pool |
| [Linux x86-64 minimum versions](https://github.com/turian/torch2fmodel/actions/runs/50551325540/job/155980946038) | 3.11.14 | 2.8.0+cpu | **Not run on this wheel.** The linked run installed and tested a 0.9.5 build with and without TorchMetrics 1.7.0 |
| [macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torch2fmodel/actions/runs/50551325540) | 3.12.12 | 2.13.0 on macOS, 2.13.0+cpu elsewhere | **Not run on this wheel.** The linked run passed installation and CPU smoke tests on a 0.9.5 build |

The installed wheel test counts include the metrics extra and exclude
skips and the three expected failures. The last two rows used a [separate CI build](https://github.com/turian/torch2fmodel/commit/f555f3b46ffafcad22e1dc1a0347018396e4ee42).
[The same workflow](https://github.com/turian/torch2fmodel/actions/workflows/platform-smoke.yml)
now tests builds of `main`, which are not the published files.
In the [separate CPU ODAQ replay](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/odaq.json),
scalar and batch scores agreed exactly across 210 trials. All 194 distinct
pairs used fresh McGill comparisons.

## CUDA

The [installed wheel sweep](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/cuda.json)
used Python 3.12.3 and NVIDIA driver 620.70.10. Each GPU passed 182 SASSEC
pairs and six traces. In frozen cases A, B and C the first differing decision
occurred at frame 85, band 101. Cases D and E passed. The last column counts
raw gradient coordinates outside tolerance on the sustained signal.

| GPU and compute capability | Torch | CUDA | Failed out of 131,072 |
| --- | --- | --- | ---: |
| T4 (7.5), A10 (8.6), H200 (9.0) | 2.13.0+cu126 | 12.6 | 41,954 |
| A100-SXM4-40GB (8.0), L40S (8.9) | 2.13.0+cu126 | 12.6 | 46,720 |
| B200 (10.0), advisory B300 (10.3) | 2.14.1+cu130 | 13.0 | 41,954 |
| RTX PRO 6000 Blackwell Server Edition (12.0) | 2.14.1+cu130 | 13.0 | 46,720 |

The count does not identify a GPU model. The RTX PRO 6000 gave 41,954 with
0.9.5 and 46,720 here.

On two L40S (8.9) with the same Python and driver, Torch 2.14.1+cu130
and TorchMetrics 1.9.0, [all 16 device tests passed without skips](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7902649036).
We have no driver minimum from this wheel.

We [traced these disagreements](../experiments/cuda/decisions.md) on the 0.9.5
wheel. The changed detector signs had zero probability and step contributions,
and the forward scores stayed within their limits against McGill. That replay
also rejected a planted twice-budget change in each field. We have not
repeated it on 0.9.6.

## Which published results are wrong in 0.9.6?

No release has the changes that we describe on `main`. We measured these cases
on CPU, with two exceptions: the ranks whose `forward()` calls differ, on two
GPUs, and the CUDA gradients.

**Corrected or refused on `main`**

- **Traced scorers.** `torch.jit.trace` records one input's frame selection.
  Such a scorer [returned 100 for a pair that scores 69.9](../README.md#waveform-gradients).
  `main` [refuses to trace](https://github.com/turian/torch2fmodel/pull/621).
- **Running means after a manual `sync()`.** With `sync_on_compute=False`,
  `TwoFModel` can [return a cached mean](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-returns-a-cached-mean-after-a-manual-sync).
  An `update()` before `unsync()` is lost without an error. An interrupted
  `reset()` or `unsync()` can leave a sum and a count that do not belong together.
- **Running means at every step.** With `dist_sync_on_step=True`, ranks whose
  `forward()` calls differ [can average the wrong steps](https://github.com/turian/torch2fmodel/pull/626).
  `main` raises an error when it finds this, which can be one step late.
- **Second and third derivatives.** Several [nested, batched and later derivatives](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-gets-later-derivatives-wrong)
  are wrong or `NaN`. `main` corrects these for the score. Some derivatives of
  internal functions [remain wrong at extreme magnitudes](../README.md#waveform-gradients).
- **Full-scale samples.** Prediction samples above 32767/32768
  [get an inward gradient](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-passes-a-gradient-through-a-flat-score-at-full-scale)
  where the score is flat.
- **Compiled Jacobians before PyTorch 2.12.** A compiled `torch.func.jacrev` over the
  score [can be all zeros without an error](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#pytorch-returns-zero-for-a-compiled-jacobian-over-torch2fmodel).
  The fault is in PyTorch. `main` [refuses the call](../README.md#waveform-gradients).
  It cannot catch a function that `torch.func.vjp` returns outside
  `torch.compile` and that then runs inside it.
- **Scoring first under `torch.export.draft_export`.** Later scores in that process
  [are fake tensors](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-returns-fake-scores-after-draft_export),
  so adding them to a total changes nothing. Whether or not it came first, an
  exported program of the score [loses part of its gradient](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-drops-the-adb-gradient-in-draft_export-programs).
- **Selective checkpointing.** The first scoring call under it
  [can have a zero gradient](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-returns-a-zero-gradient-from-a-first-selective-checkpoint).
  Around `TwoFModel` it can also give
  [wrong gradients and running totals](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-breaks-backward-under-a-selective-checkpoint-around-its-stateful-metric).
- **Damaged metric states.** `merge_state()` and `load_state_dict()` accept a sum
  above 100 per example, so the mean can exceed 100. `main` refuses a sum
  [more than 0.4% above that](https://github.com/turian/torch2fmodel/pull/666).
  The margin allows for states rounded to `bfloat16`.

**Still present on `main`**

- **Gradients on CUDA.** All eight GPUs failed the [sustained gradient comparison](#cuda).

## What must the next release repeat?

No row above qualifies a new archive. We track the wider GPU coverage
[separately](https://github.com/turian/torch2fmodel/issues/397).

1. **Before publication**, check the dependency limits in both archives.
   Check the installed API and examples and document the limits of training use.
   Repeat the Linux CPU installs, including Python 3.15 with Torch ≥2.15, and
   run the minimum and cross-platform installs on the proposed wheel itself.
   For each claimed GPU, record the actual model, memory, compute capability,
   driver and Torch build. Repeat the reference comparisons, changed-input
   controls and device isolation on the proposed wheel. Review each divergence
   before publication.
2. **After separately approved publication**, download both files from PyPI,
   match the reviewed digests, install outside the checkout and repeat the
   dependency, module-origin and public example checks. Fresh PyPI GPU installs
   on T4, L40S and RTX PRO 6000 remain proposed coverage.
