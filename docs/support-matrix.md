# Where did we test torch2fmodel 0.9.7?

**Use the reference CPU environment for numerical comparisons.** On CUDA
we matched the 182 published SASSEC targets, but all eight devices failed the strict
branch and sustained gradient checks. We qualify only the configurations
and comparisons below. Other combinations remain unmeasured. These results do
not cover 0.9.8, which changes gradients and no scores.

We recorded [this release](https://github.com/turian/torch2fmodel/releases/tag/v0.9.7)
in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/v0.9.7/results/torch2fmodel/0.9.7).
The wheel SHA-256 is `e73454930953aa0e42197754b760e3ee28b7c917ba10cb3b8afc838ea652a804`
and the source archive SHA-256 is `07bf05329ce4409012b3d98788260c28aa015bcd3946d76400c9bbecd7349e36`.
On 26 December 2026 the digests that PyPI lists for its
[two files](https://pypi.org/project/torch2fmodel/0.9.7/#files) matched these.
The [published metadata](https://github.com/turian/torch2fmodel/blob/v0.9.7/pyproject.toml)
allows Python ≥3.11, Torch ≥2.8 and optional TorchMetrics ≥1.7. On Python
3.15 and later it requires Torch ≥2.15, because earlier builds can
[crash in a worker thread](https://github.com/turian/torch2fmodel/issues/330).
Torch wheel availability depends on the interpreter and platform.
The [0.9.6 results](https://github.com/turian/torch2fmodel/blob/v0.9.7/docs/support-matrix.md)
stay with that release.

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Reference Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/evidence.json) | 3.12.12 | 2.13.0+cpu | 182 SASSEC pairs, six traces, five frozen cases and both samplewise gradient fixtures passed |
| [Installed wheel on Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/matrix.json) | 3.11.14, 3.12.12, 3.13.9 | 2.13.0+cpu | 46 examples and 513 tests passed in each environment |
| [Same wheel, Python 3.14](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/matrix.json) | 3.14.0 | 2.13.0+cpu | 46 examples and 511 tests passed |
| [Same wheel, newer Torch](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/matrix.json) | 3.13.18 | 2.14.1+cpu and 2.15.0+cpu | 46 examples and 513 tests passed in each environment |
| [Same wheel, Python 3.15](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/matrix.json) | 3.15.0 | 2.15.0+cpu | 46 examples and 506 tests passed |
| [Same wheel, minimum versions on Linux x86-64](https://github.com/turian/torch2fmodel/actions/runs/51882931098/attempts/1) | 3.11.14 | 2.8.0+cpu | The tests passed with TorchMetrics 1.7.0, and three of the test files also passed without it |
| [Same wheel on macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torch2fmodel/actions/runs/51882931098/attempts/1) | 3.12.12 | 2.13.0 on macOS, 2.13.0+cpu elsewhere | Installation and CPU smoke tests passed |

The installed wheel test counts include the metrics extra and exclude
skips and the three expected failures. The last two rows ran in the qualification
run and checked the wheel's digest first.
[The same workflow](https://github.com/turian/torch2fmodel/actions/workflows/platform-smoke.yml)
also tests builds of `main`, which are not the published files. We installed
the source archive [on a separate Linux worker](https://modal.com/apps/turian/main/ap-FqX2ePy2AJtE2qyx6B5KxA)
with Python 3.12.12 and Torch 2.13.0, where the same 46 examples passed.
In the [separate CPU ODAQ replay](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/odaq.json),
scalar and batch scores agreed exactly across 210 trials. All 194 distinct
pairs used fresh McGill comparisons.

## CUDA

The [installed wheel sweep](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/cuda.json)
used Python 3.12.3 and NVIDIA driver 620.70.10. Each GPU passed 182 SASSEC
pairs and six traces. In frozen cases A, B and C the first differing decision
occurred at frame 85, band 101. Cases D and E passed. The last column counts
raw gradient coordinates outside tolerance on the sustained signal.

| GPU and compute capability | Torch | CUDA | Failed out of 131,072 |
| --- | --- | --- | ---: |
| T4 (7.5), A10 (8.6), L40S (8.9), H200 (9.0) | 2.13.0+cu126 | 12.6 | 41,954 |
| A100-SXM4-40GB (8.0) | 2.13.0+cu126 | 12.6 | 46,720 |
| Advisory B300 (10.3) | 2.14.1+cu130 | 13.0 | 41,954 |
| B200 (10.0), RTX PRO 6000 Blackwell Server Edition (12.0) | 2.14.1+cu130 | 13.0 | 46,720 |

The count does not identify a GPU model. The L40S and the B200 swapped counts
between 0.9.6 and 0.9.7.

On two L40S (8.9) with the same Python and driver, Torch 2.14.1+cu130
and TorchMetrics 1.9.0, [all 18 device tests passed without skips](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/cuda.json).
We have no driver minimum from this wheel.

We [traced these disagreements](../experiments/cuda/decisions.md) on the 0.9.5
wheel. The changed detector signs had zero probability and step contributions,
and the forward scores stayed within their limits against McGill. That replay
also rejected a planted twice-budget change in each field. We have not
repeated it on 0.9.7.

<a id="which-published-results-are-wrong-in-096"></a>

## Which published results are wrong in 0.9.7?

The cases that we listed for [0.9.6](https://github.com/turian/torch2fmodel/blob/v0.9.7/docs/support-matrix.md#which-published-results-are-wrong-in-096)
are corrected in 0.9.7 or raise an error there, except for the CUDA gradients
and the limits below.

**Corrected in 0.9.8**

- **Gradients where two values tie.** An estimate that repeats every 1,024
  samples, or nearly equals its reference, makes the score compare two values that
  differ only by rounding. In 0.9.7 and earlier,
  [rounding then chooses the gradient](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient).
  Moving each power value by at most two rounding units changed over 13,000 of
  32,768 gradient samples on CPU. This is also why all eight GPUs disagree with the
  CPU in the [table above](#cuda), and why the sign of a level difference differs in
  frozen cases A, B and C. The scores are right. In 0.9.8 we
  [treat such values as tied](https://github.com/turian/torch2fmodel/pull/694).

**Still present in 0.9.8**

- **A function that `torch.func.vjp` returns.** Before PyTorch 2.12 we refuse a
  [compiled Jacobian](../README.md#waveform-gradients). We cannot catch such a
  function when it was made outside `torch.compile` and then runs inside it. Its
  result can be all zeros.
- **Derivatives of internal functions.** Some
  [remain wrong at extreme magnitudes](../README.md#waveform-gradients). They are
  outside the public API.
- **Ranks out of step.** With `dist_sync_on_step=True` we raise an error when ranks
  call `forward()` differently, but [it can come one step late](https://github.com/turian/torch2fmodel/pull/626).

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
