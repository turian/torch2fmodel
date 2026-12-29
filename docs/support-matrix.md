# Where did we test torch2fmodel 0.9.10?

**Use the reference CPU environment for numerical comparisons.** On CUDA all
eight devices matched the 182 published SASSEC targets and, as in 0.9.8 and 0.9.9, passed the
strict branch and sustained gradient checks. That covers three gradients on two
signals. We qualify only the configurations and comparisons below. Other
combinations remain unmeasured.

We recorded [this release](https://github.com/turian/torch2fmodel/releases/tag/v0.9.10)
in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10).
The wheel SHA-256 is `9508cc2b896331eda92bcaf647b231415344baa7fc3f64e55c08efab65e41f6a`
and the source archive SHA-256 is `5755b4be41c10acf4086fbc68381d180878115a498c4fc2d9bdeae5f4ae325f3`.
On 29 December 2026 the digests that PyPI lists for its
[two files](https://pypi.org/project/torch2fmodel/0.9.10/#files) matched these.
The [published metadata](https://github.com/turian/torch2fmodel/blob/v0.9.10/pyproject.toml)
allows Python ≥3.11, Torch ≥2.8 and optional TorchMetrics ≥1.7. On Python
3.15 and later it requires Torch ≥2.15, because earlier builds can
[crash in a worker thread](https://github.com/turian/torch2fmodel/issues/330).
Torch wheel availability depends on the interpreter and platform.
The [0.9.9 results](https://github.com/turian/torch2fmodel/blob/v0.9.10/docs/support-matrix.md)
stay with the 0.9.10 tag.

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Reference Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/evidence.json) | 3.12.12 | 2.13.0+cpu | 182 SASSEC pairs, six traces, five frozen cases and both samplewise gradient fixtures passed |
| [Installed wheel on Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/matrix.json) | 3.11.14, 3.12.12, 3.13.9 | 2.13.0+cpu | 49 examples and 578 tests passed in each environment |
| [Same wheel, Python 3.14](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/matrix.json) | 3.14.0 | 2.13.0+cpu | 49 examples and 576 tests passed |
| [Same wheel, newer Torch](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/matrix.json) | 3.13.18 | 2.14.1+cpu and 2.15.0+cpu | 49 examples and 578 tests passed in each environment |
| [Same wheel, Python 3.15](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/matrix.json) | 3.15.0 | 2.15.0+cpu | 49 examples and 566 tests passed |
| [Same wheel, minimum versions on Linux x86-64](https://github.com/turian/torch2fmodel/actions/runs/52430193432/attempts/1) | 3.11.14 | 2.8.0+cpu | The tests passed with TorchMetrics 1.7.0, and three of the test files also passed without it |
| [Same wheel on macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torch2fmodel/actions/runs/52430193432/attempts/1) | 3.12.12 | 2.13.0 on macOS, 2.13.0+cpu elsewhere | Installation and CPU smoke tests passed |

The installed wheel test counts include the metrics extra and exclude
skips and the three expected failures. The last two rows ran in the qualification
run and checked the wheel's digest first.
[The same workflow](https://github.com/turian/torch2fmodel/actions/workflows/platform-smoke.yml)
also tests builds of `main`, which are not the published files. We installed
the source archive [on a separate Linux worker](https://modal.com/apps/turian/main/ap-i59YGgjbVq1c3IukTixbLi)
with Python 3.12.12 and Torch 2.13.0, where the same 49 examples passed.
In the [separate CPU ODAQ replay](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/odaq.json),
scalar and batch scores agreed exactly across 210 trials. Of the 194 distinct
pairs, four ran fresh through McGill's program. For the other 190 we reused its
[saved answers](release.md#qualify-once-on-reviewed-torch-main).

## CUDA

The [installed wheel sweep](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/cuda.json)
used Python 3.12.3 and NVIDIA driver 620.70.10. Each GPU passed 182 SASSEC pairs, six traces and all five frozen cases
in one complete run, on the first attempt. An [earlier run was interrupted](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10#did-the-gpus-agree-with-the-cpu)
and does not count. The last column counts
raw gradient coordinates outside tolerance on the sustained signal.

| GPU and compute capability | Torch | CUDA | Failed out of 131,072 |
| --- | --- | --- | ---: |
| T4 (7.5), A100-SXM4-40GB (8.0), A10 (8.6), L40S (8.9), H200 (9.0) | 2.13.0+cu126 | 12.6 | 0 |
| B200 (10.0), advisory B300 (10.3), RTX PRO 6000 Blackwell Server Edition (12.0) | 2.14.1+cu130 | 13.0 | 0 |

This L40S reported 50,921,144,320 bytes of memory, and all our earlier ones 47,719,186,432. We
do not know why. Its results equal those of the L40S in 0.9.9. The verifier's reader accepts the new size
for 0.9.10 only.

In 0.9.7 every one of these GPUs failed 41,954 or 46,720 coordinates and frozen
cases A, B and C. The tolerance did not change. The devices still round
differently, and on the sustained signal some almost equal values
[get another sign than on the CPU](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10#did-the-gpus-agree-with-the-cpu).
Since 0.9.8 those signs no longer reach the gradient. We
[traced the disagreements](../experiments/cuda/decisions.md) on the 0.9.5 wheel.

**A pass here does not cover other signals.** We compared three gradients, on a
sustained and an asymmetric signal. A real difference close to the limit for a tie
(2⁻⁴⁰ of the values' size) can fall on either side of it on two devices, which can then
return different gradients. We did not measure how close these signals come to it.

On two L40S (8.9) with the same Python and driver, Torch 2.14.1+cu130
and TorchMetrics 1.9.0, [all 18 device tests passed without skips](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/cuda.json).
We have no driver minimum from this wheel.

After publication we installed the package from PyPI with the newest dependencies, which
brought Torch 2.16.0. The CUDA metric tests passed on one
[T4](https://modal.com/apps/turian/main/ap-Opve42U3yBDc0765ixm8dW), one
[L40S](https://modal.com/apps/turian/main/ap-kTKa7glVhlAqrGvo5GW6kk) and one
[RTX PRO 6000](https://modal.com/apps/turian/main/ap-RMYUJX2AZzmU8RsXl1jX39). We did not repeat
the comparisons above there.

<a id="which-published-results-are-wrong-in-096"></a>
<a id="which-published-results-are-wrong-in-097"></a>
<a id="which-published-results-are-wrong-in-098"></a>
<a id="which-published-results-are-wrong-in-099"></a>

## Which published results are wrong in 0.9.10?

We know of no wrong result in 0.9.9 that 0.9.10 corrects. Below are the faults of earlier
versions and the limits that remain. The
[0.9.9 list](https://github.com/turian/torch2fmodel/blob/v0.9.10/docs/support-matrix.md#which-published-results-are-wrong-in-099)
links to the older ones.

**Wrong in 0.9.8 and earlier**

- **Metrics copied inside `torch.func.functionalize`.** `copy.deepcopy(metric)`,
  `metric.clone()` and `metric.state_dict()` there
  [hold arbitrary totals](https://github.com/turian/torch2fmodel/issues/699), usually
  without an error. Copy the metric outside it. Since 0.9.9 these copies are right, apart from
  [one rare kind of subclass](../README.md#waveform-gradients).
- **Scores inside `torch.func.functionalize`.** `two_f_model` and
  `two_f_model_details` [raise a PyTorch error](https://github.com/turian/torch2fmodel/issues/705)
  there for any clip with active frames. Score outside it, or use `TwoFModel`. Since 0.9.9 we score
  plain waveforms there.

**Wrong in 0.9.7 and earlier**

- **Gradients where two values tie.** An estimate that repeats every 1,024
  samples, or nearly equals its reference, makes the score compare two values that
  differ only by rounding. In 0.9.7 and earlier,
  [rounding then chooses the gradient](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md#torch2fmodel-lets-rounding-choose-a-gradient).
  Moving each power value by at most two rounding units changed over 13,000 of
  32,768 gradient samples on CPU. This is also why all eight GPUs disagreed with the
  CPU in 0.9.7, and why the sign of a level difference differed in
  frozen cases A, B and C. The scores are right. In 0.9.8 we
  [treat such values as tied](https://github.com/turian/torch2fmodel/pull/694).

**Still present in 0.9.10**

- **A function that `torch.func.vjp` returns.** Before PyTorch 2.12 we refuse a
  [compiled Jacobian](../README.md#waveform-gradients). We cannot catch such a
  function when it was made outside `torch.compile` and then runs inside it. Its
  result can be all zeros.
- **Derivatives of internal functions.** Some
  [remain wrong at extreme magnitudes](../README.md#waveform-gradients). They are
  outside the public API.
- **Ranks out of step.** With `dist_sync_on_step=True` we raise an error when ranks
  call `forward()` differently, but [it can come one step late](https://github.com/turian/torch2fmodel/pull/626).
- **Copies that TorchMetrics makes itself.** Indexing a `MetricCollection` that shares totals
  between equal metrics, or calling its `items()` or `values()`, still
  [copies them wrongly](../README.md#waveform-gradients) inside `torch.func.functionalize`. Do that
  outside it.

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
