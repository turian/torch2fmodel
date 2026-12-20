# Where did we test torch2fmodel 0.9.5?

**Use the reference CPU environment for numerical comparisons.** On CUDA
we matched the 182 published SASSEC targets, but all eight devices failed the strict
branch and sustained gradient checks. We qualify only the configurations
and comparisons below. Other combinations remain unmeasured.

We recorded [this release](https://github.com/turian/torch2fmodel/releases/tag/v0.9.5)
in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/v0.9.5/results/torch2fmodel/0.9.5).
The wheel SHA-256 was `2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2`.
The [published metadata](https://github.com/turian/torch2fmodel/blob/v0.9.5/pyproject.toml)
allows Python ≥3.11, Torch ≥2.8 and optional TorchMetrics ≥1.7.
Torch wheel availability depends on the interpreter and platform.

**Python 3.15 warning.** We observed a [worker-thread crash](https://github.com/turian/torch2fmodel/issues/330)
on Linux with Python 3.15.0 and Torch 2.13.0+cpu on 0.9.1.
The 317 passing tests below do not establish worker safety. A separate
[development build](https://github.com/turian/torch2fmodel/pull/515)
passed the [waveform tests on 3.15.0 with Torch 2.15.0+cpu](https://github.com/turian/torch2fmodel/actions/runs/50651598913/job/156294283939).

## CPU

| Evidence | CPython | Torch | Result |
| --- | --- | --- | --- |
| [Reference Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/evidence.json) | 3.12.12 | 2.13.0+cpu | 182 SASSEC pairs, six traces, five frozen cases and both samplewise gradient fixtures passed |
| [Installed wheel on Linux x86-64](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/matrix.json) | 3.11.14, 3.12.12, 3.13.9, 3.14.0, 3.15.0 | 2.13.0+cpu | 35 examples each, 321 tests passed per environment through 3.14 and 317 on 3.15 |
| [Same wheel](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/matrix.json) | 3.13.18 | 2.15.0+cpu | 35 examples and 321 tests passed |
| [Linux x86-64 minimum versions](https://github.com/turian/torch2fmodel/actions/runs/50551325540/job/155980946038) | 3.11.14 | 2.8.0+cpu | Installation and smoke tests passed with and without TorchMetrics 1.7.0 |
| [macOS arm64, Windows x86-64 and Linux arm64](https://github.com/turian/torch2fmodel/actions/runs/50551325540) | 3.12.12 | 2.13.0 on macOS, 2.13.0+cpu elsewhere | Installation and CPU smoke tests passed |

The installed wheel test counts include the metrics extra and exclude
skips and expected failures. The last two rows used a [separate CI build](https://github.com/turian/torch2fmodel/commit/f555f3b46ffafcad22e1dc1a0347018396e4ee42).
In the [separate CPU ODAQ replay](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/odaq.json)
on Python 3.13.5 and Torch 2.13.0+cpu, scalar and batch scores agreed
exactly across 210 trials. All 194 distinct pairs used fresh McGill comparisons.

## CUDA

The [installed wheel sweep](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/cuda.json)
used Python 3.12.3 and NVIDIA driver 620.70.10. Each GPU passed 182 SASSEC
pairs and six traces. In frozen cases A, B and C the first differing decision
occurred at frame 85, band 101. The last column counts raw gradient
coordinates outside tolerance on the sustained signal.

| GPU and compute capability | Torch | CUDA | Failed out of 131,072 |
| --- | --- | --- | ---: |
| T4 (7.5), H200 (9.0) | 2.13.0+cu126 | 12.6 | 41,954 |
| A10G (8.6), A100-SXM4-40GB (8.0), L40S (8.9) | 2.13.0+cu126 | 12.6 | 46,720 |
| B200 (10.0), RTX PRO 6000 Blackwell Server Edition (12.0), advisory B300 (10.3) | 2.14.1+cu130 | 13.0 | 41,954 |

On [two L4s](https://github.com/turian/verify2fmodel/blob/v0.9.5/results/torch2fmodel/0.9.5/cuda.json#L2458)
(8.9) with the same Python and driver, Torch 2.14.1+cu130
and TorchMetrics 1.9.0, [all 16 device tests passed without skips](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7880045496).
We have no driver minimum or two-L40S result from this wheel.

## What remains for 1.0?

We separate the [1.0 checks](https://github.com/turian/torch2fmodel/issues/514)
from the [proposed expansion](https://github.com/turian/torch2fmodel/issues/397).
No row above qualifies a new artifact.

1. **Before publication**, check the dependency limits in both archives.
   Check the installed API and examples and document the limits of training use.
   Repeat the minimum, Linux CPU and cross-platform installs, including
   a worker-thread operation and scoring on Python 3.15 with Torch ≥2.15.
   For each claimed GPU, record the actual model, memory, compute capability,
   driver and Torch build. Repeat the reference comparisons, changed-input
   controls and device isolation on the proposed wheel. Review each divergence
   before freezing the supported numerical behavior.
2. **After separately approved publication**, download both files from PyPI,
   match the reviewed digests, install outside the checkout and repeat the
   dependency, module-origin and public example checks. The [0.9.5 reinstall](https://github.com/turian/torch2fmodel/issues/141#issuecomment-7881192576)
   covers CPU. Fresh PyPI GPU installs on T4, L40S and RTX PRO 6000, and
   two-L40S isolation during qualification, remain proposed coverage.
