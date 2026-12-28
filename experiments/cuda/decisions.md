# Do CUDA branch and gradient differences change the reported features?

## Predictions fixed before the replay

We compare the [0.9.5 PyPI wheel](https://pypi.org/project/torch2fmodel/0.9.5/#files)
(`2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2`)
with the pinned McGill v1r0 observations for
[the frozen stereo cases](../mcgill-reference/frozen-challenge/runs.json)
and [the sustained signal](../first-slice/results/mcgill-trace-49228900211.json).
We use one five-lane batch in A–E order and the two-lane sustained and
late-identity batch, float64 with 16-frame chunks. We expect A–C to
disagree in the sign of the level difference at frame 85, band 101, while
D and E serve as controls. We predict that none of those disagreements
changes the pooled detection decision or breaches the absolute limits of
1e-8 for AvgModDiff1B, 1e-9 for ADBB and 4e-8 each for raw and clipped
scores. We reject a planted twice-budget change in each field.

We compare the sustained gradients coordinate by coordinate at
`1e-10 + 1e-6 × abs(scalar)`. We predict that substituting the scalar
absolute-value signs for both the test envelope and the modulation
difference restores the raw gradient within budget with identical forward
values. We track the same right-channel coordinates 37895 and 26605 across
arms. We record reference sign changes separately because that stream is
detached. We keep the strict sign and gradient verdicts independent of
the forward verdict.

We plan one five-minute worker per release GPU profile (T4, A10,
A100-40GB, L40S, H200, B200, RTX-PRO-6000 and advisory B300). We use the
existing pinned CUDA images, stop for unexpected results before extending
the sweep, and keep unavailable devices unmeasured. We treat these probes
as diagnostics and leave the release gate unchanged.

## What changed on 0.9.5?

All eight CUDA runs met the forward budgets against McGill v1r0. **Strict
detector signs and sustained samplewise gradients failed on every device.**
We keep those failures in the qualification record. A score within budget
does not ensure an identical local derivative.

We used [the frozen protocol](https://github.com/turian/torch2fmodel/commit/8672402cdcf45793f88c380cc13983d5115fe553)
and [this harness](https://github.com/turian/torch2fmodel/commit/44b06b6e460b08fc183e7c8a239e3d1ca7e1c8fe). The [run ledger](https://github.com/turian/torchzimtohrli/issues/229#issuecomment-7890527064)
records the devices, including an A100 80 GB PCIe supplied for the 40 GB
request. We measured T4, A10G, A100, L40S and H200 on Torch 2.13.0+cu126,
and B200, RTX PRO 6000 and advisory B300 on 2.14.1+cu130. All used Linux
x86-64, Python 3.12.3 and one Torch thread. We report the largest absolute
differences, rounded up, over the listed cases and devices. For the sustained
clip we clamp the archived raw score to [0, 100] to obtain the clipped
expectation. All scores here are interior.

| CUDA batch vs McGill | AvgModDiff1B | ADBB | Raw | Clipped |
| --- | ---: | ---: | ---: | ---: |
| A–C | 5.33e-15 | 0 | 0 | 0 |
| D–E | 1.07e-14 | 4.45e-16 | 1.43e-14 | 1.43e-14 |
| Sustained | 4.31e-18 | 4.45e-16 | 1.43e-14 | 1.43e-14 |

Each CUDA run differed from CPU scalar at 27 sign decisions per case
in A–C. Of these, 19 changed the positive test selecting the detector
exponent. At all 81 changed coordinates the probability and step
contributions were zero on both devices. The positive-level test,
truncated dB, pooling winners and detection mask agreed throughout.
D–E and the CPU batch controls had no decision differences.

In A, zero-based frame 85, channel 0, band 101, both CPU excitations
were `0x1.0b3f343fc7720p+0`. CUDA had the same reference and an adjacent
test operand `0x1.0b3f343fc771fp+0`. Both detectors returned zero on
the CPU pair and `0x1.1p-50` dB on the CUDA pair. This first split
precedes detection. We also observed device-dependent detector arithmetic.
Among the 81 sign disagreements, replaying the CPU operands on CUDA
changed 15 signs, and replaying CUDA operands on CPU changed 21. These
counts may overlap. For example, the CPU pair in A at (111, 1, 3)
gave zero on CPU and `0x1p-49` dB on CUDA. We have not isolated the
earliest operation upstream of the first split.

## What explains the sustained gradient differences?

We counted raw-gradient coordinates outside budget out of 131,072 in
each run. The two groups describe observations. Host CPU and GPU
configuration can both vary.

| Signs used in batch backward | A10G, A100, L40S | T4, H200, B200, B300, RTX PRO 6000 |
| --- | ---: | ---: |
| Native | 46,720 | 41,954 |
| Native through custom backward | 46,720 | 41,954 |
| CPU test envelope only | 43,721 | 38,952 |
| CPU modulation difference only | 6,058 | 6,070 |
| Both | 0 | 0 |
| Native restored | 46,720 | 41,954 |

The test envelope changed sign at 188 or 169 sites respectively, as did
the detached reference envelope. Only the test stream carries a gradient.
Modulation differences changed sign at 64 sites in each group. At the
first A100 test-envelope split (18, 0, 0) the scalar value was −2⁻⁵² and
the CUDA value zero. The first modulation split (21, 0, 86) went from
zero to 2⁻⁶⁷. For each arm we held the observed forward operands and all
four outputs fixed bitwise. The native-sign and restored controls recovered
the original gradients bitwise. Substituting both signs reduced the maximum
absolute raw residual from 2.63e-6 to below 2.70e-17. AvgModDiff1B went
from 46,811 or 42,131 failed coordinates to zero. ADBB stayed within
budget and its gradients stayed bitwise fixed across arms.

At right-channel samples 37,895 and 26,605 we measured zero for the CPU
scalar and all CUDA arms. The [historical CPU](../batch/tied-gradients.md)
worst samples therefore cannot distinguish these arms. The largest native
errors now occurred on the left at samples 55,682 and 55,962 respectively.
We also ran the current CPU `--expect-agreement` command from that study
on the PyPI wheel with Torch 2.13.0+cu126. All six arms agreed exactly
with CPU scalar and we observed zero sign changes.

Separately we reproduced the [hop-periodic perturbation](https://github.com/turian/torch2fmodel/issues/335#issuecomment-7782446647)
on CPU and CUDA. At 750 Hz, a relative perturbation of scale 1e-12 with
seed 3 gave a gradient cosine of 0.111 while the log-gain derivatives
rounded to 0.4810. The 751 Hz control gave cosine 1.000 at this precision.
This comparison measures sensitivity near an absolute-value kink. It
cannot establish a training effect or uniquely select a derivative.

## Does 0.9.6 differ, and is the CPU gradient the right answer?

The [0.9.6 record](https://github.com/turian/verify2fmodel/blob/v0.9.6/results/torch2fmodel/0.9.6/cuda.json)
fails the same way on all eight GPUs. **The tolerance is not merely too tight.** The
largest error is 46% to 59% of the largest scalar gradient, and at that sample
the two gradients point in opposite directions. Neither is zero there. The record does
not count exact zeros elsewhere.

| Failed samples | GPUs | Largest error | Scalar CPU there | CUDA there | Scalar CPU peak | CUDA peak |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 41,954 | T4, A10, H200, B200, B300 | 2.21e-6 | -6.21e-7 | 1.59e-6 | 4.862e-6 | 4.964e-6 |
| 46,720 | A100, L40S, RTX PRO 6000 | 2.62e-6 | 9.64e-7 | -1.66e-6 | 4.469e-6 | 4.964e-6 |

**The scalar CPU gradient also disagrees with itself between runs.** Its peak differs
by 3.9e-7 between the two groups, thousands of times the tolerance, with one wheel.
The CUDA peak is the same number in all eight runs. Each group contains both Torch
builds, and from 0.9.5 to 0.9.6 the A10 and the RTX PRO 6000 changed groups. So
the count follows the scalar run and not the GPU model. We suspect the
host CPU's instruction set, which the record does not name.

This signal is a hard case by construction. The test differs from the reference
only in the first 1,024 left samples. Afterwards the two modulation patterns
converge until their difference is rounding noise (0 on one device and 2⁻⁶⁷ on the
other), and the score takes its absolute value. The sign of that noise decides the
local slope. The release check therefore measures agreement between two
rounding choices here, and does not show which gradient is correct. It
still limits the error and requires a changed sign to explain it, and
the gradient check on signals without such ties passed on all eight GPUs with zero
failures. We keep the `FAIL` and the tolerance.

**What this means for users:** where an estimate nearly equals its reference, or
repeats from frame to frame, do not rely on individual gradient samples on any device.
We have not repeated the sign replacement above since 0.9.5.

## What changed after 0.9.7?

The sign replacement showed that rounding alone chose the gradient. We now treat two
values within 2⁻⁴⁰ of each other as [tied on every device](https://github.com/turian/torch2fmodel/pull/694).
A tied absolute value has a zero derivative, a tied maximum gives each side half, and a
tied level difference is exactly zero. On a development wheel all eight GPUs passed the
sustained gradient with zero failed coordinates and all five frozen cases, and so did the
[published 0.9.8 wheel](https://github.com/turian/verify2fmodel/blob/v0.9.8/results/torch2fmodel/0.9.8/cuda.json). The signs in
the envelope change and the modulation difference still differ between devices, and they
no longer reach the gradient.

## Replay

From the measured checkout with Modal 1.7.0 and a funded allocation,
set `gpu` to a requested name in the ledger and `wheel` to the downloaded
PyPI file. Each invocation runs one diagnostic. The launcher selects the
pinned image for the requested device.

~~~sh
python3 experiments/cuda/modal_wheel.py --gpu "$gpu" --wheel "$wheel" \
  --sha256 2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2 \
  --commit 44b06b6e460b08fc183e7c8a239e3d1ca7e1c8fe --run --diagnose-decisions
~~~

The diagnostic rejects out-of-budget forward changes, including four
planted changes, and checks the intervention controls. We read the
strict disagreements from `DETECTION_CENSUS` and `INTERVENTION`.
The completion marker only records completion of the diagnostic. For
qualification we still run the [release command](README.md) separately.
