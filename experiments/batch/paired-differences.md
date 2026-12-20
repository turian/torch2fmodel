# Can CPU and CUDA agree on a slope near a tie?

We restored coordinatewise agreement on eleven synthetic inputs on A100
and B200 by changing the local slopes selected in backward. **We keep the
prototype outside the package.** It changed some derivatives on both
devices, took about 2.5 times as long in the instrumented public call and
left the [hop-periodic discontinuity](https://github.com/turian/torch2fmodel/issues/335#issuecomment-7782446647)
intact. The native [0.9.5 failures](../cuda/decisions.md) still stand.

## Which decisions did we change?

We call the installed scorer on each device without sharing signs. We
preserve native forward values while separately estimating three slopes.
We introduce no near-zero tolerance.

1. **Envelope change.** The sign of a change in nonnegative excitation
   survives a strictly increasing power. For adjacent frames we use
   `|Fa|² − |Fb|² = Re(F(a+b) conj(F(a−b)))` with the calibrated window.
   We propagate the difference through band grouping, the existing power
   floor and spreading. We use `expm1(p log1p(Δx/y)) y^p` for a power
   difference when the two positive bases are within a factor of two.
   Outside this interval we subtract the powered values directly.
   In exact arithmetic a symmetric Hann window preserves the power
   spectrum under signed reversal. In the sustained fixture we found three exact signed reversals of
   the preceding window, at frames 18 and 55 on the left and 26 on
   the right. We assign a zero slope
   there. Changing one interior sample by one representable step must
   defeat the equality check.
2. **Temporal maximum.** The gap between filtered and instantaneous
   excitation follows `G[n] = retention × (G[n−1] − ΔEs[n])` from zero
   initial state. This separates the two choices when the rounded filtered
   value has become indistinguishable from a repeated excitation.
3. **Modulation difference.** We track differences of smoothed changes
   `ΔC` and averages `ΔA` between test and reference through their linear
   recurrences. For `M = 0.3 C / (0.3 + A)` we obtain
   `ΔM = 0.3 (ΔC (0.3 + Aref) − Cref ΔA) / ((0.3 + Aref) (0.3 + Atest))`.
   We compare the reconstructed `Mref + ΔM` to `Mref` after binary64
   rounding. This choice can discard a real sub-resolution difference.
   A sign taken directly from the numerator also restored sustained
   agreement on an exploratory A100 but changed 3,926 CPU signs.
   Rounding once at the reference resolution changed 54 in a separate
   A100 run.

The identities apply to real numbers. Our evaluations still round and the
computed window need not be exactly symmetric. The choice of reference
resolution is experimental. Agreement cannot certify the correct
derivative of a rounded implementation.

## What did the probe distinguish?

We compared CPU scalar and CUDA batch first derivatives of AvgModDiff1B,
ADBB and raw score against `1e-10 + 1e-6 × |CPU derivative|` at every
PCM-count coordinate of lane zero. We measured no misses with all
interventions. For tones we also checked raw derivatives after multiplying
by 32,768 for normalized input units. Every arm of the main comparison
preserved native features, raw and clipped scores bitwise on its own device.

| Native raw-gradient misses in PCM counts | A100 | B200 |
| --- | ---: | ---: |
| Sustained | 46,720 | 41,954 |
| 750 Hz | 3,076 | 5,038 |
| 750 Hz with +1e-12 and −1e-12 noise | 9,035 / 2,818 | 10,742 / 2,818 |
| 187.5 Hz | 4,338 | 3,561 |
| 187.5 Hz with +1e-12 and −1e-12 noise | 2,929 / 1,312 | 3,237 / 3,483 |
| Asymmetric and all three 751 Hz controls | 0 | 0 |

On sustained, omitting only the envelope intervention restored 6,058 and
6,068 raw misses respectively. Omitting the modulation intervention restored
43,721 and 38,951. Omitting the temporal intervention on the unperturbed
750 Hz case restored all 3,076 and 5,038 misses. Removing all hooks
reproduced the original gradients bitwise on both fixtures.

The asymmetric and 751 Hz controls preserved the native gradients bitwise.
The perturbed 750 Hz cases did change. On A100 the positive perturbation
changed 14,193 CPU and 12,329 CUDA raw coordinates beyond the comparison
budget. The cosine between gradients at zero and positive perturbation
remained about 0.111. The two opposite perturbations gave −0.968. This
is evidence against claiming a continuous training gradient.

## Execution and cost

We used [the measured harness](https://github.com/turian/torch2fmodel/commit/77148f932a50fc6dfc413c5316db5e6fdfb4b721)
with [PyPI 0.9.5](https://pypi.org/project/torch2fmodel/0.9.5/#files)
(`2989e0cf7995253ff23c9b40abcc4ab5854bfa5f2ab65affb3e8aefc470c93f2`),
one Torch thread and the [pinned CUDA images](../cuda/modal_wheel.py).
For replay, install that wheel in an isolated environment, keep the
`experiments/batch`, `experiments/first-slice` and `experiments/six-pairs`
trees together, and run outside the checkout on a single GPU.

~~~sh
python -I -u "$checkout/experiments/batch/check_paired_differences.py"
~~~

We measured one 65,536-sample stereo pair through `two_f_model`, forward
and backward including hooks, after one warm-up. Times are medians of
three synchronized measurements in milliseconds.

| Worker | Torch | CPU native → probe | GPU native → probe | Modal app and sandbox |
| --- | --- | ---: | ---: | --- |
| A100-SXM4-40GB | 2.13.0+cu126 | 199 → 499 | 125 → 311 | `ap-gHkB42pOvbRYSaGlZJ5X27`, `sb-3cjJ9fJsuKP5nqgGA5brGA` |
| B200 | 2.14.1+cu130 | 135 → 341 | 88 → 223 | `ap-C9YGZud6yex7zTGAX1FPNp`, `sb-gcanBAImRVF8Dpd1dT0ZOG` |

On each GPU, peak additional Torch allocations over the pre-call baseline
went from 69,409,280 to 70,023,168 bytes. We limit extra spectral work to
two adjacent pairs per tile. The probe repeats parts of the calculation
and patches Python methods process-wide for a single call. These timings
include that overhead. We have measured only the first active, longest
lane in these fixtures, with default chunking and first-order reverse mode.
We have no qualification for other lanes, higher derivatives, concurrent
calls, recorded audio or training utility.
