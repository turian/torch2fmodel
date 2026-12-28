# torch2fmodel

Score degraded audio against an aligned 48 kHz reference in PyTorch.
torch2fmodel returns one predicted quality score per clip, clipped to 0–100.
When frames are retained, higher scores indicate better predicted quality
(`higher_is_better=True`). We support mono and stereo, `float64` CPU and CUDA
batches, and experimental, branch-conditioned local waveform gradients with
respect to the estimate.

**We match McGill's program, its limits included, and fix only plain faults such as crashes.** One of the
two features skips the first 0.512 s, so from 0.9.9 on we give a `ShortClipWarning` below 2 seconds. Sound
above 18 kHz does not count. Reversed polarity, noise before the reference's first sound or after its last, very quiet
audio, and anything against a silent reference can score 100. The README lists
[the good, the bad and the ugly](https://github.com/turian/torch2fmodel#readme).

A program that turns warnings into errors now stops on such a short clip. To silence the warning, call
`warnings.filterwarnings("ignore", category=torch2fmodel.ShortClipWarning)`.

**In 0.9.9, a `TwoFModel` copied inside `torch.func.functionalize` keeps the right
totals.** Up to 0.9.8, `copy.deepcopy(metric)`, `metric.clone()` and
`metric.state_dict()` held arbitrary totals there, usually without an error. If a metric
subclass replaces our state, a copy there raises `RuntimeError`, apart from
[one rare case](https://github.com/turian/torch2fmodel/blob/main/README.md#waveform-gradients).
`two_f_model` and `two_f_model_details` now score plain waveforms there too.
Ordinary calls return the scores and gradients of 0.9.8.

**Since 0.9.8, rounding no longer decides a gradient where two values tie.** With the
published 0.9.8 wheel, CPU and CUDA gradients agreed on our
sustained test signal on all eight GPUs. A signal whose real differences lie near
the limit for a tie (2⁻⁴⁰ of their size) can still give two devices different
gradients. No score changed. For clean tones a small real change of the signal
can still turn the gradient, as [the README warns](https://github.com/turian/torch2fmodel/blob/main/README.md#waveform-gradients).

**Release 0.9.7 added `require_score()`, `score_or_nan` and `profile` to the
details result.** Releases through 0.9.6 lack them. We continue to pass
the estimate first to `two_f_model(preds, target)` and `TwoFModel`. We use
keyword arguments for `two_f_model_details(reference=target, degraded=preds)`.

**Since 0.9.7, some calls that 0.9.6 accepted raise an error,** because they could return
a wrong result or lose data without one. The main ones are:

- `torch.jit.trace` of the scorer
- before PyTorch 2.12, a compiled `torch.func.jacrev` or `torch.func.vjp` of the score
- loading or merging a metric state whose sum is more than 0.4% above 100 per example
- `update()`, `merge_state()` and `load_state_dict()` between a manual `sync()`
  and `unsync()`
- with `dist_sync_on_step=True`, steps whose ranks are out of step

`load_state_dict()` now raises `RuntimeError` for an invalid state, where 0.9.6
raised `ValueError` or `TypeError`. The README describes the limits of
[gradients](https://github.com/turian/torch2fmodel/blob/main/README.md#waveform-gradients) and
[metrics](https://github.com/turian/torch2fmodel/blob/main/README.md#mixed-precision-distributed-evaluation-and-torchmetrics).

**torch2fmodel 0.9.5 removed the reference-first PCM functions and McGill
internals from the top-level namespace.** Code written for 0.9.4 that calls
`score`, `score_batch`, `features`, `features_batch`, `mcgill_read_plan`,
`score_from_features` or another removed name raises `AttributeError`,
`ImportError` or `TypeError` after the upgrade. `two_f_model` and `TwoFModel`
keep their 0.9.4 signatures. Each call migrates in five steps.

1. Convert PCM counts with `pcm.double() / 32768`, which is exact in `float64`.
2. Pass both signals by keyword to `two_f_model_details(reference=..., degraded=...)`.
3. If you passed `sample_rate=48000`, pass `fs=48_000`.
4. Keep channels joint with `channel_dim=0` for `[channels, samples]` or
   `channel_dim=-2` for `[batch, channels, samples]`. Without `channel_dim`,
   each channel scores as a separate mono clip.
5. Read `.raw`, `.clipped`, `.avg_mod_diff_1b` and `.adb_b` by name. The
   result has six fields, so two-name unpacking such as `raw, clipped = ...`
   raises `ValueError`.

For example, `twof.score(reference_pcm, test_pcm)` becomes
`twof.two_f_model_details(reference=reference_pcm.double() / 32768, degraded=test_pcm.double() / 32768, fs=48_000, channel_dim=0)`.
To defer the change, pin `torch2fmodel==0.9.4`. The
[migration guide](https://github.com/turian/torch2fmodel/blob/main/COMPATIBILITY.md#migrate-from-094-to-095)
maps every removed name.

The scorer implements the
[April 2020 AudioLabs 2f-model recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
for [McGill `PQevalAudio` Basic v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf)
(Kabal, 2002; v2, 2003), which derives from [ITU-R BS.1387-1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf).
[ITU-R BS.1387-2 (2023)](https://www.itu.int/rec/R-REC-BS.1387-2-202305-we/en)
later superseded that recommendation.
[Kastner & Herre (WASPAA 2019)](https://doi.org/10.1109/WASPAA.2019.8937179)
and [Kastner (2024 PhD thesis, §§7.8.1–7.8.3)](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content)
document the model.

We require PyTorch 2.8+ on Python 3.11–3.14 and PyTorch 2.15+ on
Python 3.15 and later. Earlier PyTorch builds can
[crash in a worker thread](https://github.com/turian/torch2fmodel/issues/330)
on Python 3.15, even in a single tensor operation. We check concurrent
scoring with PyTorch 2.13 on Python 3.11–3.14, 2.14.1 and 2.15 on
Python 3.13, and 2.15 on Python 3.15 in Linux CPU CI.

For CUDA,
install a compatible [PyTorch build](https://pytorch.org/get-started/locally/)
first.

```sh
python -m pip install torch2fmodel
# Optional stateful TwoFModel (torchmetrics.Metric, MetricCollection, DDP):
python -m pip install "torch2fmodel[metrics]"
```

[Examples](https://github.com/turian/torch2fmodel#readme) · [Compatibility & migration](https://github.com/turian/torch2fmodel/blob/main/COMPATIBILITY.md) · [Score two WAV files](https://github.com/turian/torch2fmodel#score-two-wav-files) · [verify2fmodel](https://github.com/turian/verify2fmodel) · [Verification releases](https://github.com/turian/verify2fmodel/releases)

## Score a mono tone

All positional tensor scoring uses the PyTorch/TorchMetrics **`(preds, target)`**
convention (predicted/degraded audio first, clean reference second). For raw
scores, features, and reference-activity coverage, use keyword-only
`two_f_model_details(reference=..., degraded=...)`.

```python
import torch
import torch2fmodel as twof

samples = torch.arange(96_000, dtype=torch.float64)
target = (12000 * torch.sin(2 * torch.pi * 440 * samples / 48000)).round() / 32768
preds = (0.7 * target).requires_grad_()
details, coverage = twof.two_f_model_details(
    reference=target, degraded=preds, fs=48_000, return_coverage=True
)
print(details.active_frames, coverage.last_examined_sample)
mean = details.require_score().mean()
print(mean, (preds.double() - target.double()).square().mean(-1))
details.raw.backward()  # Unclipped local waveform gradient with respect to preds.
```

All public scorers use `mcgill_v1r0_audiolabs2020`. The details call
reports the same score with its frame counts. A zero-frame 100 can hide
a loud addition. We withhold the all-pairs mean if any count is zero.
We report the aligned mean squared difference across every pair when
changes during silence matter. It measures physical change without
predicting audibility. [See the two-pair example](https://github.com/turian/torch2fmodel#score-normalized-model-outputs).

## Prepare the inputs

Use aligned tensors of the same shape on the same device. If necessary,
resample both signals together before scoring. `two_f_model`,
`two_f_model_details` and `TwoFModel` require Python integer `fs=48000` and
reject `48000.0`, booleans and NumPy integers.
Pass nonempty, finite `float32` or `float64` waveforms in `[−1, 1]`. We return
one clipped `[0, 100]` score per leading index in `[..., time]`. For joint
stereo, use `channel_dim=-2` on `[..., 2, time]`.

We scale both signals by 32,768 and cap both at 32,767 counts. We round targets
to nearest-even PCM16. Predictions retain fractional counts below saturation.
The score is flat for a prediction sample in `(32767/32768, 1]`, so that sample
receives zero gradient. If your optimizer projects onto the valid range, use
`preds.clamp_(-1, 32767 / 32768)`. The scores are identical to those from
`clamp_(-1, 1)`, and samples at that upper bound keep their inward gradient.
Releases 0.9.2 through 0.9.6 passed an inward gradient here. If you project to
1 and optimize 2f alone, samples that reach 1 stay there.
Spectral power uses a hardcoded
**`L_p = 92 dB SPL`** full-scale sine calibration
([ITU-R BS.1387-1 §2.1.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
[`torch2fmodel/power.py:16`](https://github.com/turian/torch2fmodel/blob/main/torch2fmodel/power.py#L16))
with no gain or loudness normalization, so digital gain directly changes
masking thresholds and scores. Group equal-length clips instead of padding
shorter clips with trailing zeros. Extra trailing zeros can change the
historical end-of-file boundary and frame schedule.

**Check coverage before averaging.** We use `details.require_score()` to
raise `ValueError` if any example retained zero frames. To keep every row,
use `details.score_or_nan` with the mask `details.has_active_reference`.
For replication we record `details.profile`, `details.raw` and
`details.clipped`. A silent, quiet or short reference
can retain no frames and yield 100 even with an audible estimate.
[Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2)
noted this boundary-detection behavior and used a boundary-disabled variant
for dialogue remixing.
[ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67)
permits excluding inactive reference frames. torch2fmodel preserves McGill’s
active `DataBounds=1` profile for reference parity. A valid identity can also
score 100, so filtering out every 100 would discard genuine matches. For an
**active-only** mean, filter both tensors
on `details.has_active_reference` (or `details.active_frames > 0`) before
averaging or calling `TwoFModel.update`. Report the eligible count and total.
For waveform changes we report the aligned mean squared difference on
every pair. Output peaks describe only the level of the prediction.

Even with active frames, the historical score can ignore a long prediction
tail. Clips shorter than 25,600 samples have zero modulation-eligible frames,
leaving only ADBB. Use `details, coverage = twof.two_f_model_details(reference=target, degraded=preds, return_coverage=True)`
to inspect `coverage.last_examined_sample` (zero-based, inclusive, −1 if empty)
and `coverage.unexamined_prediction_energy` (squared normalized samples summed
across channels in the remaining tail).

The `raw` score of such a short clip does not move with the prediction, and its
gradient is correctly zero, while `details.adb_b` is 0 (nothing detected) or −0.5
(every level difference in the detected frames under 1 dB). A reference with no retained
frames gives a constant score and a zero gradient at any length.

For stateful running averages over normalized predictions `preds`, install the
optional extra (`pip install "torch2fmodel[metrics]"`) and create the metric on
the same device with `metric = twof.TwoFModel().to(preds.device)`. We import
`TwoFModel` lazily, so base torch2fmodel works with PyTorch alone. Accessing
`TwoFModel` without `torchmetrics` raises `ModuleNotFoundError` naming
`torch2fmodel[metrics]`. `TwoFModel` subclasses `torchmetrics.Metric` and works
natively inside `torchmetrics.MetricCollection`. Calling the module returns a
differentiable batch mean and accumulates every supplied example without
retaining the backward graph on the metric. Use `update` to accumulate only,
`compute` for the example-weighted mean and `reset` between evaluations.
`compute` synchronizes `float64` `sum_score` and `int64` `total` across an
initialized `torch.distributed` process group, and it returns `NaN` when empty.
While distributed synchronization is active, every `compute()` is a collective.
We call it on all ranks every time, even on ranks without new examples.
A saved state with a sum above 100 per example, or one otherwise invalid, makes
`load_state_dict()` raise `RuntimeError` and leaves the metric's totals unchanged.
After a manual `sync()`, `update()`, `forward()`, `merge_state()` and
`load_state_dict()` raise. With `sync_on_compute=False`, `compute()` then returns
the global mean until `unsync()`.
Metrics with different settings keep separate totals in one `MetricCollection`.
Running states keep `float64` and `int64` precision across module dtype casts,
`.type(...)`, `.set_dtype(...)` and combined device/dtype moves. Keep
`TwoFModel` outside `DistributedDataParallel` (or set `broadcast_buffers=False`
on wrapped modules with buffers) to keep evaluation state independent of model
broadcasts.

Under `torch.utils.checkpoint.checkpoint` (both `use_reentrant=True` and
`use_reentrant=False`), `TwoFModel` skips duplicate accumulation during
backward recomputation for both `forward` and direct `update`. This guard has
three limits. Calls inside a backward hook or custom
`torch.autograd.Function.backward` also skip persistent state updates, although
`forward` still returns the batch mean. Only `forward` and `update` are guarded
inside a checkpointed region, so keep `merge_state`, `reset` and
`load_state_dict` outside it. Saved-tensor reads outside backward are not
caught.

**Errors above 18 kHz or near DC can score 100.** The model analyzes 109 bands
from 80 Hz to 18 kHz. In one test, tones at 18.5 kHz and above scored 100 while
carrying 1.1 dB more power than the whole reference. The same tone at 4 kHz
scored 32.91. A constant offset of 0.3, faded in and out, also scored 100. The
score cannot report hiss above about 18.5 kHz or guide a model to remove it, so
check those regions separately. We measured [one mono reference](https://github.com/turian/torch2fmodel/issues/325)
on macOS arm64, and Linux x86-64 gave the same scores to two decimals, both on
CPU with PyTorch 2.13.0.
The original McGill program [has the same blind spot](https://github.com/turian/torch2fmodel/blob/9c6775cbb1b714d7dafb90c524708ab36187636f/experiments/blind-spots/README.md).
That shows where ours comes from, not that it is acceptable. We make no claim
about audibility.

**A small error can cost far more than its level suggests.** We searched for a
perturbation between 100 Hz and 17 kHz, 45 dB below a synthetic 0.68-second
reference. It lowered McGill's raw score, and ours, from 118.5 for identical
audio to 60.6. Random noise of equal power gave 117.0. On a one-second clip the
same search gave 67.0.

**Stereo and mono polarity blind spot.** PEAQ Basic compares per-channel
magnitude spectra independently, so the scorer cannot detect polarity
inversion. Mono `(-x, x)` and single-channel stereo polarity reversal
(`[x, -x]` against `[x, x]` with `channel_dim=-2`) both achieve a perfect
`100.0` score in torch2fmodel and McGill `PQevalAudio` on active frames. The
stereo prediction still cancels completely to silence under mono downmix
(`preds.mean(0) == 0`). For stereo codecs, spatial rendering or source
separation, pair torch2fmodel with phase-sensitive or interchannel-coherence
checks or losses, such as mono-downmix energy or mid/side losses. The 2f-model
score alone does not catch this failure.

**Memory on CPU.** Beyond PyTorch and your own tensors, a score with its
gradient needs about 27 MiB plus 24.4 MiB per channel-second (clips × channels ×
seconds). Allow 15% extra. For clips shorter than 1.5 seconds, also add 5 MiB per
channel in the batch. Ten seconds of eight stereo clips took 3.6 GiB. Scoring under
`torch.no_grad()` took 244 MiB. If a batch does not fit, split the clips over
several calls, which leaves their scores unchanged.
[Rules, errors and measurements](https://github.com/turian/torch2fmodel/blob/main/docs/performance.md#memory-budget-per-channel-second).
CUDA memory for this version is unmeasured.

**GPU `float64` throttling.** torch2fmodel computes in `float64`. Datacenter
GPUs with a 1:2 theoretical FP64:FP32 arithmetic ratio (such as NVIDIA A100,
H200 and B200, measured on A100 40 GB) accelerate batched scoring. Inference
and consumer GPUs have much lower theoretical FP64:FP32 throughput (1:32 on T4,
1:64 on L4, L40S and consumer RTX 30xx/40xx/50xx GPUs) and may be slower than
CPU. End-to-end scorer throughput on T4, L40S and consumer RTX GPUs is
unmeasured.

**Experimental, branch-conditioned waveform gradients.** Autograd computes
local derivatives with discrete decisions (frame selection, truncation, maxima
and absolute-value signs) held fixed. `two_f_model()` and `TwoFModel` return
clipped `[0, 100]` scores whose gradient is identically zero on the saturation
plateau. For unclipped local gradients, use
`two_f_model_details(reference=target, degraded=preds).raw`.

**A correct local derivative does not make a useful optimization direction.**
Inside a `torch.trunc(signed_db)` cell
([`detection.py:129-133`](https://github.com/turian/torch2fmodel/blob/main/torch2fmodel/detection.py#L129-L133)),
`trunc_db` has zero local derivative, but the `sensitivity` denominator
remains differentiable. Autograd can therefore point opposite to genuine
perceptual improvement.
[`tests/test_gradient_direction.py`](https://github.com/turian/torch2fmodel/blob/main/tests/test_gradient_direction.py)
([issue 333](https://github.com/turian/torch2fmodel/issues/333)) uses an
8,192-sample noise reference attenuated by `-1`, `-3`, `-6` and `-12 dB`. A
`+1 dB` gain step toward the reference raises the score by `> 0.5` points, yet
local finite differences and autograd both report a negative log-gain slope
(`< -1`). From `-6 dB`, 41 steps of `Adam(lr=3e-5)` ascending
`two_f_model(preds, target)` fail to raise the score or move `preds` closer to
the reference. We intentionally preserve the true local derivatives of the
historical formula and do not silently replace `torch.trunc` with a
straight-through estimator. Pair `two_f_model_details(...).raw` with smooth
complementary losses instead of optimizing torch2fmodel standalone.

`torch2fmodel.experimental.two_f_model_details_straight_through` offers that
estimator as an explicit option. It returns the same scores with a surrogate
gradient, which is not the derivative of the score. It arrived in
0.9.7. On 400 held-out FSD50K recordings,
[it raised waveform SNR by only 0.16 dB more than the released gradient](https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/fsd50k.md)
(98.75% interval 0.11 to 0.19), and by 0.06 dB less on MP3, AAC and Opus.
It was not shown to improve a multi-resolution STFT loss either.
In 17% of its runs the 2f score rose while SNR fell, against 9% with the released gradient. We ran no listening test.

For `torch.func` transforms on `two_f_model` and `two_f_model_details`, we
support `grad`, `vjp`, `jacrev` and `hessian`. We do not support
`torch.func.vmap`, and both functions reject `vmap` inputs with a
`RuntimeError`. For per-example gradients, differentiate `.sum()` on a batched
call. The stateful `TwoFModel` module is not a `torch.func` transform target.
Use `two_f_model` or `two_f_model_details` instead. Inside `torch.func.functionalize`,
both score waveforms made outside it as usual and refuse wrapped ones. Call backward
outside it.

Scoring raises `RuntimeError` under `torch.jit.trace`, which would record one
input's frame selection as constants. Releases through 0.9.6 lack this check.

## What we checked

We implement the [April 2020 AudioLabs 2f-model recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
for the historical McGill `PQevalAudio` Basic v1r0 auditory model (Kabal, 2002;
v2, 2003; derived from ITU-R BS.1387-1, superseded by ITU-R BS.1387-2 in 2023)
in native PyTorch `float64`. We combine `AvgModDiff1B` and `ADBB` using
[five fitted coefficients](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
fitted on SASSEC ([Kastner, 2024 PhD thesis, §§7.8.1–7.8.3](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content);
[Torcoli, Kastner & Herre, IEEE/ACM TASLP 2021](https://arxiv.org/abs/2110.11438)).
Scoring needs no model download, MATLAB or Octave.

The [0.9.8 report](https://github.com/turian/verify2fmodel/tree/v0.9.8/results/torch2fmodel/0.9.8)
covers only the [published 0.9.8 files](https://pypi.org/project/torch2fmodel/0.9.8/#files), not 0.9.9.
We link each later report from its [release notes](https://github.com/turian/torch2fmodel/releases).
On Linux x86-64 CPU with PyTorch 2.13.0, the 0.9.8 score differed from McGill by less
than 2.14 × 10⁻¹⁴ points across 182 SASSEC pairs and 210 ODAQ trials. All eight GPUs
passed SASSEC, six traces, five frozen cases and the sustained gradient check. That
covers three gradients on two signals, and other signals can still differ. The
[0.9.7](https://github.com/turian/verify2fmodel/tree/v0.9.7/results/torch2fmodel/0.9.7),
[0.9.6](https://github.com/turian/verify2fmodel/tree/v0.9.6/results/torch2fmodel/0.9.6)
and [0.9.5](https://github.com/turian/verify2fmodel/tree/v0.9.5/results/torch2fmodel/0.9.5)
reports are separate, and the table covers earlier releases.

| Check | `0.9.4` | `0.9.3` | `0.9.2` | `0.9.1` | `0.9.0` |
| --- | --- | --- | --- | --- | --- |
| CPU SASSEC 182 & ODAQ 210 vs. McGill | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) |
| CPU sustained & asymmetric gradients | **PASS** (0 failed) | **PASS** (0 failed) | **PASS** (0 failed) | **FAIL** (41,495 / 131,072) | **FAIL** (29,165 / 131,072) |
| CUDA SASSEC 182 & native traces | **PASS** (8 GPUs) | **PASS** (8 GPUs) | **PASS** (8 GPUs) | **PASS** (A100 40/80 GB) | **PASS** (A100 40 GB) |
| CUDA frozen-challenge strict branch sign (A–C) | **FAIL** (frame 85, 8 GPUs) | **FAIL** (frame 85, 8 GPUs) | **FAIL** (frame 84, 8 GPUs) | **FAIL** (frame 84, A100) | **FAIL** (frame 84, A100) |
| CUDA sustained samplewise gradients | **FAIL** (41,954–46,720 / 131,072) | **FAIL** (41,954–46,720 / 131,072) | **FAIL** (46,063–47,412 / 131,072) | **FAIL** (59,804 / 131,072) | **FAIL** (59,804 / 131,072) |
| Multi-GPU `L4:2` smoke (incl. `TwoFModel`) | **PASS** (`0.0` max abs) | **PASS** (`0.0` max abs) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Modal L4 5-section CUDA & `TwoFModel` audit | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) **PASS**, 11/11) | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) **PASS**, 11/11) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Custom CUDA kernel sanitizer (`memcheck`/`racecheck`) | **NOT APPLICABLE** (pure ATen/cuFFT) | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** |

Reproducing SASSEC verifies numerical parity with the AudioLabs reference table.
Matching McGill on these two features does not establish ITU-R BS.1387
conformance, because we have not implemented the remaining PEAQ features. It
also does not establish unseen perceptual generalization or training utility.
[verify2fmodel v0.9.7](https://github.com/turian/verify2fmodel/releases/tag/v0.9.7)
and [docs/verification.md](https://github.com/turian/torch2fmodel/blob/main/docs/verification.md)
link the full qualification records and verifier revisions.

Original project code is licensed under Apache-2.0. See the accompanying
third-party notices for the historical band table, calibration and verification materials.
