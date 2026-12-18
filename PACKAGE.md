# torch2fmodel

Score aligned 48 kHz audio in PyTorch using the
[April 2020 AudioLabs 2f-model recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
for [McGill `PQevalAudio` Basic v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf)
(Kabal, 2002; v2, 2003; derived from [ITU-R BS.1387-1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
later superseded by [ITU-R BS.1387-2 (2023)](https://www.itu.int/rec/R-REC-BS.1387-2-202305-we/en)),
documented in [Kastner & Herre (WASPAA 2019)](https://doi.org/10.1109/WASPAA.2019.8937179)
and [Kastner (2024 PhD thesis, §§7.8.1–7.8.3)](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content).
When frames are retained, higher scores indicate better predicted quality on a
0–100 scale. We support mono and stereo, `float64` CPU and CUDA batches, and
experimental, branch-conditioned local waveform gradients with respect to the
estimate.

We require Python 3.11+ and PyTorch 2.13+ for the base scorer. For CUDA,
install a compatible [PyTorch build](https://pytorch.org/get-started/locally/)
first.

```sh
python -m pip install torch2fmodel
# Optional stateful TwoFModel (torchmetrics.Metric, MetricCollection, DDP):
python -m pip install "torch2fmodel[metrics]"
```

[Examples](https://github.com/turian/torch2fmodel#readme) · [Score two WAV files](https://github.com/turian/torch2fmodel#score-two-wav-files) · [verify2fmodel](https://github.com/turian/verify2fmodel) · [Verification releases](https://github.com/turian/verify2fmodel/releases)

## Score a mono tone

> [!WARNING]
> **Argument order differs by interface.** `two_f_model(preds, target)` and
> `TwoFModel()(preds, target)` take the **prediction first** (TorchMetrics
> convention), whereas `score(reference, test)`, `score_batch(reference, test)`
> and `score_wav.py reference.wav estimate.wav` take the **reference first**
> (McGill convention). Swapping arguments silently corrupts scores because PEAQ
> masking and reference-driven boundary gating are strongly asymmetric.

We pass the prediction first for normalized samples and the reference
first for PCM counts. Both calls below use the same 48 kHz tone.

```python
import torch
import torch2fmodel as twof

samples = torch.arange(32768, dtype=torch.float64)
reference = (12000 * torch.sin(2 * torch.pi * 440 * samples / 48000)).round().short()[None, :]
estimate = (0.7 * reference.double()).requires_grad_()
quality = twof.two_f_model(estimate / 32768, reference.double() / 32768)
result = twof.score(reference, estimate, sample_rate=48000)
print(result.clipped.item())  # Higher is better, on a 0–100 scale.
result.raw.backward()        # Before clipping.
```

## Prepare the inputs

Use aligned tensors of the same shape on the same device. Resample both
signals together before scoring if necessary. Both `two_f_model` and
`TwoFModel` require integer `fs=48000` and reject `48000.0`, and the PCM APIs
enforce the same strict integer check on `sample_rate=48000`.
For normalized audio, pass
nonempty, finite float32 or float64 waveforms in [−1, 1]. We return one
clipped `[0, 100]` score per leading index in `[..., time]`. For joint stereo
use `channel_dim=-2` on `[..., 2, time]`. We scale both signals by 32,768 and
cap both at 32,767 counts. We round targets to nearest-even PCM16.
Predictions retain fractional counts below saturation; for samples in
(32767/32768, 1], we clamp forward values to 32,767 counts while passing
the one-sided inward derivative. Spectral power uses a hardcoded
**`L_p = 92 dB SPL`** full-scale sine calibration
([ITU-R BS.1387-1 §2.1.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
[`torch2fmodel/power.py:26`](https://github.com/turian/torch2fmodel/blob/main/torch2fmodel/power.py#L26))
with no gain or loudness normalization, so digital gain directly changes
masking thresholds and scores.

**Check coverage before averaging.** A silent, quiet or short reference
can retain no frames and yield 100 even with an audible estimate—a
boundary-detection behavior previously noted by
[Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2),
who used a boundary-disabled variant for dialogue remixing
([ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67)
permits excluding inactive reference frames; torch2fmodel preserves McGill’s
active `DataBounds=1` profile for reference parity). A valid
identity can also score 100. [Check retained frames](https://github.com/turian/torch2fmodel#check-coverage-before-averaging)
and filter both tensors before accumulation. Report the eligible count
and total. If none qualify, report no mean. The [batch example](https://github.com/turian/torch2fmodel/blob/18d76000d7c774f3d0f8bd851d7f3df2b03528ff/examples/score_batch.py)
shows both cases and reports output peaks separately.

For stateful running averages over normalized predictions `preds`, install the
optional extra (`pip install "torch2fmodel[metrics]"`) and create the metric on
the same device with `metric = twof.TwoFModel().to(preds.device)`. `TwoFModel`
is imported lazily so base torch2fmodel works with PyTorch alone; accessing
`TwoFModel` without `torchmetrics` raises `ModuleNotFoundError` naming
`torch2fmodel[metrics]`. `TwoFModel` subclasses `torchmetrics.Metric` and works
natively inside `torchmetrics.MetricCollection`. Calling the module returns a
differentiable batch mean and accumulates every supplied example without
retaining the backward graph on the metric. Use `update` for accumulation alone,
`compute` for the example-weighted mean (which synchronizes `float64`
`sum_score` and `int64` `total` across an initialized `torch.distributed`
process group, or returns `NaN` when empty) and `reset` between evaluations.
Running states keep `float64` and `int64` precision across module dtype casts,
`.type(...)`, `.set_dtype(...)` and combined device/dtype moves. Keep
`TwoFModel` outside `DistributedDataParallel` (or set `broadcast_buffers=False`
on wrapped modules with buffers) to keep evaluation state independent of model
broadcasts. Under `torch.utils.checkpoint.checkpoint` (both `use_reentrant=True`
and `use_reentrant=False`), `TwoFModel` skips duplicate accumulation during
backward recomputation for both `forward` and direct `update`; calls inside a
backward hook or custom `torch.autograd.Function.backward` therefore skip
persistent state updates (`forward` still returns the batch mean), only
`forward` and `update` are guarded inside a checkpointed region (keep
`merge_state`, `reset` and `load_state_dict` outside), and saved-tensor reads
outside backward are not caught.

For `twof.score` and `twof.features`, use CPU tensors shaped
`[channels, samples]` with one or two channels. The reference must be signed
PCM16. The estimate may be PCM16 or float64 in PCM counts. For equal-length
CPU or CUDA batches, pass `[batch, channels, samples]` to `twof.score_batch`
or `twof.features_batch`. Group clips by their original sample count rather
than trailing-zero-padding shorter clips, because extra trailing zeros can
change the historical end-of-file boundary and frame schedule. Use
`twof.score_from_features` for calibration alone.

**GPU `float64` throttling.** Because torch2fmodel computes in `float64`,
datacenter GPUs with a 1:2 theoretical FP64:FP32 arithmetic ratio (such as
NVIDIA A100, H200 and B200; measured on A100 40 GB) accelerate batched
scoring, whereas inference and consumer GPUs have much lower theoretical
FP64:FP32 throughput (1:32 on T4; 1:64 on L4, L40S and consumer RTX
30xx/40xx/50xx GPUs) and may be slower than CPU (end-to-end scorer throughput
on those throttled GPUs is unmeasured).

**Experimental, branch-conditioned waveform gradients.** Autograd computes
local derivatives with discrete decisions (frame selection, truncation, maxima
and absolute-value signs) held fixed. `two_f_model()` (and `TwoFModel`)
returns clipped `[0, 100]` scores whose gradient is identically zero on the
saturation plateau; use `score_batch(...).raw` (or `score(...).raw`) for
unclipped local gradients. For `torch.func` transforms on `two_f_model`, we
support `grad`, `vjp`, `jacrev` and `hessian`. We do not support
`torch.func.vmap` (`two_f_model` rejects `vmap` inputs with a `RuntimeError`);
for per-example gradients, differentiate `.sum()` on a batched `two_f_model` or
`score_batch` call. The stateful `TwoFModel` module is not a `torch.func`
transform target; use `two_f_model` (or `score_batch` for raw PCM-count scores)
instead.

## What we checked

We implement the [April 2020 AudioLabs 2f-model recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
for the historical McGill `PQevalAudio` Basic v1r0 auditory model (Kabal, 2002;
v2, 2003; derived from ITU-R BS.1387-1, superseded by ITU-R BS.1387-2 in 2023)
in native PyTorch `float64`. We combine `AvgModDiff1B` and `ADBB` using
[five fitted coefficients](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
fitted on SASSEC ([Kastner, 2024 PhD thesis, §§7.8.1–7.8.3](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content);
[Torcoli, Kastner & Herre, IEEE/ACM TASLP 2021](https://arxiv.org/abs/2110.11438)).
Scoring needs no model download, MATLAB or Octave.

For the [published 0.9.3 files](https://pypi.org/project/torch2fmodel/0.9.3/#files),
CPU and eight tested CUDA GPUs reproduced all 182 published SASSEC calibration
scores (verifying numerical parity with the AudioLabs reference table, not
unseen generalization), and CPU reproduced all 210 ODAQ trials within
2.14 × 10⁻¹⁴ points of McGill. In 0.9.3, full sustained CPU gradients passed
with 0 failed coordinates, whereas CUDA sustained gradients differed from
scalar gradients at 41,954–46,720 of 131,072 coordinates across eight GPUs and
strict CPU-vs-CUDA sign agreement failed on frozen-challenge cases A–C at
frame 85 (historically in 0.9.0, sustained gradients failed on both CPU at
29,165 coordinates and A100 at 59,804). Matching McGill on these two features
does not establish ITU-R BS.1387 conformance (the remaining PEAQ features are
unimplemented), unseen perceptual generalization or training utility.
[verify2fmodel v0.9.3](https://github.com/turian/verify2fmodel/releases/tag/v0.9.3)
links the full qualification records and verifier revision.

Original project code is licensed under Apache-2.0. See the accompanying
third-party notices for the historical band table, calibration and verification materials.
