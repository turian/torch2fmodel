# torch2fmodel

Score aligned 48 kHz audio in PyTorch. When frames are retained, higher
scores indicate better predicted quality on a 0–100 scale. We support mono
and stereo, CPU and CUDA batches, and experimental local gradients with
respect to the estimate.

We require Python 3.11+ and PyTorch 2.13+. For CUDA, install a compatible
[PyTorch build](https://pytorch.org/get-started/locally/) first.

```sh
python -m pip install torch2fmodel
```

[Examples](https://github.com/turian/torch2fmodel#readme) · [Score two WAV files](https://github.com/turian/torch2fmodel#score-two-wav-files) · [verify2fmodel](https://github.com/turian/verify2fmodel) · [0.9.1 verification](https://github.com/turian/verify2fmodel/issues/142)

## Score a mono tone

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
signals together before scoring if necessary. In 0.9.1, `two_f_model` and
`TwoFModel` require integer `fs=48000` and reject `48000.0`.
For normalized audio, pass
nonempty, finite float32 or float64 waveforms in [−1, 1]. We return one
clipped score per leading index in `[..., time]`. For joint stereo use
`channel_dim=-2` on `[..., 2, time]`. We scale both signals by 32,768 and
cap both at 32,767 counts. We round targets to nearest-even PCM16.
Predictions retain fractional counts below saturation.

**Check coverage before averaging.** A silent, quiet or short reference
can retain no frames and yield 100 even with an audible estimate. A valid
identity can also score 100. [Check retained frames](https://github.com/turian/torch2fmodel#check-coverage-before-averaging)
and filter both tensors before accumulation. Report the eligible count
and total. If none qualify, report no mean. The [batch example](https://github.com/turian/torch2fmodel/blob/18d76000d7c774f3d0f8bd851d7f3df2b03528ff/examples/score_batch.py)
shows both cases and reports output peaks separately.

For normalized predictions `preds`, create the metric on the same device
with `metric = twof.TwoFModel().to(preds.device)`. Calling the module
returns a batch mean and accumulates every supplied example. Use
`update` for accumulation alone, `sync` to sum `float64` totals and `int64`
counts across an initialized `torch.distributed` process group, `compute` for
the example-weighted mean and `reset` between evaluations. The running buffers
keep `float64` and `int64` precision across module dtype casts, `.type(...)`
calls and combined device/dtype moves. Keep `TwoFModel` outside
`DistributedDataParallel` (or set `broadcast_buffers=False`) so rank 0 does not
overwrite other ranks' state. torch2fmodel requires PyTorch alone; callers using
`torchmetrics.MetricCollection` can wrap `twof.two_f_model` in a thin
`torchmetrics.Metric` subclass with `dist_reduce_fx="sum"` states.

For `twof.score` and `twof.features`, use CPU tensors shaped
`[channels, samples]` with one or two channels. The reference must be signed
PCM16. The estimate may be PCM16 or float64 in PCM counts. For equal-length
CPU or CUDA batches, pass `[batch, channels, samples]` to `twof.score_batch`
or `twof.features_batch`. Use `twof.score_from_features` for calibration alone.

## What we checked

We implement the April 2020 AudioLabs 2f-model and historical McGill Basic
auditory model in native PyTorch float64. We combine AvgModDiff1B and ADBB
using [five fitted coefficients](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
Scoring needs no model download, MATLAB or Octave.

For the [published 0.9.0 files](https://pypi.org/project/torch2fmodel/0.9.0/#files),
CPU and A100 batches reproduced all 182 published SASSEC scores. In separate
checks, exact detector agreement failed on the A100 and samplewise gradient
agreement failed on the sustained signal on both devices. Autograd gives
local derivatives. Training utility requires separate evaluation.
[verify2fmodel v0.9.0](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0)
links the original measurements and the earlier verifier revision we used.

Original project code is licensed under Apache-2.0. See the accompanying
third-party notices for the historical band table, calibration and verification materials.
