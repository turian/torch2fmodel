# torch2fmodel

Score aligned 48 kHz audio in PyTorch. We support mono and stereo, CPU
and CUDA batches, and gradients with respect to the estimate.

```sh
python -m pip install torch2fmodel
```

[Examples](https://github.com/turian/torch2fmodel#readme) · [Score two WAV files](https://github.com/turian/torch2fmodel#score-two-wav-files) · [Release evidence](https://github.com/turian/verify2fmodel/tree/main/results/torch2fmodel)

We implement the April 2020 AudioLabs
2f-model and the historical McGill Basic auditory model. Scoring runs in native
PyTorch float64 without MATLAB or Octave. We combine two auditory features
using [five fitted coefficients](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
There are no trainable parameters or model weights to download.

For normalized audio at 48 kHz, call `twof.two_f_model(preds, target)` with
aligned float32 or float64 waveforms in [−1, 1]. The functional API returns
one clipped score per leading index in `[..., time]`. For stereo use
`channel_dim=-2` to score both channels together. The `twof.TwoFModel()`
module returns a batch mean and supports `update`, `compute` and `reset` for
a running mean. We scale by 32,768, round targets to nearest-even PCM16
and cap positive full scale at 32,767. Predictions retain fractional counts.

For the reference-first PCM interface, use 48 kHz tensors shaped `[channels, samples]` with one or two channels.
The reference must be signed PCM16. The test may be PCM16 or float64 in the
same PCM-count units. Both tensors must have the same shape.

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

Use `twof.features` for AvgModDiff1B and ADBB, and `twof.score_from_features`
for the calibration alone. For equal-length CPU or CUDA batches, pass
`[batch, channels, samples]` to `twof.score_batch` or `twof.features_batch`.

The reference determines activity. A silent or short reference can retain no
frames and yield 100 even with an audible test signal. Exclude pairs with
no retained frames from quality averages and report the count of usable
pairs. Autograd gives derivatives local to the selected branches. Training utility requires separate evaluation.

Original project code is licensed under Apache-2.0. See the accompanying
third-party notices for the historical band table, calibration and verification materials.
