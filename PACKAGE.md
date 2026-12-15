# torch2fmodel

Compare an estimate with an aligned reference using the April 2020 AudioLabs
2f-model and the historical McGill Basic auditory model. Scoring runs in native
PyTorch float64 without MATLAB or Octave.

Use 48 kHz tensors shaped `[channels, samples]` with one or two channels.
The reference must be signed PCM16. The test may be PCM16 or float64 in the
same PCM-count units. Both tensors must have the same shape.

```python
import torch
import torch2fmodel as twof

samples = torch.arange(32768, dtype=torch.float64)
reference = (12000 * torch.sin(2 * torch.pi * 440 * samples / 48000)).round().short()[None, :]
estimate = (0.7 * reference.double()).requires_grad_()
result = twof.score(reference, estimate, sample_rate=48000)
print(result.clipped.item())  # Higher is better, on a 0–100 scale.
result.raw.backward()        # Before clipping.
```

Use `twof.features` for AvgModDiff1B and ADBB, and `twof.score_from_features`
for the calibration alone. For equal-length CPU or CUDA batches, pass
`[batch, channels, samples]` to `twof.score_batch` or `twof.features_batch`.

The reference determines activity. A silent or short reference can retain no
frames and yield 100 even with an audible test signal. Check your inputs before
interpreting a perfect score. Autograd gives derivatives local to the selected
branches. Training utility requires separate evaluation.

Original project code is licensed under Apache-2.0. See the accompanying
third-party notices for the historical band table and verification materials.
