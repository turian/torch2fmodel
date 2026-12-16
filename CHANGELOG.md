# Changelog

## Unreleased

- We validate `chunk_frames` when constructing `TwoFModel` and before
  converting inputs in `two_f_model`. Values other than a positive `int`
  (including booleans and floats) now raise `ValueError` at construction
  instead of waiting for the first scoring call.

## 0.9.1 (2026-12-16)

- We validate `fs` when calling `two_f_model` or constructing `TwoFModel`.
  Pass the integer `48000`. The previously accepted float `48000.0` now
  raises `TypeError`. Other integer rates raise `ValueError`.
  We show [paired resampling](examples/score_batch.py)
  for 44.1 kHz audio before scoring.
- We explain how to [check coverage before averaging](README.md#check-coverage-before-averaging)
  and distinguish an empty analysis from a valid score of 100.
- We check the [observed Torch 2.15.0+cpu clamp slopes](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373898)
  at both endpoints. The published 0.9.0 files are unchanged.

## [0.9.0](https://pypi.org/project/torch2fmodel/0.9.0/) (2026-12-15)

We released the [scorer](https://github.com/turian/torch2fmodel/tree/v0.9.0)
for Python 3.11+ and PyTorch 2.13+. We chose the Python floor so supported
interpreters can use a patched filelock. The distribution and import name
are both `torch2fmodel`. Replace the development import `import twof` with
`import torch2fmodel as twof`.

- We score aligned 48 kHz mono and stereo waveforms. For normalized
  predictions, `two_f_model(preds, target)` returns individual scores and
  `TwoFModel` computes batch and running means. For PCM counts, we pass
  the reference first and expose both features and raw and clipped scores.
- We support equal-length batches on CPU and CUDA and local gradients
  with respect to continuous estimates. At exact clipping endpoints we
  measured unit clamp slopes on Torch 2.13.0+cpu and zero on 2.15.0+cpu.
  The [2.14.1+cpu observation](https://github.com/turian/torch2fmodel/actions/runs/49514982029/job/152439379326)
  came from an earlier development build.
- We reproduced all 182 published SASSEC scores on CPU and A100. The
  [strict detector comparison failed on A100](docs/verification.md#a100-comparisons).
  Scalar and batch gradients differed at modulation ties on the sustained
  signal on both devices. We report the [private diagnostic](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7732519366)
  separately from the [published wheel results](https://github.com/turian/verify2fmodel/tree/f9a58b4e4c980e4d9d8265991d5bdb4483dcd257/results/torch2fmodel/0.9.0).

[Matching verifier release](https://github.com/turian/verify2fmodel/releases/tag/v0.9.0) · [Verification methods](docs/verification.md)
