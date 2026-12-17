# Changelog

## Unreleased

- **Breaking:** `TwoFModel` now subclasses `torchmetrics.Metric` behind the
  optional `metrics` extra (`pip install "torch2fmodel[metrics]"`, requiring
  `torchmetrics>=1.9`), while base `torch2fmodel` stays Torch-only
  (`torch>=2.13`). `torch2fmodel` exports `TwoFModel` lazily so `import
  torch2fmodel` and the functional/PCM APIs work with Torch alone; accessing
  `TwoFModel` without `torchmetrics` raises `ModuleNotFoundError` naming
  `torch2fmodel[metrics]`. When installed, `TwoFModel` works natively inside
  `torchmetrics.MetricCollection` and `torch.distributed` reductions
  (`dist_reduce_fx="sum"` on `float64` `sum_score` and `int64` `total`,
  replacing private `_total` and `_count` buffers).
- **Breaking:** calling `TwoFModel.compute()` before any update now returns a
  `float64` `NaN` scalar tensor instead of raising `RuntimeError`; device
  mismatches between `TwoFModel` and inputs sharing another device now raise
  `RuntimeError` instead of `ValueError` (mixed-device `preds`/`target` pairs
  still raise `ValueError`); `merge_state()` copies incoming real-device scalar
  totals onto the receiving metric's device without mutating the source and
  refuses dataless `meta` cross-device merges with `RuntimeError`; and writes outside
  `torch.inference_mode()` to state created in inference mode are now accepted
  via out-of-place state replacement.
- We preserve `float64` `sum_score` and `int64` `total` across `.half()`,
  `.bfloat16()`, `.float()`, `.type(...)`, `.set_dtype(...)` and combined
  `.to(device=..., dtype=...)` casts on the metric or a parent module, detach
  `_forward_cache` so dropping the forward return frees its backward graph and
  `deepcopy`/`clone` succeed after differentiable `forward()`, and reject
  `torch.func` transforms cleanly without mutating metric state.
- We validate `chunk_frames` when constructing `TwoFModel` and before
  converting inputs in `two_f_model`. Values other than a positive `int`
  (including booleans and floats) now raise `ValueError` at construction
  instead of waiting for the first scoring call.
- We validate `sample_rate` as a strict Python integer `48000` across
  `mcgill_read_plan`, `score`, `features`, `score_batch` and `features_batch`,
  matching `fs` in `two_f_model` and `TwoFModel`. Non-integer values (including
  `48000.0`, booleans and NumPy integers) now raise `TypeError`; other integer
  rates raise `ValueError`.
- We reject sparse, jagged and nested tensor layouts with `TypeError` across
  `two_f_model`, `mcgill_read_plan`, `McGillReadPlan.reads`, `score`,
  `features`, `score_batch` and `features_batch`.
- We validate `McGillReadPlan.reads` eagerly before returning its iterator,
  checking tensor type, layout, device, shape, finiteness and the
  `[-32768, 32767]` float64 PCM-count range.
- We validate `channel_dim` eagerly in `TwoFModel.__init__`, and guard
  `TwoFModel.forward` against double-counting `sum_score`, `total` and
  `update_count` during `torch.utils.checkpoint.checkpoint` recomputation under
  both `use_reentrant=True` and `use_reentrant=False`.
- We short-circuit empty retained frame ranges in `score`, `features`,
  `score_batch` and `features_batch`, slice batch inputs to the required sample
  span before `float64` promotion, and evaluate the fixed reference stream
  under `torch.no_grad()` on a unified single-stream path across `grad` and
  `no_grad` modes.
- We stabilize `features_batch` gradients on extreme injected precursor scales
  using exact power-of-two weight scaling and a detached-mean residual for
  `AvgModDiff1B`, while preserving bit-exact `log10(total / count)` forward
  values for `ADBB`, differentiating through `log10(total)`, and rejecting
  positive step sums whose mean underflows `float64`.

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
