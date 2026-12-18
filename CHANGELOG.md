# Changelog

## 0.9.4 (2026-12-18)

- We widen the declared installation floors from `torch>=2.13` to `torch>=2.8`
  and from `torchmetrics>=1.9` to `torchmetrics>=1.7` (keeping
  `requires-python>=3.11`), and add a `lowest-floor` CI job in
  `.github/workflows/platform-smoke.yml` that installs the built wheel on
  Python 3.11.14, Torch 2.8.0+cpu and TorchMetrics 1.7.0
  ([#460](https://github.com/turian/torch2fmodel/pull/460),
  [#462](https://github.com/turian/torch2fmodel/pull/462)).
- We replace eager `@torch.compiler.disable` registration with a lazy
  `_compiler_disable` wrapper in `torch2fmodel/score.py` so `import torch2fmodel`
  and eager calls no longer import `torch._dynamo` or modify `warnings.filters`,
  reducing median warm `import torch2fmodel` latency (after `import torch`)
  from ~852 ms to ~5.8 ms on Torch `2.13.0+cpu` (~957 ms to ~6.9 ms on
  `2.15.0+cpu`). We also wrap `score_from_features` with `_compiler_disable`,
  avoiding a TorchDynamo internal `AssertionError` while keeping the
  `fullgraph=False` graph break and `fullgraph=True`
  `torch._dynamo.exc.Unsupported` contract across all public entry points, and
  add the `Typing :: Typed` classifier to `pyproject.toml`
  ([#458](https://github.com/turian/torch2fmodel/pull/458)).
- We close the remaining `torch.amp.autocast` `float64`-preservation gaps in
  `features()`, standalone `avg_mod_diff_1b()` / `adb_b()` and `TwoFModel`
  (`forward`, `update`, `compute`), so all seven public entry points preserve
  exact `float64` execution under active CPU `bfloat16` and CUDA
  `float16`/`bfloat16` autocast
  ([#459](https://github.com/turian/torch2fmodel/pull/459)).
- We reject Apple Silicon MPS and other unsupported devices with an actionable
  `ValueError` instructing callers to move inputs with `.cpu()` across all
  public entry points and `TwoFModel.to("mps")` (checking device before
  `float64` dtype on dense tensors so MPS inputs raise `ValueError` instead of
  `TypeError`), and raise an explicit `RuntimeError` in
  `torch2fmodel/reducers.py` (`_CudaTableCache.transfer_capturing`) when a
  first-use-in-process CUDA graph capture runs before an eager CUDA warmup call
  ([#459](https://github.com/turian/torch2fmodel/pull/459)).
- We add regression tests for strict `[-1, 1]` / `NaN` / `±Inf` / `1 + 1 ULP` /
  subnormal / `+1.0 -> +32767` saturation boundaries and uneven multi-rank CPU
  `gloo` DDP `TwoFModel` reduction, update
  `tests/test_ambient.py::test_thread_pool_matches_serial` to enforce the
  `4e-8` score budget without flaking on cold-wave sub-`1e-11` drift
  ([#360](https://github.com/turian/torch2fmodel/issues/360)), and add
  `.github/workflows/platform-smoke.yml` to smoke-test the installed wheel on
  macOS arm64, Windows x86-64 and Linux arm64
  ([#459](https://github.com/turian/torch2fmodel/pull/459),
  [#462](https://github.com/turian/torch2fmodel/pull/462)).
- We refresh `README.md`, `PACKAGE.md`, `docs/performance.md` and
  `docs/verification.md` with 2f-model/PEAQ provenance, practitioner warnings,
  measured NVIDIA L4 and CPU throughput/memory frontiers, and the 69-probe
  psychoacoustic blind-spot and cross-corpus summary
  ([#457](https://github.com/turian/torch2fmodel/pull/457),
  [#462](https://github.com/turian/torch2fmodel/pull/462)), and update the
  pinned release qualification and publish workflows to
  `verify2fmodel@7203f19e`.

## 0.9.3 (2026-12-18)

- We fix wrong scores, features and gradients, or a crash, when inputs are on a
  CUDA device other than the current one. This affects 0.9.2. We guard the
  active CUDA device around `torch.ldexp` (upstream
  [pytorch/pytorch#210150](https://github.com/pytorch/pytorch/issues/210150))
  and batch/cache operations
  ([#441](https://github.com/turian/torch2fmodel/pull/441)).
- We construct 16 `float64` constant tables on CPU and cache them per device so
  CUDA and CPU tables match to 0 ULP across 23 audited constant items
  ([#429](https://github.com/turian/torch2fmodel/pull/429),
  [#430](https://github.com/turian/torch2fmodel/pull/430)); CUDA end-to-end
  values shift in the last bits (up to ~1e-14) while CPU results remain
  bit-identical. We also harden `TwoFModel` CUDA device synchronization and
  dtype casts ([#430](https://github.com/turian/torch2fmodel/pull/430)), and add
  defensive multi-GPU hardening plus two fixes
  ([#447](https://github.com/turian/torch2fmodel/pull/447)): CUDA graph capture
  of warm or cleared constant-table caches (first-use-in-process capture still
  raises `RuntimeError`, tracked in
  [#451](https://github.com/turian/torch2fmodel/issues/451)), and checking
  device and shape before finiteness in `score_from_features` (changing
  error-message precedence when both fail). Both `tools/cuda_audit.py` and
  `tools/multigpu_audit.py` stay outside the sdist and wheel.
- We decorate the public waveform scoring functions and `TwoFModel` entry
  points with `@torch.compiler.disable` while keeping `score_from_features`
  unwrapped ([#437](https://github.com/turian/torch2fmodel/pull/437)): under
  `torch.compile`, `fullgraph=False` introduces a graph break and runs eagerly,
  and `fullgraph=True` raises `torch._dynamo.exc.Unsupported`. Because
  `@torch.compiler.disable` imports `torch._dynamo`, warm `import torch2fmodel`
  after `import torch` now takes ~0.8–0.9 s versus ~0.004 s in 0.9.2.
- We fix negative roundoff in detection and double-backward Hessian-vector
  product NaNs ([#408](https://github.com/turian/torch2fmodel/pull/408)),
  resolve `ADBB` small-normal HVP NaNs and subnormal derivative scaling
  ([#422](https://github.com/turian/torch2fmodel/pull/422)), and update
  `TwoFModel.load_state_dict` (via `_load_from_state_dict`) to reject invalid
  saved state—non-finite `sum_score`, negative `total` and wrong dtype
  classes—while widening `float16`/`int32` state to `float64`/`int64`
  ([#419](https://github.com/turian/torch2fmodel/pull/419)).
- We harden `examples/score_wav.py` against malformed RIFF/WAVE containers
  ([#413](https://github.com/turian/torch2fmodel/pull/413)) and reject
  duplicate `fact` chunks
  ([#439](https://github.com/turian/torch2fmodel/pull/439)).
- We add unpackaged verification observers for metric state and autograd edges
  ([#426](https://github.com/turian/torch2fmodel/pull/426)), add a persistent
  Octave differential fuzz worker with pinned FFTW threads/planner and OpenBLAS
  coretype ([#412](https://github.com/turian/torch2fmodel/pull/412),
  [#431](https://github.com/turian/torch2fmodel/pull/431)), extend the
  `scripts/publish_candidate.py` served PyPI `/json` retry window past Fastly
  negative-cache 404s
  ([#450](https://github.com/turian/torch2fmodel/pull/450)), and update the
  pinned release qualification workflows to `verify2fmodel@9fcf88af`.

## 0.9.2 (2026-12-17)

- **Breaking:** `TwoFModel` now subclasses `torchmetrics.Metric` behind the
  optional `metrics` extra (`pip install "torch2fmodel[metrics]"`, requiring
  `torchmetrics>=1.9`), while base `torch2fmodel` stays Torch-only
  (`torch>=2.13`; [#354](https://github.com/turian/torch2fmodel/pull/354)).
  `torch2fmodel` exports `TwoFModel` lazily so `import torch2fmodel` and the
  functional/PCM APIs work with Torch alone; accessing `TwoFModel` without
  `torchmetrics` raises `ModuleNotFoundError` naming `torch2fmodel[metrics]`.
  When installed, `TwoFModel` works natively inside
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
  `_forward_cache` and forward-mode tangents while restoring global grad mode
  on interrupt so dropping the forward return frees its backward graph and
  `deepcopy`/`clone` succeed after differentiable `forward()`, and reject
  `torch.func` transforms cleanly without mutating metric state
  ([#370](https://github.com/turian/torch2fmodel/issues/370)).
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
  `features`, `score_batch` and `features_batch`, and skip inactive batch lanes
  per chunk ([#346](https://github.com/turian/torch2fmodel/pull/346)).
- We validate `McGillReadPlan.reads` eagerly before returning its iterator,
  checking tensor type, layout, device, shape, finiteness and the
  `[-32768, 32767]` float64 PCM-count range.
- We validate `channel_dim` eagerly in `TwoFModel.__init__`, and guard
  `TwoFModel.forward` and direct `update` against double-counting `sum_score`,
  `total` and `update_count` during `torch.utils.checkpoint.checkpoint`
  recomputation under both `use_reentrant=True` and `use_reentrant=False`
  ([#388](https://github.com/turian/torch2fmodel/pull/388)).
- We short-circuit empty retained frame ranges in `score`, `features`,
  `score_batch` and `features_batch`, slice batch inputs to the required sample
  span before `float64` promotion, evaluate the fixed reference stream
  under `torch.no_grad()` on a unified single-stream path across `grad` and
  `no_grad` modes, and pass the one-sided inward derivative at the positive
  prediction endpoint ([#350](https://github.com/turian/torch2fmodel/pull/350)).
- We reject `torch.func.vmap` in `two_f_model` with `RuntimeError` while
  documenting supported `torch.func` transforms
  ([#352](https://github.com/turian/torch2fmodel/pull/352)), ship a PEP 561
  `py.typed` marker ([#351](https://github.com/turian/torch2fmodel/pull/351)),
  lock grouping and spreading reduction order in critical-band excitation
  ([#348](https://github.com/turian/torch2fmodel/pull/348)), and fix autograd
  and numerical edge cases across individual scoring stages
  ([#338](https://github.com/turian/torch2fmodel/pull/338)).
- We stabilize `features_batch` gradients on extreme injected precursor scales
  using exact power-of-two weight scaling and a detached-mean residual for
  `AvgModDiff1B`, while preserving bit-exact `log10(total / count)` forward
  values for `ADBB`, differentiating through `log10(total)`, rejecting
  positive step sums whose mean underflows `float64`, and strengthening
  gradient numerics tests with decoupled controls and order-independent stage
  checks ([#379](https://github.com/turian/torch2fmodel/pull/379)).
- We align CPU OpenMP `pow` slices to vector steps for bitwise deterministic
  single-thread vs. 8-thread forward and backward execution
  ([#383](https://github.com/turian/torch2fmodel/pull/383)), and pin the
  saved-for-backward CPU memory budget in CI with a negative control
  ([#380](https://github.com/turian/torch2fmodel/pull/380)).
- We validate `X.Y.Z` release version pins dynamically in the installed-wheel
  observer check ([#390](https://github.com/turian/torch2fmodel/pull/390)),
  enforce off-GitHub schema-2 `make odaq-release` receipts pinned to
  `verify2fmodel@45e503bc` alongside the hosted ODAQ fallback on public
  promotion ([#396](https://github.com/turian/torch2fmodel/pull/396)), and
  parameterize the CUDA wheel replay harness (`experiments/cuda/modal_wheel.py`
  and `experiments/cuda/check_wheel.py`) across GPUs and pinned `cu126`/`cu130`
  images using expected compute capability checks.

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
