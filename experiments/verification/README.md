# What did the installed wheel compute?

We run these probes with an isolated Python interpreter outside the checkout.
We install the wheel under test first. The probes stay out of both Python
archives. [verify2fmodel](https://github.com/turian/verify2fmodel/issues/110)
pins the probe revision separately from the wheel, supplies the inputs and
checks the observations against its own expectations.

- `observe.py` reads two stereo PCM16 streams, each 65,536 samples per
  channel, and reports the installed module, read plan, features and score.
- `observe_gate.py` reads five-sample windows or portable calibration and
  boundary recipes. It records the wheel and input hashes.
- `observe_gpu_sweep.py` runs on one CUDA device. It reads verifier-supplied
  float32 triples of one-second signals (reference, degraded and gradient
  direction) and reports the installed wheel's scores, features and
  directional slope on the CPU and on the device, one case at a time and as a
  reversed batch. It also records the device identity, peak allocation and
  whether `libnvrtc` was mapped. The verifier's
  [GPU sweep reader](https://github.com/turian/verify2fmodel/blob/main/docs/gpu-sweep.md)
  pins this file's revision and digest.
- `observe_window.py` reads one JSON object per line with mono PCM16 integer
  arrays `reference` and `test`. We record actual reads, pre-window samples,
  FFT inputs and the features and scores from the same CPU waveform call.
  The observer runs in a dedicated process because it wraps functions during
  the call. The [weight investigation](https://github.com/turian/verify2fmodel/issues/424)
  defines the comparisons and their limits.

  Each entry of `reads` is `[stream, absolute frame, start sample,
  retained-relative frame, physical sample count]`. The stream is `reference`
  or `test`. `calls` holds one power call for the reference and then one for the
  test, each with one FFT input. Its first dimension is the channel, which has
  length one because the input is mono. `features` holds one pair per score.
- `odaq.py` records the installed wheel's batch and scalar calls and
  intermediate decisions. We give it waveforms only. `odaq_original.py` runs
  the original McGill driver in a separate process that cannot import the
  wheel. We use `test_observation.py` for the synthetic preflight, including
  observing calls during an interruption.
- `metric_state.py` loads verifier-supplied checkpoint state dictionaries into
  an installed `TwoFModel`, optionally runs a silent `update()` and
  `merge_state`, and emits observed dtypes, binary64 values and bit patterns,
  and raised exception metadata without verdicts.
- `autograd_edges.py` evaluates verifier-supplied detection, modulation,
  weighted-channel-mean, and `adb_b` / `_adb_b_batch` derivative recipes across
  first- and second-order AD modes and emits raw binary64 values and bit
  patterns without verdicts. It imports package internals case by case, so a
  build that lacks one reports an error for that case and still observes the rest.
- `waveform_gradient.py` evaluates verifier-supplied end-to-end `two_f_model`
  directional sweeps, feature-gradient decompositions (`AvgModDiff1B` and
  `ADBB`), chunk-boundary replays, and seeded batched/channel VJPs, emitting
  raw binary64 values, bit patterns, SHA-256 input digests, and discrete
  branch fingerprints and margins without verdicts.
- `batched_derivatives.py` differentiates the raw score and both features twice
  on verifier-supplied PCM, with the first or the second backward batched. It
  also emits ordinary slopes at nearby points, so the verifier can form finite
  differences.
- `draft_export_gradient.py` exports the raw score with
  `torch.export.draft_export` and reports the first and second derivatives of
  the program beside the eager ones. It also emits eager scores at nearby
  points, so the verifier can form a finite difference.
- `tie_gradients.py` moves every power value by up to two rounding units and reports
  the score and its gradient each time. It also reports how far this noise moves each
  difference that the absolute values and maxima of the tie rule read, how many level
  differences change sign, and scores after finite steps. It does not measure how far two devices differ.
- `nested_forward_mode.py` emits the Hessian of the weighted mean behind
  `AvgModDiff1B` in all four orders of forward and reverse mode.
- `pooled_detection.py` emits the Hessians of the pooled detection probability,
  through `pool_detection` and `mcgill_detection`, in all four orders, with two
  bands detected with probability exactly 1. It also emits one band's Hessian by
  its excitations at tiny values, in the same orders and from two
  `autograd.grad` calls.
- `huge_modulation.py` emits the raw score and its derivatives by a huge
  `AvgModDiff1B`.
- `metric_subclass_transforms.py` merges a `TwoFModel` subclass with its own
  state, and runs metric methods, checkpoint loads and a manual sync inside `torch.func.grad` and `jvp`, then copies
  and pickles the metric.
- `metric_sync_reset.py` reports the means that `TwoFModel` returns around a
  manual `sync()`, its totals after an interrupted `reset()` or `unsync()`, and
  what `update()`, `merge_state()` and `load_state_dict()` do while synced.
- `metric_copies.py` copies two unusual `TwoFModel` subclasses inside `torch.func`
  transforms. It reports each copy's totals or error, and whether a total stayed tied to
  the transform.
- `scoring_context.py` makes calls in unusual surroundings beside the same
  ordinary calls: inside `torch.func` transforms of another variable, with
  extreme cotangents, in forward mode over a recorded backward pass, with one
  shared reference, on very small degradations, under low-precision default
  dtypes and with invalid huge views. Inside `functionalize` it also scores a
  silent clip, passes waveforms that the transform wraps, calls backward, and uses
  and copies a `TwoFModel`.
- `metric_dist_sync.py` starts two `gloo` ranks and reports what `forward()` and
  `compute()` return under `dist_sync_on_step=True` after one rank rejects a
  batch and carries on, beside each pair's own score.
- `compiled_jacobian.py` compiles `torch.func.jacrev` of a function of the score,
  and of `a**2` before and after it. PyTorch before 2.12 can return zeros without an
  error, so there it reports the error that our scorer raises instead.
- `waveform_invariants.py` scores verifier-supplied PCM16 waveforms through the
  scalar, batch and `TwoFModel` calls and reports the planned bounds, the retained
  frames, both features and both scores as binary64 bit patterns, or the raised
  `ValueError`.
- `exact_models.py` runs metric totals, the weighted mean and its first derivatives by
  weight, the score formula, retained frames and bin weights on small inputs. The
  verifier evaluates its Lean definitions on the same inputs.
- `traced_scoring.py` traces the scorer with `torch.jit.trace` on one input and
  emits the scores of the trace and of eager calls on others, or the refusal.
- `later_derivatives.py` emits second and third derivatives of the score, the
  weighted mean and the detection step, the results of a first scoring call inside
  `torch.func.hessian`, and gradients at full-scale samples.
- `draft_export_first.py` runs `torch.export.draft_export` as the first scoring
  call of its process, with a short clip. It then reports the eager score of a
  longer clip and a real total that took it in place.
- `selective_checkpoint_first.py` wraps the first scoring call of its process in
  a selective activation checkpoint that saves one operation, then reports that
  gradient, a second one and one without a checkpoint.

`autograd_edges.py` and `metric_state.py` record the SHA-256 of the observer and
of the wheel given by `--wheel`. A wheel does not say which commit built it, so
the verifier can pass `--commit`, which we record as given in `source_commit`.

`installation.py` also holds what several observers share: the recipe's schema
check, the first observation fields, the entry point and the number encoder. An
observer's own SHA-256 does not cover them, so a verifier that pins an observer
must fetch `installation.py` from the same commit and pin its SHA-256 too.

The [wheel workflow](../../.github/workflows/waveform-score.yml) exercises
the pipes with generated inputs. The verifier owns the comparison,
tolerances, changed inputs and verdicts. We keep private recordings and
per-pair observations on the authorized worker.

## Which installation do we expect?

We pin the observer separately from the wheel in verify2fmodel. We set
`TORCH2FMODEL_EXPECTED_VERSION` in the verifier before launching each probe,
including the portable, mutated and restored runs. `installation.py` accepts
any canonical `X.Y.Z` release pin supplied by the verifier's reviewed release
or control metadata (exercised across version pins in
[`test_installation.py`](test_installation.py)). We use **0.9.10** for the
candidate and **0.9.0** for the compatibility controls in
[`verify-candidate.yml`](https://github.com/turian/verify2fmodel/blob/8ea848ee02ba44326794fdea113630b25607eb1c/.github/workflows/verify-candidate.yml)
and [`odaq.yml`](https://github.com/turian/verify2fmodel/blob/8ea848ee02ba44326794fdea113630b25607eb1c/.github/workflows/odaq.yml).
Both workflows use the [same observer revision](https://github.com/turian/torch2fmodel/tree/904aae7d8a3f5460416ad3545c662005d7a37809/experiments/verification).
The independent [metric and autograd observers](https://github.com/turian/torch2fmodel/tree/d44b8c686d53fb2654c2122bed6b43bf0580b41f/experiments/verification)
run on the 0.9.10 candidate or the published 0.9.5 control in verifier CI.
We also replay the published PyPI **0.9.4**, **0.9.5**, **0.9.6**, **0.9.7** and **0.9.9** wheels in
[`pinned-claims.yml`](https://github.com/turian/verify2fmodel/blob/8ea848ee02ba44326794fdea113630b25607eb1c/.github/workflows/pinned-claims.yml).
The installed distribution and any supplied wheel name must both match the
expected version. In the Torch workflow we omit the variable and use the
[project version](../../pyproject.toml) from the checkout that built the wheel.

The [0.9.0 control driver](https://github.com/turian/torch2fmodel/blob/491f4d35d0210c5cdd0daead2003980547bd8a46/experiments/odaq/score_stage.py)
imports a top-level scorer that 0.9.5 removed. From 0.9.6 on we use the
[candidate driver](https://github.com/turian/torch2fmodel/blob/f22e46423100923636dc121b35275674caaffcab/experiments/odaq/score_stage.py),
which imports the scorer from `torch2fmodel.score`. Its `wheel_hash` checks
the installed Python sources against the wheel. We verify the driver
revision, observer revision and wheel identity separately.

We can check version pins and swapped installations and filenames with
`uv run --locked python -I experiments/verification/test_installation.py`
on a warm devbox. These controls exercise the guards only. We still need
the installed replays for evidence about either wheel.
