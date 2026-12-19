# Compatibility and Semantic Versioning Policy

From the `1.0.0` series on, the public API below stays backward compatible
across `1.x`, and ordinary active-reference scores stay within the pinned
reference tolerances. This
document states that API and numerical compatibility contract and gives a
migration guide from `0.9.x`.

## Public API surface

The stable public namespace of torch2fmodel consists of exactly the four names
exported in `torch2fmodel.__all__` and the lazily resolved
`torch2fmodel.__version__` attribute. We omit `__version__` from `__all__` so
that `from torch2fmodel import *` does not overwrite a caller's `__version__`.

| Symbol | Kind | Contract |
| --- | --- | --- |
| `two_f_model(preds, target, fs=48_000, *, channel_dim=None, chunk_frames=16)` | Function | Full-reference perceptual quality score in `[0, 100]` (`higher_is_better=True`). Strictly PyTorch/TorchMetrics `(preds, target)` positional order (degraded/estimate first, clean reference second). |
| `two_f_model_details(*, reference, degraded, fs=48_000, channel_dim=None, chunk_frames=16, return_coverage=False)` | Function | Strictly keyword-only diagnostic helper returning `TwoFModelDetails` by default or `(details, coverage)` when requested. Rejects positional arguments with `TypeError` so DSP callers cannot swap asymmetric inputs. |
| `TwoFModelDetails` | `NamedTuple` | Typed return container of `two_f_model_details` with fields `(raw, clipped, avg_mod_diff_1b, adb_b, active_frames, has_active_reference)`. |
| `TwoFModel(fs=48_000, *, channel_dim=None, chunk_frames=16, **kwargs)` | `torchmetrics.Metric` | Stateful metric subclass (`higher_is_better=True`, `is_differentiable=True`, `full_state_update=False`) using `(preds, target)` order in `forward` and `update`. Lazily imported; requires the optional `torch2fmodel[metrics]` extra. |
| `torch2fmodel.__version__` | `str` (module attribute) | Installed package version string (lazily resolved; not in `__all__`). |

Submodules under `torch2fmodel.*` (including `torch2fmodel.batch`,
`torch2fmodel.frames`, `torch2fmodel.read_plan`, `torch2fmodel.reducers`,
`torch2fmodel.score`, `torch2fmodel.temporal`, and `torch2fmodel.waveform`) are
internal implementation modules maintained for internal tests and
[verify2fmodel](https://github.com/turian/verify2fmodel) observers. They are not
part of the SemVer 1.0 stability guarantee and may change or be reorganized
without a major version bump.

## Semantic Versioning (`1.x`): API + reference-tolerance SemVer

Across `1.x` we follow **API + reference-tolerance Semantic Versioning**. A
version number tracks the public API and agreement with the pinned reference
within documented tolerances. It does not promise bitwise-identical
floating-point results across releases.

- **Major (`2.0.0`):** Breaking changes to `torch2fmodel.__all__`, public
  signatures, argument ordering, return container fields, input validation
  contracts, or the pinned reference model profile.
- **Minor (`1.Y.0`):** Backward-compatible additions (new optional keyword
  arguments with defaults, new diagnostic fields only if non-breaking, new
  supported devices/backends, or performance improvements) that preserve
  numerical agreement with the pinned reference baseline within the documented
  reference tolerances.
- **Patch (`1.Y.Z`):** Bug fixes, packaging/compatibility fixes, and internal
  numerical stability improvements that preserve the public API and stay within
  the pinned reference tolerances (or fix documented bugs where the prior
  output violated the reference baseline).

### Pinned reference baseline (`mcgill_v1r0_audiolabs2020`)

The `1.x` series is anchored to the canonical **`mcgill_v1r0_audiolabs2020`**
baseline, defined as follows.

- **Auditory model and frame selection:** McGill `PQevalAudio` Basic `v1r0`
  (Kabal, 2002; v2, 2003; derived from ITU-R BS.1387-1) with active boundary
  detection (`DataBounds=1`).
- **Calibration:** April 2020 AudioLabs Erlangen recalibration coefficients for
  `AvgModDiff1B` and `ADBB` fitted on SASSEC (Kastner & Herre, WASPAA 2019;
  Kastner, 2024 PhD thesis §§7.8.1–7.8.3).
- **Numerical tolerances:** Within `1.x`, ordinary active-reference `float64`
  CPU and CUDA scores remain locked to the pinned `mcgill_v1r0_audiolabs2020`
  reference budgets verified by [verify2fmodel](https://github.com/turian/verify2fmodel)
  (`AvgModDiff1B ≤ 1e-8`, `ADBB ≤ 1e-9`, `raw` and `clipped ≤ 4e-8` on
  canonical PCM-equivalent operands; SASSEC 182-pair calibration scores match
  published three-decimal targets).
- **No cross-version bitwise guarantee:** Compiler, PyTorch, BLAS/FFT library,
  and kernel changes across `1.x` (or across CPU vs. CUDA and GPU
  architectures) can shift trailing IEEE-754 bits or tie-sensitive discrete
  detector branches without constituting a SemVer breaking change.

### Numerical-behavior release notes

Every release that changes floating-point evaluation, discrete tie-breaking,
gradient numerics, or edge-case behavior documents the exact change, witness,
and measured drift against `mcgill_v1r0_audiolabs2020` in the GitHub Release
notes and records pinned-reference findings in
[verify2fmodel's reference ledger](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md).

### Zero-active-frame coverage contract

Under `mcgill_v1r0_audiolabs2020` (`DataBounds=1`), a silent, very quiet, or
very short reference retains zero McGill frames and yields canonical scores
`raw ≈ 118.530892825` and `clipped = 100.0` regardless of the degraded signal.
We keep exact canonical parity and expose coverage, so silent references need
not inflate benchmark averages unnoticed.

- `two_f_model(preds, target, ...)` and `TwoFModel` preserve canonical
  `mcgill_v1r0_audiolabs2020` parity (`clipped = 100.0` on zero-active-frame
  references).
- `two_f_model_details(reference=target, degraded=preds, ...)` explicitly
  exposes `active_frames` (`int64`, retained McGill frame count) and
  `has_active_reference` (`bool`, `active_frames > 0`).
- When clips may contain silent targets, evaluation scripts and `TwoFModel`
  callers should filter both tensors on `details.has_active_reference` before
  averaging or calling `metric.update(...)`. They should inspect output peaks
  on excluded silent-target clips separately.

With `return_coverage=True` we also return a named tuple of detached tensors
with the same example shape and device. The fields are
`modulation_eligible_frames`, `detected_frames`, `last_examined_sample`,
`unexamined_prediction_energy` and `clipping_status`. Energy uses float64
and the other fields use int64. The [coverage guide](README.md#check-coverage-before-averaging)
specifies their units, indexing and interpretation. The default six-field
result and the canonical calibration remain unchanged.

## Migration guide: `0.9.x` → `1.0`

Prior to `1.0`, the top-level `torch2fmodel` namespace mixed prediction-first
normalized entry points (`two_f_model(preds, target)`) with reference-first PCM
entry points (`score(reference, test)`, `score_batch(reference, test)`) and
low-level McGill internals (`mcgill_frames`, `mcgill_read_plan`, `adb_b`,
`avg_mod_diff_1b`, `temporal_spread`, `score_from_features`). Because PEAQ
masking and boundary detection are strongly asymmetric, exposing both argument
orders at the top level invited silent argument swaps.

In the unified API, all positional tensor calls use **`(preds, target)`**
(degraded/estimate first, clean reference second), and DSP-oriented
reference-first diagnostics use strictly keyword-only
**`two_f_model_details(reference=..., degraded=...)`**.

| `0.9.x` top-level API | `1.0` replacement | Notes |
| --- | --- | --- |
| `twof.two_f_model(preds, target, fs=48000, ...)` | `twof.two_f_model(preds, target, fs=48_000, ...)` | Unchanged; prediction/degraded first, reference second. |
| `twof.TwoFModel(fs=48000, ...)` | `twof.TwoFModel(fs=48_000, ...)` | Unchanged; requires `torch2fmodel[metrics]`. |
| `twof.score(reference_pcm, test_pcm)` | `twof.two_f_model_details(reference=reference_pcm.double() / 32768, degraded=test_pcm.double() / 32768, channel_dim=0)` | Keyword-only; returns `raw`, `clipped`, `avg_mod_diff_1b`, `adb_b`, `active_frames`, `has_active_reference`. Inputs round-trip exactly in `float64` via `/ 32768`; executes via the batched scorer, which agrees with the legacy scalar `score` path within the `4e-8` raw/clipped budget (not guaranteed bitwise identical). |
| `twof.score_batch(refs_pcm, tests_pcm, chunk_frames=16)` | `twof.two_f_model_details(reference=refs_pcm.double() / 32768, degraded=tests_pcm.double() / 32768, channel_dim=-2, chunk_frames=16)` | Same batched CPU/CUDA execution and unclipped `.raw` gradients. |
| `twof.features(reference_pcm, test_pcm)` / `twof.features_batch(...)` | `details = twof.two_f_model_details(reference=..., degraded=..., channel_dim=...)` | Read `details.avg_mod_diff_1b` and `details.adb_b`. |
| `len(twof.mcgill_read_plan(reference_pcm).retained)` | `twof.two_f_model_details(reference=target, degraded=preds, ...).active_frames` | Single-pass coverage count alongside `has_active_reference`. |
| `twof.score_from_features`, `FeatureScore`, `WaveformFeatures`, `McGillFrames`, `mcgill_frames`, `McGillRead`, `McGillReadPlan`, `mcgill_read_plan`, `TemporalSpread`, `temporal_spread`, `adb_b`, `avg_mod_diff_1b` | Removed from `torch2fmodel.__all__` | Use `two_f_model` or `two_f_model_details`. Internal submodules remain for repository tests and verify2fmodel observers without a SemVer stability guarantee. |
