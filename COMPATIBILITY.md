# Compatibility and Semantic Versioning Policy

We keep the public names and signatures of torch2fmodel 0.9.5 in 0.9.6 through 0.9.10, and
0.9.9 adds one name, `ShortClipWarning`.
Since 0.9.7 we refuse [some calls that 0.9.6 accepted](PACKAGE.md), because they
could return a wrong result or lose data. Other scoring code that uses the 0.9.5
public API needs no migration. **Training code that clamps predictions to 1 gets a
zero gradient there from 0.9.7 on,** because the score is constant above
32767/32768. Releases 0.9.2 through 0.9.6 gave such samples an inward gradient.
Change the clamp to `preds.clamp_(-1, 32767 / 32768)`, as [PACKAGE.md](PACKAGE.md)
says. In 0.9.8 no score changed, but [gradients changed where two values tie](PACKAGE.md).
In 0.9.9 ordinary calls keep their scores and gradients. Clips shorter than 2 seconds now give a
`ShortClipWarning`, which stops a program that turns warnings into errors.
In 0.9.10 scores and gradients stay those of 0.9.9. We remove `torch2fmodel.experimental`, which was never part of
the public API, with its [one option](README.md#waveform-gradients), a surrogate gradient.
We describe how to migrate from 0.9.4 and which versioning policy takes effect
with `1.0.0`.

> [!WARNING]
> **torch2fmodel 0.9.5 is a micro release that breaks code written for
> 0.9.4.** It removes the reference-first PCM functions and the McGill
> internals from the top-level namespace. `two_f_model` and `TwoFModel` keep
> their 0.9.4 signatures. Releases before `1.0.0` carry no compatibility
> guarantee, so a micro release can remove public names. To keep the old calls
> while you migrate, pin `torch2fmodel==0.9.4`.

<a id="migration-guide-09x--10"></a>

## Migrate from 0.9.4 to 0.9.5

In 0.9.4, the top-level `torch2fmodel` namespace mixed prediction-first
normalized entry points (`two_f_model(preds, target)`) with reference-first PCM
entry points (`score(reference, test)`, `score_batch(reference, test)`) and
low-level McGill internals (`mcgill_frames`, `mcgill_read_plan`, `adb_b`,
`avg_mod_diff_1b`, `temporal_spread`, `score_from_features`). PEAQ masking and
boundary detection are strongly asymmetric, so two argument orders at the top
level invited silent argument swaps.

In 0.9.5, all positional tensor calls use **`(preds, target)`** (degraded or
estimate first, clean reference second). Reference-first diagnostics use the
keyword-only **`two_f_model_details(reference=..., degraded=...)`**. A call to
a removed name fails at once. `twof.score_batch` and the other removed
attributes raise `AttributeError`, and `from torch2fmodel import score_batch`
raises `ImportError`. `twof.score(...)` raises `TypeError`, because
`twof.score` now resolves to an internal module.

Each call migrates in five steps.

1. Convert PCM counts (`int16`, or `float64` in PCM-count units) to normalized
   samples with `pcm.double() / 32768`. The division is exact in `float64`, so
   the scorer recovers the same counts.
2. Pass both signals by keyword, as `reference=` and `degraded=`.
3. If you passed `sample_rate=48000`, pass `fs=48_000`. `fs` accepts only the
   Python integer `48000`.
4. Keep channels joint with `channel_dim=0` for `[channels, samples]` or
   `channel_dim=-2` for `[batch, channels, samples]`. Without `channel_dim`,
   each channel scores as a separate mono clip.
5. Read `raw`, `clipped`, `avg_mod_diff_1b` and `adb_b` by name. The
   `TwoFModelDetails` result has six fields, so two-name unpacking such as
   `raw, clipped = ...` raises `ValueError`.

For one pair of `[channels, samples]` tensors, we make these changes.

```python
import torch2fmodel as twof

# 0.9.4, removed in 0.9.5
# raw, clipped = twof.score(reference_pcm, test_pcm, sample_rate=48000)

# 0.9.5
details = twof.two_f_model_details(
    reference=reference_pcm.double() / 32768,
    degraded=test_pcm.double() / 32768,
    fs=48_000,
    channel_dim=0,
)
raw, clipped = details.raw, details.clipped
```

The table maps each 0.9.4 call to its 0.9.5 replacement.

| 0.9.4 call | 0.9.5 replacement | Notes |
| --- | --- | --- |
| `twof.two_f_model(preds, target, fs=48000, ...)` | `twof.two_f_model(preds, target, fs=48_000, ...)` | Same signature. Predictions first, reference second. |
| `twof.TwoFModel(fs=48000, ...)` | `twof.TwoFModel(fs=48_000, ...)` | Same signature. Requires `torch2fmodel[metrics]`. |
| `twof.score(reference_pcm, test_pcm)` | `twof.two_f_model_details(reference=reference_pcm.double() / 32768, degraded=test_pcm.double() / 32768, channel_dim=0)` | Keyword-only. Returns `raw`, `clipped`, `avg_mod_diff_1b`, `adb_b`, `active_frames` and `has_active_reference`. Inputs round-trip exactly in `float64` through `/ 32768`. The call runs the batched scorer, which agrees with the old scalar `score` path within the `4e-8` raw and clipped budget and can differ in trailing bits. Empty inputs now raise `ValueError`. |
| `twof.score_batch(refs_pcm, tests_pcm, chunk_frames=16)` | `twof.two_f_model_details(reference=refs_pcm.double() / 32768, degraded=tests_pcm.double() / 32768, channel_dim=-2, chunk_frames=16)` | Same batched CPU and CUDA execution and unclipped `.raw` gradients. |
| `twof.features(reference_pcm, test_pcm)` / `twof.features_batch(...)` | `details = twof.two_f_model_details(reference=..., degraded=..., channel_dim=...)` | Read `details.avg_mod_diff_1b` and `details.adb_b`. |
| `len(twof.mcgill_read_plan(reference_pcm).retained)` | `twof.two_f_model_details(reference=target, degraded=preds, ...).active_frames` | Single-pass coverage count alongside `has_active_reference`. |
| `sample_rate=48000` on a removed function | `fs=48_000` | `fs` accepts only a Python `int`. `48000.0`, booleans and NumPy integers raise `TypeError`. |
| `raw, clipped = twof.score(...)` | `details = twof.two_f_model_details(...)`, then `details.raw` and `details.clipped` | Two-name unpacking of the six-field result raises `ValueError`. |
| `twof.score_from_features`, `FeatureScore`, `WaveformFeatures`, `McGillFrames`, `mcgill_frames`, `McGillRead`, `McGillReadPlan`, `mcgill_read_plan`, `TemporalSpread`, `temporal_spread`, `adb_b`, `avg_mod_diff_1b` | Removed from the top-level namespace | Use `two_f_model` or `two_f_model_details`. Internal submodules remain for our tests and verify2fmodel observers. They are outside the public API, and any release can change them. |

## Public API surface

In 0.9.5 through 0.9.8, the public namespace consists of exactly the four names
in the table below and the lazily resolved `torch2fmodel.__version__` attribute.
Since 0.9.9 we have [`ShortClipWarning`](#short-clip-warning). `torch2fmodel.__all__` lists every public name except
`__version__`. We omit `__version__` from `__all__` so
that `from torch2fmodel import *` does not overwrite a caller's `__version__`.

| Symbol | Kind | Contract |
| --- | --- | --- |
| `two_f_model(preds, target, fs=48_000, *, channel_dim=None, chunk_frames=16)` | Function | Full-reference perceptual quality score in `[0, 100]` (`higher_is_better=True`). Strictly PyTorch/TorchMetrics `(preds, target)` positional order (degraded/estimate first, clean reference second). |
| `two_f_model_details(*, reference, degraded, fs=48_000, channel_dim=None, chunk_frames=16, return_coverage=False)` | Function | Strictly keyword-only diagnostic helper returning `TwoFModelDetails` by default or `(details, coverage)` when requested. Rejects positional arguments with `TypeError` so DSP callers cannot swap asymmetric inputs. |
| `TwoFModelDetails` | `NamedTuple` | Typed return container of `two_f_model_details` with fields `(raw, clipped, avg_mod_diff_1b, adb_b, active_frames, has_active_reference)`. |
| `TwoFModel(fs=48_000, *, channel_dim=None, chunk_frames=16, **kwargs)` | `torchmetrics.Metric` | Stateful metric subclass (`higher_is_better=True`, `is_differentiable=True`, `full_state_update=False`) using `(preds, target)` order in `forward` and `update`. Lazily imported; requires the optional `torch2fmodel[metrics]` extra. |
| `torch2fmodel.__version__` | `str` (module attribute) | Installed package version string (lazily resolved; not in `__all__`). |

From 0.9.7 on, `TwoFModelDetails` also has three helpers. **Releases through 0.9.6
lack them.** The six tuple fields, their order and their values are unchanged.
We plan to cover the helpers by the `1.x` policy.

| Helper | Contract |
| --- | --- |
| `details.require_score()` | Method without arguments. Returns `clipped`, or raises `ValueError` if any example retained zero frames. The check synchronizes a CUDA result. |
| `details.score_or_nan` | Property. Returns `clipped` with `NaN` for each example that retained zero frames. A loss that reads a `NaN` entry gets `NaN` derivatives for that example's `degraded` waveform. Shape, dtype and device match `clipped`. |
| `details.profile` | Property. Returns the `str` `"mcgill_v1r0_audiolabs2020"`, the only supported profile. |

Code that must run on 0.9.5 or 0.9.6 can use `details.has_active_reference` with
`details.clipped`.

<a id="short-clip-warning"></a>

In 0.9.9 we add a fifth name, `ShortClipWarning`. It is a subclass of `UserWarning`. The scoring functions and
`TwoFModel` give it for clips shorter than 2 seconds. Its text and its limit can change in any release.

Submodules under `torch2fmodel.*` (including `torch2fmodel.batch`,
`torch2fmodel.frames`, `torch2fmodel.read_plan`, `torch2fmodel.reducers`,
`torch2fmodel.score`, `torch2fmodel.temporal`, and `torch2fmodel.waveform`) are
internal implementation modules maintained for internal tests and
[verify2fmodel](https://github.com/turian/verify2fmodel) observers. They are
outside the public API, so any release can change or reorganize them,
including a minor or patch release in `1.x`.

## Semantic Versioning (`1.x`): API + reference-tolerance SemVer

This policy takes effect with `1.0.0`. Releases before `1.0.0`, including
0.9.10, carry no compatibility guarantee.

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
- **Numerical tolerances:** We apply the [forward checks](#how-we-check-forward-scores)
  to the pinned reference profile for ordinary active-reference inputs.
- **No cross-version bitwise guarantee:** Compiler, PyTorch, BLAS/FFT library,
  and kernel changes across `1.x` (or across CPU vs. CUDA and GPU
  architectures) can shift trailing IEEE-754 bits or tie-sensitive discrete
  detector branches without constituting a SemVer breaking change.

### How we check forward scores

For the `1.x` contract we compare CPU and CUDA separately with McGill on
aligned 48 kHz PCM16 inputs represented in `float64`. We use the same ordered
channels, retained frames and calibration in both paths. We check absolute
error on **each** active example before averaging. The limits include their
endpoints. The relative tolerance is zero.

| Field | Maximum absolute difference |
| --- | ---: |
| `avg_mod_diff_1b` | `1e-8` |
| `adb_b` | `1e-9` |
| `raw` | `4e-8` points |
| `clipped` | `4e-8` points |

We check [both scores and both features](https://github.com/turian/verify2fmodel/blob/01e202022ff7cb846dcb2a55d80176d6e25a45d0/adapters/odaq/checks.rs).
Two predictions can both clip to 100 while their raw scores disagree.
The [182 SASSEC targets](https://github.com/turian/verify2fmodel/blob/01e202022ff7cb846dcb2a55d80176d6e25a45d0/docs/comparison.md#what-the-182-comparisons-measure)
use a separate comparison because the published table rounds scores to
three decimals. We accept an absolute difference of at most `0.0005` points
on each of 168 interior targets and require exactly 100 on all 14 identity pairs.

We report discrete decisions and local waveform gradients separately.
For example, [the 0.9.5 CUDA runs](https://github.com/turian/verify2fmodel/tree/v0.9.5/results/torch2fmodel/0.9.5)
met the SASSEC targets on all eight GPU models. All eight disagreed with
the scalar CPU path on three frozen detector cases and on the sustained
samplewise gradient. We retain these failures in the record. We treat
backpropagation as experimental and check the effect of a branch change
on the forward fields before claiming score agreement.

### Numerical-behavior release notes

Every release that changes floating-point evaluation, discrete tie-breaking,
gradient numerics, or edge-case behavior documents the exact change, witness,
and measured drift against `mcgill_v1r0_audiolabs2020` in the GitHub Release
notes and records pinned-reference findings in
[verify2fmodel's reference ledger](https://github.com/turian/verify2fmodel/blob/01e202022ff7cb846dcb2a55d80176d6e25a45d0/docs/reference-bugs.md).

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
- When every pair must contribute, we withhold the mean if
  `details.has_active_reference.all()` is false. For an active-only statistic
  we filter both inputs before `metric.update(...)` and report how many pairs
  qualified out of the total. A positive count can still miss an addition
  near either end. For physical changes we report the aligned waveform
  difference over every pair, including silent targets.
- The public calls have no profile switch. We document the
  [frame choice and its limits](README.md#score-normalized-model-outputs).

With `return_coverage=True` we also return a named tuple of detached tensors
with the same example shape and device. The fields are
`modulation_eligible_frames`, `detected_frames`, `last_examined_sample`,
`unexamined_prediction_energy` and `clipping_status`. Energy uses float64
and the other fields use int64. The [coverage guide](README.md#check-coverage-before-averaging)
specifies their units, indexing and interpretation. The default six-field
result and the canonical calibration remain unchanged.
