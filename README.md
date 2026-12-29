# torch2fmodel

**torch2fmodel scores audio quality with the 2f-model in native PyTorch.**
Give it degraded audio and an aligned 48 kHz reference. It returns one
score per clip on a scale of 0 to 100. Higher scores predict better quality
when the reference has active frames.

The scorer reproduces the [April 2020 AudioLabs recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
for [McGill `PQevalAudio` Basic v1r0](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf)
(Kabal, 2002; v2, 2003), which derives from [ITU-R BS.1387-1](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf).
[ITU-R BS.1387-2 (2023)](https://www.itu.int/rec/R-REC-BS.1387-2-202305-we/en) later superseded that recommendation.
Scoring runs in `float64` on CPU or GPU, accepts batches and provides experimental,
branch-conditioned [waveform gradients](#waveform-gradients).
[verify2fmodel](https://github.com/turian/verify2fmodel) formally verifies selected discrete rules of the model.

## The good, the bad and the ugly

We match McGill's program, its limits included, and fix only plain faults such as crashes.

**Good**

- **It matches the original program.** Across 182 SASSEC pairs and 210 ODAQ trials, scores on CPU stay within
  2.14 × 10⁻¹⁴ points of McGill's, and we reproduce [all 182 published scores](#implementation-status).
- **It scores batches on a GPU.** On an A100, a batch of eight ran [7.6 times as fast](#our-contribution) as one clip at a time.
- **It gives gradients** for the degraded audio, [checked against finite differences](#waveform-gradients).

**Bad**

- **One of the two features skips the first 0.512 s,** which is half of a one-second clip. We made such a clip 20 dB
  quieter for 0.4 s. It scored 32 with the drop in its first half and 6 with the same drop in its second half. To notice, look for our
  `ShortClipWarning` below 2 seconds (from 0.9.9 on), or read `coverage.modulation_eligible_frames`.
  [More on short clips](#short-clips-and-the-first-half-second).
- **Sound above 18 kHz does not count, and sound near 0 Hz hardly does.** A 20 kHz tone with more power than the whole
  reference scored 100. To notice, compare those bands yourself. [What we measured](#psychoacoustic-blind-spots-and-cross-corpus-summary).
- **A small delay costs a lot.** A shift of 1 ms scored 87 and one of 10 ms scored 61. Align the clips first.
- **An optimizer can be led away from the reference.** In 9% of our runs the score rose while the signal-to-noise
  ratio fell. To notice, track a waveform or spectral error as well. [More on gradients](#waveform-gradients).

**Ugly: the first four can score 100**

- **Noise before the reference's first sound or after its last.** Loud noise scored 100 when it stopped 0.2 s before the first sound, and
  when it started 0.05 s after the last. [`coverage.unexamined_prediction_energy`](#check-coverage-before-averaging) shows only noise after
  the end.
- **Very quiet audio.** One pair at a signal-to-noise ratio of 20 dB scored 48 at a level of -15 dBFS RMS and 100 at -63. To notice, raise
  both signals by the same gain and score again.
- **Reversed polarity,** of a whole clip or of one stereo channel. To notice, check the sign of the correlation, or
  compare the mono mixes. [What we measured](#psychoacoustic-blind-spots-and-cross-corpus-summary).
- **Anything at all against a silent reference.** To notice, call `details.require_score()`, which
  [raises an error](#check-coverage-before-averaging) when no frame was scored.
- **A small crafted change can cost a lot.** One change 45 dB below the reference cut the raw score from 118 to 61 (the clipped score
  from 100 to 61), where random noise of the same power left 117.
  [What we measured](#psychoacoustic-blind-spots-and-cross-corpus-summary).

**One check shows the cases listed here: compute the signal-to-noise ratio too.** For each wrong 100 above it was 20 dB or less. So look
closer at a 100 with a low ratio, and at a low score with a high one. **It does not show every case of the same kind.** A tone with noise
at 30 dB scored 100 at a level of -51 dBFS RMS and 3 at -15. Quiet noise before the first sound scored 100 at 48 dB. For quiet audio,
raising the level is the better check.

This README describes torch2fmodel 0.9.10. It removes [one experimental option](#waveform-gradients) and
otherwise scores and trains like 0.9.9. Since 0.9.9 torch2fmodel [scores plain waveforms and copies metrics
correctly](#waveform-gradients) inside `torch.func.functionalize`, with a few refusals and one rare
exception, and gives a [`ShortClipWarning`](#short-clips-and-the-first-half-second) below 2 seconds. Ordinary
calls still return the scores and gradients of 0.9.8. In 0.9.7 and earlier, [rounding can choose the gradient](docs/support-matrix.md#which-published-results-are-wrong-in-097)
where two values tie. The [latest qualification report](docs/support-matrix.md) covers
[0.9.10](https://github.com/turian/torch2fmodel/releases/tag/v0.9.10), and we link the report
of each later version from its [release notes](https://github.com/turian/torch2fmodel/releases).

Since 0.9.7 the details result has `require_score()`, `score_or_nan` and
`profile`, and [some calls that 0.9.6 accepted raise an error](PACKAGE.md). On 0.9.5
and 0.9.6, check `details.has_active_reference` before using `details.clipped`.

> [!WARNING]
> **torch2fmodel 0.9.5 removed the reference-first PCM functions and McGill
> internals from the top-level namespace.** Code written for 0.9.4 that calls
> `twof.score`, `score_batch`, `features`, `features_batch`,
> `mcgill_read_plan`, `score_from_features` or another removed name raises
> `AttributeError`, `ImportError` or `TypeError` after the upgrade.
> `two_f_model` and `TwoFModel` keep their 0.9.4 signatures. To migrate,
> divide PCM counts by 32,768, pass both signals by keyword to
> `two_f_model_details`, rename `sample_rate=` to `fs=` and keep channels
> joint with `channel_dim`.
>
> ```python
> import torch
> import torch2fmodel as twof
>
> wave = ((torch.arange(96_000) // 24) % 2 * 2 - 1) * 8192
> reference_pcm = wave.to(torch.int16).repeat(2, 1)
> test_pcm = torch.zeros_like(reference_pcm)
>
> # 0.9.4, removed in 0.9.5. Inputs are [channels, samples] PCM counts.
> # raw, clipped = twof.score(reference_pcm, test_pcm)
>
> # 0.9.5
> details = twof.two_f_model_details(
>     reference=reference_pcm.double() / 32768,
>     degraded=test_pcm.double() / 32768,
>     fs=48_000,
>     channel_dim=0,
> )
> raw, clipped = details.raw, details.clipped
> ```
>
> To defer the change, pin `torch2fmodel==0.9.4`. The
> [migration guide](COMPATIBILITY.md#migrate-from-094-to-095) maps every
> removed name.

## What we plan to keep stable in 1.x

We propose to keep the [published 0.9.5 API](https://github.com/turian/torch2fmodel/releases/tag/v0.9.5)
for scoring. The [compatibility policy](COMPATIBILITY.md) starts at 1.0.0.
It covers the documented top-level calls and result fields. Internal modules
can change in any release.

- We pass the **estimate first** to `two_f_model(preds, target)`. Both inputs
  follow the [48 kHz tensor rules](#score-normalized-model-outputs). Each
  `[..., time]` pair returns a `float64` tensor shaped `[...]` on the input
  device. With `channel_dim=-2` we score one or two channels jointly and
  remove that axis. The optional `TwoFModel` metric averages clipped scores.
- We use `two_f_model_details(reference=target, degraded=preds)` for diagnostics.
  The `TwoFModelDetails` tuple holds four `float64` tensors (`raw`, `clipped`,
  `avg_mod_diff_1b`, `adb_b`), `active_frames` (`int64`) and
  `has_active_reference` (`bool`). All have the score shape and device.
  With `return_coverage=True` we receive `(details, coverage)`.

> [!CAUTION]
> **[Some wrong answers score 100](#the-good-the-bad-and-the-ugly),** so we
> [check coverage before averaging](#check-coverage-before-averaging).
> **Training remains experimental.** Clipping gives zero gradient outside
> the score range. Even inside it, a [quiet prediction gave zero gradient](https://github.com/turian/torch2fmodel/issues/309)
> and [a local step could move away from the reference](https://github.com/turian/torch2fmodel/issues/333).
> We avoid using the score as the sole training loss.

## Background

The [2f-model](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS)
([Kastner & Herre, WASPAA 2019](https://doi.org/10.1109/WASPAA.2019.8937179);
[Kastner, 2024 PhD thesis, §§7.8.1–7.8.3](https://open.fau.de/server/api/core/bitstreams/5945068f-8675-43db-826d-0439457c9519/content))
estimates perceptual audio quality relative to an aligned reference recording
using the [April 2020 AudioLabs recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
fitted to McGill `PQevalAudio` Basic v1r0 (Kabal, 2002; v2, 2003), derived from
ITU-R BS.1387-1 (superseded by ITU-R BS.1387-2 in 2023). The published scores of
SASSEC, the Stereo Audio Source Separation Evaluation Campaign (a benchmark of
source separation systems), come from that calibration table. Reproducing them therefore verifies
numerical parity with the table. It does not test perceptual generalization to
unseen audio.

- When frames qualify for comparison, higher scores on the 0–100 scale
  indicate better predicted quality.
- The [2f-model’s two features](https://github.com/turian/torch2fmodel/blob/main/docs/research.md#from-a-waveform-to-two-features)
  measure modulation differences (`AvgModDiff1B`) and distortion audibility (`ADBB`).
- In a [study of 14 listening tests](https://arxiv.org/abs/2110.11438),
  **Torcoli, Kastner & Herre (IEEE/ACM TASLP 2021)** found that the
  2f-model ranked first in aggregate correlation with listener ratings
  in both audio coding and source separation. Their pooled corpus overlaps
  with the SEBASS/SASSEC calibration lineage.

**However,** [McGill’s PQevalAudio](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf),
[audioeval-rs](https://github.com/valadaptive/audioeval-rs) and
[Seabass](https://github.com/kwatcharasupat/2f-model) offer neither GPU-accelerated
batch scoring nor backpropagation in PyTorch. We found no published formal
verification of their specifications or reference code.

[verify2fmodel](https://github.com/turian/verify2fmodel) tests our reading of the published specification against the implementations.

- A loud square wave [scored 100 against a silent reference](https://github.com/turian/verify2fmodel/issues/99#issuecomment-7743702110).
  [Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2)
  previously noted this boundary-detection behavior on silent references and
  used a boundary-disabled variant for dialogue remixing.
  [ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67)
  permits excluding inactive reference frames. torch2fmodel preserves
  McGill’s active `DataBounds=1` profile for reference parity.
- At the PCM16 rounding boundary of 40.5 counts, increasing the reference
  by one float64 step
  [lowered the score from 100 to 14.93](https://github.com/turian/verify2fmodel/issues/99#issuecomment-7743702110).
- On a signal with late activity, [McGill retained five frames and Seabass four](https://github.com/turian/torch2fmodel/tree/main/experiments/upstream-paper#results-on-four-pinned-implementations).
  Our reading of the specification predicts seven.

## Our contribution

In 0.9.10, torch2fmodel matched all [182 published SASSEC calibration scores](#implementation-status)
to three decimal places on CPU and on each of eight tested CUDA GPUs.
Releases 0.9.2 through 0.9.9 matched them too. This match verifies numerical
parity with the AudioLabs reference table. It does not test generalization
to unseen audio.

In a separate A100 benchmark of eight 1.37-second stereo pairs, batched
PyTorch on A100 scored `176.8 clips/s`. That is [7.6× the
forward throughput of sequential batch-1 PyTorch on A100 (`23.3 clips/s`)](https://github.com/turian/torch2fmodel/blob/main/docs/performance.md).
Batch-1 A100 trailed one-thread CPU (`28.1 clips/s`). That study timed no
native C or Rust scorer.

[Gradient checks](https://github.com/turian/torch2fmodel/blob/main/docs/verification.md#a100-comparisons)
passed with fixed branches. In 0.9.3 through 0.9.10, full sustained CPU gradients
passed with zero failed coordinates. In 0.9.8 through 0.9.10, sustained CUDA gradients passed too,
on all eight GPUs. In 0.9.3 through 0.9.7 they differed
beyond tolerance at 41,954–46,720 of 131,072 coordinates.
In 0.9.2, CPU also passed with zero failed coordinates, and CUDA differed at
46,063–47,412 of 131,072 coordinates.

In [verify2fmodel](https://github.com/turian/verify2fmodel) we use
[Lean proofs](https://github.com/turian/verify2fmodel/blob/main/formal/aeneas/GateRefinement.lean)
and executable tests to find discrepancies between the published
specification, McGill’s reference code, independent implementations,
and downstream evaluation assumptions (such as whether a perfect score means
any audio was compared).
The theorem in that file covers one scalar rule, the activity test on five
integers: for any five 16-bit values the extracted Rust returns the same
yes-or-no answer as our definition, which asks whether their magnitudes sum to
more than 200. It says nothing about the rest of the scorer or about the
PyTorch code.
The verifier pins [the tools that extract its Rust into Lean](https://github.com/turian/verify2fmodel/blob/main/extraction.toml)
and states [its five-sample gate](https://github.com/turian/verify2fmodel/blob/main/formal/lean/PcmBounds.lean)
over signed PCM16 samples, from −32,768 to 32,767.

### Known limitations of torch2fmodel

- **Identical inputs can lose to a changed prediction.** The normalized
  interface rounds only the reference to PCM16. In [one CPU test of 0.9.0](https://github.com/turian/verify2fmodel/issues/167),
  identical inputs scored 96.84. Rounding the prediction too raised the score to 100.
- **Through 0.9.7, CUDA batching can change gradients on tie-sensitive signals.**
  In 0.9.8 we [fixed this and the detector signs below](https://github.com/turian/torch2fmodel/pull/694): a difference that
  rounding decides now has a zero derivative and no sign. The sustained gradients
  and all five frozen cases passed on eight GPUs in the
  [0.9.8](https://github.com/turian/verify2fmodel/blob/v0.9.8/results/torch2fmodel/0.9.8/cuda.json),
  [0.9.9](https://github.com/turian/verify2fmodel/blob/v0.9.9/results/torch2fmodel/0.9.9/cuda.json) and
  [0.9.10](https://github.com/turian/verify2fmodel/blob/v0.9.10/results/torch2fmodel/0.9.10/cuda.json) CUDA sweeps.
  A signal whose real differences lie near the limit for a tie can still give two
  devices different gradients, so the CPU remains our reference.
  Two channels that agree up to rounding now share the gradient of their maximum. In
  [0.9.7](https://github.com/turian/verify2fmodel/tree/v0.9.7/results/torch2fmodel/0.9.7),
  as in 0.9.3 through 0.9.6, full sustained CPU gradients passed with 0 failed coordinates
  and 0 branch changes. Samplewise CUDA gradients differed from scalar
  gradients at 41,954–46,720 of 131,072 samples across eight GPUs
  ([0.9.7 CUDA sweep](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/cuda.json)).
  Historically in 0.9.0,
  [batched gradients exceeded tolerance](https://github.com/turian/verify2fmodel/blob/main/docs/comparison.md#what-failed-on-our-wheel)
  at 29,165 samples on CPU and 59,804 on an A100 when compared with
  [individual CPU gradients](https://github.com/turian/torch2fmodel/issues/250).
- **Through 0.9.7, detector decisions can differ across devices.** In the
  [0.9.7 eight-GPU sweep](https://github.com/turian/verify2fmodel/blob/v0.9.7/results/torch2fmodel/0.9.7/cuda.json),
  as in 0.9.3 through 0.9.6, frozen-challenge cases A–C failed strict `signed_dB` sign
  comparison at frame 85 (band 101), identically on all eight GPUs.
  Historically in 0.9.0,
  [five synthetic A100 tests](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7734396333)
  disagreed with CPU at 141 detector positions. Both devices assigned zero
  detection probability at every affected position.
- **Consumer and inference GPUs throttle `float64`.** torch2fmodel computes in
  `float64`. Datacenter GPUs with a 1:2 theoretical FP64:FP32 arithmetic ratio
  (such as NVIDIA A100, H200 and B200, measured on A100 40 GB) accelerate
  batched scoring. Inference and consumer GPUs have much lower theoretical
  FP64:FP32 throughput (1:32 on T4, 1:64 on L4, L40S and consumer RTX
  30xx/40xx/50xx GPUs). On a `MEASURED` NVIDIA L4 (`1:64` FP64), unbatched
  `B = 1` scoring in `0.9.3` (`17.0x–17.6x` RTF) trailed `8`-thread CPU (`22.8x–23.9x` RTF),
  although this gap does not isolate FP64 throttling. Large batches
  (`B = 64 × 10 s`) still reach `656.5x` RTF
  ([docs/performance.md](docs/performance.md#modal-l4-and-cpu-frontier-vs-mcgill-octave)).
  T4, L40S and consumer RTX throughput remain `UNMEASURED`.
- **Batching can slow CPU scoring.** In a [single-thread benchmark](docs/performance.md),
  we scored eight 1.37-second stereo pairs. Throughput fell from 28.1 pairs
  per second with individual calls to 26.6 with one batch.

## Install

We require PyTorch 2.8+ on Python 3.11–3.14 and PyTorch 2.15+ on
Python 3.15 and later. Earlier PyTorch builds can
[crash in a worker thread](https://github.com/turian/torch2fmodel/issues/330)
on Python 3.15, even in a single tensor operation. We check concurrent
scoring with PyTorch 2.13 on Python 3.11–3.14, 2.14.1 and 2.15 on
Python 3.13, and 2.15 on Python 3.15 in Linux CPU CI.

For CUDA,
install a compatible [PyTorch build](https://pytorch.org/get-started/locally/)
first.

```sh
python -m pip install torch2fmodel
```

For the stateful `TwoFModel` class (`torchmetrics.Metric`, `MetricCollection`
and distributed synchronization), install the optional `metrics` extra
(`torchmetrics>=1.7`):

```sh
python -m pip install "torch2fmodel[metrics]"
```

Scoring requires no model download, MATLAB or Octave.

## Score normalized model outputs

> [!IMPORTANT]
> **Unified PyTorch/TorchMetrics `(preds, target)` convention.** Both
> `two_f_model(preds, target, fs=48_000)` and `TwoFModel(fs=48_000)(preds, target)`
> take the **predicted/degraded audio first** and the **clean reference second**.
> Both compute a full-reference perceptual quality score with
> `higher_is_better=True`. For DSP diagnostics (raw unclipped score,
> `AvgModDiff1B`, `ADBB`, `active_frames` and `has_active_reference`), call
> `two_f_model_details(reference=..., degraded=...)`. It accepts keyword
> arguments only and rejects positional ones, so callers cannot swap the
> asymmetric inputs. [COMPATIBILITY.md](COMPATIBILITY.md) gives the public API,
> the [0.9.4 → 0.9.5 migration guide](COMPATIBILITY.md#migrate-from-094-to-095)
> and the versioning policy that takes effect with 1.0.0.

**We [check coverage before averaging](#check-coverage-before-averaging).** All package
scorers use the historical `mcgill_v1r0_audiolabs2020` rule. The reference
selects the boundaries. Neither `reference=` nor `return_coverage=True`
switches profiles. We compare two mono pairs at 48 kHz. Releases through 0.9.6
lack `profile`, `score_or_nan` and `require_score()`, so this example needs 0.9.7 or later.

```pycon
>>> import torch
>>> import torch2fmodel as twof
>>> wave = ((torch.arange(96_000) // 24) % 2 * 2 - 1).float() * 0.25
>>> preds = torch.stack([wave, wave])
>>> target = torch.stack([wave, torch.zeros_like(wave)])
>>> details, coverage = twof.two_f_model_details(
...     reference=target, degraded=preds, fs=48_000, return_coverage=True)
>>> details.profile
'mcgill_v1r0_audiolabs2020'
>>> details.active_frames.tolist()
[93, 0]
>>> details.score_or_nan.tolist()
[100.0, nan]
>>> details.clipped.tolist()  # Historical output for replication
[100.0, 100.0]
>>> match = twof.two_f_model_details(reference=wave, degraded=wave)
>>> match.require_score().item()
100.0
>>> details.require_score()  # One pair of the mixed batch retained no frames.
Traceback (most recent call last):
  ...
ValueError: No retained reference frames for at least one example. Inspect score_or_nan and has_active_reference before aggregating.
>>> # Releases through 0.9.6 lack require_score(), so there we test coverage ourselves.
>>> mean = details.clipped.mean() if details.has_active_reference.all() else None
>>> print(mean)
None
>>> if details.has_active_reference[0]:
...     twof.two_f_model(preds[0], target[0]).item()
100.0
>>> (preds.double() - target.double()).square().mean(-1).tolist()
[0.0, 0.0625]

```

The first pair matches. In the second, the prediction adds a 1 kHz square
wave to silence. The historical output is 100 in both cases. Only the
first comparison retained any frames. We withhold the all-pairs mean.
If the study concerns additions during
silence, we keep every pair and report the aligned mean squared difference
at the original gain. It measures physical change. An output peak describes
only the level of the prediction. A score of 100 cannot
establish waveform equality or inaudibility, even when frames contributed.

[Torcoli et al. (§2.1)](https://arxiv.org/pdf/2107.10151#page=2) disabled
boundary detection for a different 2f variant. We [compare the schedules](https://github.com/turian/verify2fmodel/pull/413)
separately. We use one rule across a dataset. Switching only on empty
rows would miss additions outside the boundaries of active references.

Use aligned, nonempty, dense strided float32 or float64 tensors of the same
shape on the same CPU or CUDA device. Sparse, jagged and nested layouts raise
`TypeError`. We reject nonfinite samples and values outside
[−1, 1]. If the original rate differs, resample both signals together,
preserve their alignment and check the range after filtering. The integer
`fs=48000` describes the samples we receive. It does not resample them.
Both `two_f_model` and `TwoFModel` require a Python integer `fs=48000` and
reject floats such as `48000.0`, booleans and NumPy integers with `TypeError`.

Each leading index in `[..., time]` gets its own score. For joint stereo,
pass `channel_dim=-2` to the function or constructor. This turns `[B, 2, T]`
into `[B]` and `[2, T]` into a scalar. Without it, `[2, T]` means two mono clips.
`TwoFModel` validates `fs`, `channel_dim` and `chunk_frames` at construction.

When a call has several faults, the first failing check decides the error.
`two_f_model()` and `two_f_model_details()` check `fs` and `chunk_frames`
first, then layout and dtype, shape, device, `channel_dim` and sample range.
The lower-level `torch2fmodel.batch.score_batch()` and `features_batch()`
check `sample_rate`, then layout, a supported device, dtype, shape and a shared
device, and only then
`chunk_frames` and sample range.

`update`, `forward`, `merge_state` and `reset` are all-or-nothing on one process. If one raises,
including through a `KeyboardInterrupt`, the metric either took the whole change or keeps its
earlier local sum, count and cached results, and PyTorch's grad mode is restored. A caller inside
`torch.inference_mode()` keeps that mode until its own block ends, and an interrupt does not leave
the thread in it afterwards. A second interrupt during that restoration can skip it.

`TwoFModel` does not double-count under `torch.utils.checkpoint.checkpoint`.
This holds for `use_reentrant=True` and `use_reentrant=False`, including
`early_stop=False`, `dist_sync_on_step=True`, downstream operations that save
the metric output and direct `update` calls. We also test a reentrant checkpoint
inside a non-reentrant one. We detect the active backward
graph task with `torch._C._current_graph_task_id() != -1`. During that task,
`forward` runs unchanged, which preserves the exact autograd graph and saved
tensors, and then restores persistent state (`sum_score`, `total`,
`update_count`, cached outputs and flags). Direct `update` calls return without
accumulating. Selective checkpointing hands saved results to operations by their
order, so under it a direct `update`, and `compute()` outside `forward`, run outside
torch dispatch modes. While selective checkpointing is active, your own dispatch
mode does not see them either. PyTorch exposes no public recomputation predicate, so
this check has three scope limits.

- Calls inside a tensor or module backward hook, or inside a custom
  `torch.autograd.Function.backward`, also see an active graph task. `forward`
  still returns the batch mean, but persistent state updates are skipped and
  `update` is a no-op.
- A `compute()` inside a checkpointed region reads the totals again on
  recomputation. Do not change the metric between the forward and backward pass
  if the gradient depends on that value.
- Only `forward` and `update` are guarded. `merge_state`, `reset` and
  `load_state_dict` inside a checkpointed region execute again on
  recomputation, so call them outside the checkpointed region.
- Reading a saved tensor of a non-reentrant checkpoint outside backward (for
  example `loss.grad_fn._saved_self`) triggers recomputation outside an active
  backward graph task. This check does not catch it.

Do not apply `torch.func.jvp` or `torch.func.jacfwd` to the backward pass of a
non-reentrant checkpoint. PyTorch can then return a wrong gradient without an
error, with all checkpoint options at their defaults and whether or not the
region calls our scores. Two known triggers are a checkpoint nested inside
another, and a gradient penalty inside the region that differentiates at a
detached point. Other regions may trigger it too. Upgrading does not avoid this:
we reproduced wrong values from 2.8 to 2.16. Neither `determinism_check` nor
`set_checkpoint_early_stop(False)` guards against every case. Plain backward gave
the right gradient in every case we tried. So did
`torch.autograd.forward_ad.dual_level` around the backward pass, with the
gradient taken by `torch.autograd.grad`; do not use `.backward()` there. We add
no error of our own, because a score cannot tell whether forward mode will
follow, and an affected checkpoint need not call torch2fmodel.
[`tests/test_compat_safety.py`](tests/test_compat_safety.py) pins one example of
each trigger.

We multiply both signals by 32,768 in float64, round the target to
nearest-even PCM16 and cap both signals at 32,767 counts. Predictions keep
fractional counts and local gradients through the selected branches. The score
is flat for a prediction sample in `(32767/32768, 1]`, so that sample receives
zero gradient. If your optimizer projects onto the valid range, use
`preds.clamp_(-1, 32767 / 32768)`. The scores are identical to those from
`clamp_(-1, 1)`, and samples at that upper bound keep their inward gradient.
Releases 0.9.2 through 0.9.6 passed an inward gradient here. If you project to
1 and optimize 2f alone, samples that reach 1 stay there.
[`tests/test_gradient_direction.py`](tests/test_gradient_direction.py) checks
both against finite differences.

Spectral power is calibrated to a hardcoded **`L_p = 92 dB SPL`** full-scale
sine level
([ITU-R BS.1387-1 §2.1.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
[`torch2fmodel/power.py:16`](torch2fmodel/power.py#L16)). We apply no gain or
loudness normalization, so a digital gain change shifts masking thresholds and
scores directly. The return value is clipped to 0–100, with zero gradient on
the saturation plateau. For raw unclipped scores, per-feature values and
reference-activity coverage, use
`two_f_model_details(reference=target, degraded=preds, fs=48_000)`.

## Check coverage before averaging

A very quiet or short reference can also leave zero retained frames and
saturate the historical score at 100. Filtering out every 100 would discard
genuine matches, so check reference coverage instead.
[Torcoli et al. (WASPAA 2021, §2.1)](https://arxiv.org/pdf/2107.10151#page=2)
disabled boundary rejection for dialogue remixing on silent targets, and
[ITU-R BS.1387-1 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67)
permits excluding inactive reference frames. torch2fmodel retains McGill’s
active `DataBounds=1` profile for reference parity.

From 0.9.7 on, we use `details.require_score()` for a single score or
`details.require_score().mean()` for an all-pairs mean. Both raise
`ValueError` if any example retained zero frames. Checking that condition
synchronizes a CUDA result. For a batch with missing measurements,
`details.score_or_nan` keeps the shape, device and every covered score. A loss
that reads a missing entry gets NaN derivatives for that example's waveform,
and indexing the entry out leaves them zero.
An ordinary mean propagates the missing value. Using `nanmean` would
silently restrict the study to covered pairs.

Call `twof.two_f_model_details(reference=target, degraded=preds, fs=48_000)` to
inspect `details.active_frames` (retained McGill frame count per example) and
`details.has_active_reference` (`active_frames > 0`) alongside canonical
historical `raw` and `clipped` scores in a single pass. If we specifically want an **active-only mean**, we
report the eligible count and total. We filter both inputs before calling
`TwoFModel` or `update` because the metric counts every example supplied.
We skip empty batches and withhold that mean if none qualify. Filtering
changes the population and can hide the additions under study.

An active reference can still leave a prediction suffix outside the score.
For example, when activity ends at sample 32,767 of a 65,536-sample clip,
frames 0–31 use windows through sample 33,791. Full-scale prediction noise
on the remaining 31,744 samples (48.4%) can coexist with a score of 100.

The same can happen before the reference starts. We put loud noise into the first half second of a clip whose
reference starts after one second of silence. The score is 100, and no coverage field measures that noise: 94 of 140 frames
count, as they would without it. To catch both ends, compare the energy of the two signals, or their signal-to-noise ratio, over the whole clip.

On clips shorter than 25,600 samples, no retained frame reaches absolute
frame 24. Only ADBB can contribute a difference on those clips.

**The raw score can then be flat, and its gradient zero.** ADBB takes one value,
0, while no retained frame has a detection probability above 0.5, and one value,
−0.5, while every level difference in the detected frames stays under 1 dB. On a short clip
in either state, `.raw` itself does not move with the prediction, so its zero
gradient is correct. The same holds for any length when the reference retains no
frames. An optimizer gets no direction from such a clip, so we check
`coverage.modulation_eligible_frames`, `coverage.detected_frames` and
`details.adb_b`.

From 0.9.5 on, we can inspect coverage in the same scoring pass.

```python
details, coverage = twof.two_f_model_details(
    reference=target, degraded=preds, return_coverage=True
)
print(coverage.last_examined_sample, coverage.unexamined_prediction_energy)
```

For each example, `last_examined_sample` gives the inclusive zero-based end
of the planned physical scoring windows, including preroll (−1 if empty).
Batch tiles can process extra masked frames. We sum squared normalized input
predictions across channels after that end, before PCM scaling or saturation.
With zero frames this energy covers the entire prediction, including any
quiet background that was already in the reference. It does not measure
the difference between the two signals.
`modulation_eligible_frames` counts retained frames at or after frame 24.
`detected_frames` counts retained frames with detection probability above 0.5.
`clipping_status` distinguishes raw scores below 0 (−2), exactly 0 (−1),
inside (0), exactly 100 (1) and above 100 (2). We leave these observations
detached from the score gradient.

Runnable recipes using the unified API:
- [`examples/evaluate.py`](examples/evaluate.py): scores and coverage from one details call, with a separate check of the optional metric on eligible pairs.
- [`examples/train.py`](examples/train.py): experimental waveform optimization through `two_f_model_details(...).raw`.
- [`examples/distributed_eval.py`](examples/distributed_eval.py): multi-rank `TwoFModel` evaluation with uneven shards and coverage filtering.
- [`examples/score_batch.py`](examples/score_batch.py): 44.1 → 48 kHz resampling and coverage reporting across six edge cases (2/6 eligible, then 0/4 eligible with no mean).

For the **active-only** statistic, one of the two opening pairs contributes.

```pycon
>>> details = twof.two_f_model_details(reference=target, degraded=preds, fs=48000)
>>> details.has_active_reference.tolist()
[True, False]
>>> if details.has_active_reference.any():
...     print(details.clipped[details.has_active_reference].mean().item())  # one eligible pair out of two
100.0

```

### Short clips and the first half second

AvgModDiff1B skips the first 24 frames of the file, 24,576 samples or 0.512 s, as McGill's
program does. ADBB, the other feature, skips nothing. A flaw early in the file
therefore moves the score less than the same flaw later. We put three flaws, each 0.4 s long, into
one synthetic one-second clip, at 0.05 to 0.45 s and at 0.55 to 0.95 s:

| Flaw | AvgModDiff1B, early | late | Score, early | late |
| --- | ---: | ---: | ---: | ---: |
| Noise at -15 dB | 0.05 | 25.6 | 51.1 | 35.6 |
| 20 Hz flutter | 0.01 | 48.0 | 74.1 | 55.0 |
| 20 dB quieter | 0.04 | 74.3 | 32.2 | 5.9 |

These are 16-bit files. Two identical ones have AvgModDiff1B of 0. The small early values come from the smoothing over time, which
carries a trace of the flaw past the skip. McGill's
program [gives the same numbers](experiments/blind-spots/README.md#does-mcgill-also-count-an-early-flaw-less) for these files.
[`tests/test_band_limits.py`](tests/test_band_limits.py) checks the effect on CPU.

**Below 2 seconds we give a `ShortClipWarning`** (from 0.9.9 on), because the skip then covers more than a quarter
of the clip. It depends on the shape alone,
appears once per calling line on standard error, and changes no score. To silence it:

```pycon
>>> import warnings
>>> import torch2fmodel as twof
>>> warnings.filterwarnings("ignore", category=twof.ShortClipWarning)

```

If you turn warnings into errors, the call raises before a `TwoFModel` changes its totals. A clip whose length is
symbolic in `torch.export` gives no warning.

**A silent lead-in evens out early and late flaws, but gives a different score.** With 24,576 zeros before both
clips, the early and late scores above differ by at most 3.2 points instead of up to 26. The score is then no longer the one that McGill's
program gives for your file: the late drop scored 12.7 instead of 5.9. If you use it, do so for every
clip in a study and give it its own name, such as "2f with a 0.512 s lead-in". We tried it on synthetic
one-second clips only.

### Mixed precision, distributed evaluation and TorchMetrics

Base torch2fmodel requires PyTorch alone. `import torch2fmodel`, `two_f_model`,
`two_f_model_details` and `TwoFModelDetails` do not import `torchmetrics`. To
use the stateful `TwoFModel` metric, install the optional extra with
`python -m pip install "torch2fmodel[metrics]"`. Accessing `TwoFModel` without
`torchmetrics` raises `ModuleNotFoundError` naming `torch2fmodel[metrics]`.

`TwoFModel` subclasses `torchmetrics.Metric` (`full_state_update = False`,
`higher_is_better = True`, `is_differentiable = True`) and works directly
inside `torchmetrics.MetricCollection`. Its `sum_score` (`torch.float64`) and
`total` (`torch.int64`) states use `dist_reduce_fx="sum"` and stay in full
precision across `.half()`, `.bfloat16()`, `.float()`, `.type(...)`,
`.set_dtype(...)` and combined `.to(device=..., dtype=...)` calls, including
casts applied to a parent module, while honoring device placement. Accumulation
past float16's 65,504 ceiling therefore remains finite in float64 without
half-precision overflow or narrowing. Calling `compute()` before any update
returns a `float64` `NaN` scalar tensor. Passing aligned inputs on a different
device than the metric raises `RuntimeError`.

In distributed runs, `metric.compute()` synchronizes `sum_score` and `total`
across the active `torch.distributed` process group automatically (with
TorchMetrics' default `sync_on_compute=True`). Every example carries equal
weight, even across ranks with unequal batch sizes or no examples. While
distributed sync is active, every `compute()` call is a collective, so call it
on all ranks every time. In that mode `compute()` bypasses local `_computed`
caching, so every rank enters the collective even after uneven per-rank updates
without `reset()`. Single-process `compute()` caching remains intact.

With `dist_sync_on_step=True`, every `forward()` call synchronizes too, so every
rank must make the same `forward()` and `compute()` calls in the same order. Before
each synchronization the ranks compare how many `forward()` calls they have made
and whether each is inside one. If `forward()` rejects a batch on one rank and that
rank carries on, to another `forward()` or to `compute()`, every rank raises
`RuntimeError` at the next synchronization. The metric refuses every later one,
and `reset()` does not clear this, so continuing needs a newly constructed metric.
The comparison has limits. It cannot see a batch that a rank skips
before calling `forward()`: step means can then be wrong without an error until the
counts differ at a later synchronization. It does not run with a custom
`dist_sync_fn`. A rank that stops calling the metric still leaves the others waiting
until the process group times out. We therefore check inputs before `forward()` and
agree across ranks to skip a step, or let the error stop the whole run. During
evaluation with the default `dist_sync_on_step=False`, a rank may skip
a batch: only `compute()` synchronizes, and it averages the examples that were
accumulated.

In DDP training outside `join()`, every rank must run backward at every step in
either mode. If one rank skips a step, DDP combines gradients from different steps,
and no error appears until a rank runs out of matching steps. A rank without clips
can run backward on `model(x[:0]).sum()` when the model accepts an empty batch. That
adds zero to the average.

The value that `forward()` returns with `dist_sync_on_step=True` is the mean over
all ranks, but its gradient covers only this rank's examples. DDP then averages
those gradients, so using the value as the loss gives `1 / world_size` of the
full-batch gradient. Multiplying it by `world_size` restores the full-batch
gradient, for equal and unequal shards alike. This differs from the weight for a
local batch mean, `world_size * local_count / global_count`. Every rank needs at
least one clip for the step-synchronized loss, because `two_f_model()` rejects an empty
batch.

We also support explicit `metric.sync()` / `metric.unsync()` and
`metric.merge_state(...)`. `merge_state()` enforces the same scalar,
finiteness, non-negativity, zero-count, 100-per-example and checked-overflow
state contract as `load_state_dict()`. It copies incoming canonical `float64`/`int64` scalar
totals onto the receiving metric's device without mutating the source, for
example to aggregate GPU worker metrics onto a CPU receiver. It refuses
dataless `meta` cross-device merges with `RuntimeError`. Before mutating state,
`update()`, `forward()` and `merge_state()` check `int64` count addition and
`float64` sum finiteness. They raise `OverflowError` on overflow and
`ValueError` on non-finite or negative batch sums or states, and they leave
prior totals and cached results unchanged. If the cross-rank count or sum
overflows, `sync()` and synchronized `compute()` raise `OverflowError` and
restore the local state.

Loading saved state replaces the running totals and drops the cached mean. The
checkpoint must hold both `sum_score` and `total`, or neither, as scalar dense
tensors. We promote a `float16`, `bfloat16` or `float32` sum and an integer count
of 32 bits or fewer to `float64` and `int64`. We copy them to the metric's
device, or with `assign=True` keep the checkpoint's, where both must agree. We
reject other types, a nonfinite or negative value, a nonzero sum over no
examples and a sum above 100 per example. Clipped scores cannot reach such a sum.
We allow 0.4% above it, the most that one save rounded to `bfloat16` can add. A rejected
checkpoint raises `RuntimeError` through PyTorch's own error list and leaves the
metric's totals unchanged. When the metric sits inside a larger module, the
other modules still load, as with any PyTorch load error.

While a metric is synced, `update()`, `forward()`, `merge_state()` and
`load_state_dict()` raise an error, because `unsync()` restores the earlier
local totals and would drop the change. With `sync_on_compute=False`,
`compute()` returns the global mean for as long as the metric is synced, and
the local mean again after `unsync()` or `sync_context()`. This differs from
TorchMetrics' own metrics such as `MeanMetric`. They can return a mean cached
before the sync, end the sync when `compute()` returns, and accept an
`update()` that is then lost.

For training with a local batch mean and DDP's default
gradient averaging, we multiply the loss by `world_size * local_count / global_count`
before backward to give each example equal weight on unequal shards.

Keep `TwoFModel` outside `torch.nn.parallel.DistributedDataParallel`, or pass
`broadcast_buffers=False` on DDP-wrapped modules that hold registered buffers.
`TwoFModel`'s TorchMetrics states are not registered module buffers, so DDP's
`broadcast_buffers=True` does not overwrite them. Keeping evaluation metrics
outside DDP still decouples the metric lifecycle from model synchronization.
One `MetricCollection` can hold `TwoFModel` instances with different settings,
such as `channel_dim`. Since 0.9.5 they keep separate totals, even after
a first `[B, 1, T]` batch that gives them equal ones. Instances with the same settings
share updates, so `compute_groups=False` is not needed. A collection that 0.9.4
or earlier pickled after its first batch has already merged its metrics and stays
merged after loading, so we build a new collection instead.

Calling the metric returns the mean clipped score of that batch, which we can
differentiate:

```python
import torch
import torch2fmodel as twof

target = ((torch.arange(96_000) // 24) % 2 * 2 - 1).float().repeat(2, 1) * 0.25
preds = (target * torch.tensor([[1.0], [0.5]])).requires_grad_()
metric = twof.TwoFModel()  # needs torch2fmodel[metrics]
batch_mean = metric(preds, target)  # scalar mean of the two clipped scores
batch_mean.backward()
```

For many batches we update a collection and compute once:

```python
from torchmetrics import MetricCollection

metrics = MetricCollection(
    {
        "two_f_mono": twof.TwoFModel(),
        "two_f_stereo": twof.TwoFModel(channel_dim=-2),
    }
).to(device)  # keep outside DistributedDataParallel
for preds, target in local_loader:
    metrics.update(preds.float(), target.float())
global_means = metrics.compute()  # synchronizes float64 sum_score and int64 total across ranks
metrics.reset()
```

On Python 3.11 and 3.12, a rank that uses the `gloo` backend can abort as Python exits,
after it has its results, with "terminate called without an active exception". A `gloo`
thread that frees a tensor while Python shuts down ends the process. PyTorch does this
without our package. We saw it in about one run in ten on two CPUs with PyTorch 2.8 to
2.16, when `DistributedDataParallel.join()` had run or a reference to the process group
remained. With Python 3.13 and PyTorch 2.10 the same thread can hang the process
instead. In 200 runs each of Python 3.13 and 3.14 with PyTorch 2.16 we saw neither. A
pause of a second before `destroy_process_group` prevented the abort in all 500 runs
that we tried on Python 3.12.

On CPU with the `gloo` backend, we verified `MetricCollection`,
mixed-precision preservation, `merge_state()`, two-rank unequal-size
synchronization and DDP buffer-broadcast isolation. On CUDA, `TwoFModel` passed
all 11 CPU/CUDA lifecycle and dtype-cast unit tests in
[`tests/test_cuda_metric.py`](tests/test_cuda_metric.py) and all five CUDA
audit sections on NVIDIA L4 ([docs/cuda.md](docs/cuda.md), closing
[issue 189](https://github.com/turian/torch2fmodel/issues/189)). The
exact-wheel `L4:2` multi-GPU smoke checks for `0.9.3` and `0.9.4` also verified
non-current `cuda:1` `TwoFModel` parity
([0.9.4 CUDA record](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/cuda.json)).
We also ran the [two-rank NCCL test](tests/test_metric_distributed.py) on two
NVIDIA L4 GPUs using the [0.9.5 sources](https://github.com/turian/torch2fmodel/commit/2c4e9a1ecf5352f378223ea4f9bbc333f62b4cc1).
Both ranks returned the expected means after alternating one-sided updates
and repeated `compute()` calls without a reset.

## Choose an interface

| Input | Call | Result |
| --- | --- | --- |
| Normalized floating-point tensors | [`two_f_model(preds, target, fs=48_000)`](#score-normalized-model-outputs) | Clipped `[0, 100]` score per example |
| Diagnostics, raw scores, features & coverage | [`two_f_model_details(reference=..., degraded=..., fs=48_000)`](#check-coverage-before-averaging) | `TwoFModelDetails(raw, clipped, avg_mod_diff_1b, adb_b, active_frames, has_active_reference)` |
| A stream of batches (`torch2fmodel[metrics]`) | [`TwoFModel(fs=48_000)`](#mixed-precision-distributed-evaluation-and-torchmetrics) | Differentiable batch mean and synchronized running mean |
| Two WAV files | [WAV example](#score-two-wav-files) | Retained frame count, raw score, and clipped score |

## Score two WAV files

Run [`examples/score_wav.py`](examples/score_wav.py) with two aligned 48 kHz
PCM16 WAV files of the same length and channel count (`reference.wav` first,
`estimate.wav` second).

```sh
python examples/score_wav.py reference.wav estimate.wav
```

The [script](examples/score_wav.py) reports the number of retained frames,
the raw score and the clipped score. It warns when no frames remain. It accepts
plain and `WAVE_FORMAT_EXTENSIBLE` headers, and rejects malformed files and
other sample formats.

## Inspect features, raw scores, and coverage

For DSP workflows or unclipped gradients, pass keyword-only `reference=` and
`degraded=` tensors to `two_f_model_details`:

```python
import torch2fmodel as twof

details = twof.two_f_model_details(reference=target, degraded=preds, fs=48_000)
print(details.clipped.item())             # Reported quality in [0, 100]
print(details.raw.item())                 # Before clipping
print(details.avg_mod_diff_1b.item())     # Modulation-difference feature
print(details.adb_b.item())               # Audible-distortion feature
print(details.active_frames.item())       # Retained McGill frames
print(details.has_active_reference.item())  # True when active_frames > 0
```

- Use **48 kHz**, one or two channels (`channel_dim=-2` for `[B, C, T]`), and
  identical shapes and alignment. We apply no resampling, alignment, gain
  normalization, or downmixing. Spectral power assumes a hardcoded
  **`L_p = 92 dB SPL`** full-scale sine calibration
  ([ITU-R BS.1387-1 §2.1.3](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf),
  [`torch2fmodel/power.py:16`](torch2fmodel/power.py#L16)), so digital gain
  directly changes masking thresholds and scores.
- To start from signed `torch.int16` PCM samples, convert with
  `pcm.to(torch.float64) / 32768.0`. The conversion is exact in IEEE-754
  `float64` and round-trips PCM16 bitwise. The
  [0.9.4 → 0.9.5 migration guide](COMPATIBILITY.md#migrate-from-094-to-095)
  maps each removed PCM function to `two_f_model_details`.

## Batch on CPU or CUDA

Group clips by their original sample count. Extra padding can change the
historical end-of-file decision. Each example gets its own frame schedule.
We plan reads on CPU and run float64 scoring on the input device. Batches must
be dense strided tensors; sparse, jagged and nested layouts raise `TypeError`.
Each chunk of `chunk_frames` frames computes spectra only for the clips whose
retained frames reach it. A clip with no retained frames, such as one with a
silent reference, or one that has already finished is skipped.

> [!WARNING]
> **Consumer and inference GPUs throttle `float64`.** torch2fmodel executes in
> `float64`. Datacenter GPUs with a 1:2 theoretical FP64:FP32 arithmetic ratio
> (such as NVIDIA A100, H200 and B200, measured on A100 40 GB) accelerate
> batched scoring. Inference and consumer GPUs have much lower theoretical
> FP64:FP32 throughput (1:32 on T4, 1:64 on L4, L40S and consumer RTX
> 30xx/40xx/50xx GPUs). On a `MEASURED` NVIDIA L4 (`1:64` FP64), unbatched
> `B = 1` in `0.9.3` (`17.0x–17.6x` RTF) trailed `8`-thread CPU (`22.8x–23.9x` RTF),
> although this gap does not isolate FP64 throttling. Large batches
> (`B = 64 × 10 s`) reach `656.5x` RTF
> ([speed and memory frontier](#speed-and-memory-frontier)). T4, L40S and
> consumer RTX throughput remain `UNMEASURED`.

```pycon
>>> import torch
>>> import torch2fmodel as twof
>>> device = "cuda" if torch.cuda.is_available() else "cpu"
>>> samples = torch.arange(96_000, device=device, dtype=torch.float64)
>>> tones = torch.tensor([440., 660.], device=device, dtype=torch.float64)
>>> phase = 2 * torch.pi * tones[:, None] * samples / 48000
>>> reference = (12000 * phase.sin()).round() / 32768
>>> degraded = (0.7 * reference).requires_grad_()
>>> result = twof.two_f_model_details(reference=reference, degraded=degraded, fs=48_000, chunk_frames=8)
>>> [round(value, 3) for value in result.clipped.tolist()]
[59.311, 58.428]
>>> result.raw.sum().backward()
>>> degraded.grad.shape == degraded.shape and bool(torch.isfinite(degraded.grad).all() and degraded.grad.abs().max() > 0)
True

```

`chunk_frames` defaults to 16. It limits the number of frames in each
spectral calculation. Backward keeps every chunk, so it needs far more memory
than scoring.

**How much memory a batch needs on CPU.** Count channel-seconds: clips ×
channels × seconds per clip. Memory beyond PyTorch and your own tensors is
about:

| | MiB needed | 1 mono clip, 10 s | 8 stereo clips, 10 s |
| --- | --- | ---: | ---: |
| Score, no gradient | 20 + 6.5 × channels in the batch + 1.15 × channel-seconds | 40 MiB | 244 MiB |
| Score and gradient | 27 + 24.4 × channel-seconds | 273 MiB | 3.6 GiB |

Allow 30% extra for scoring and 15% for gradients. For gradients on clips
shorter than 1.5 seconds, also add 5 MiB per channel in the batch (clips ×
channels). If a batch does not fit,
score inside `torch.no_grad()` when you need no gradient, or split the clips
over several calls and accumulate their gradients. Splitting clips between
calls does not change their scores, but cutting a clip shorter does. Lowering
`chunk_frames` does not reduce gradient memory. CUDA memory for this version is
`UNMEASURED`. [How we measured](docs/performance.md#memory-budget-per-channel-second).

## Waveform gradients

torch2fmodel provides **experimental, branch-conditioned waveform gradients**.
Autograd computes local derivatives with the discrete decisions (frame
selection, truncation, maxima and absolute-value signs) held fixed.
We evaluate the fixed reference stream under `torch.no_grad()`, so only the
prediction enters the backward graph. `TwoFModel` supports activation
checkpointing (`torch.utils.checkpoint.checkpoint`, both reentrant and
non-reentrant, for both `forward` and direct `update`) without double-counting
its running mean, subject to the backward-hook and scope limits
[noted above](#score-normalized-model-outputs).
`two_f_model()` and `TwoFModel` return **clipped `[0, 100]` scores**. Their
gradient is identically zero on the saturation plateau and depends on the Torch
build at the exact `0` and `100` endpoints. For unclipped local gradients, use
`two_f_model_details(reference=target, degraded=preds).raw`. We have not
validated these derivatives as a perceptual training objective.

**A nearly silent estimate can have zero gradient even in `.raw`.** The scorer
raises the power in each critical band to at least 10⁻¹². When every band of
the estimate stays below it, the score equals the score of silence, so a zero
gradient is correct. In [four examples](https://github.com/turian/torch2fmodel/issues/309),
scaled estimates were flat up to peaks between -216 and -196 dBFS. Peak level
does not decide this. A single 16-bit count within the first few samples,
at -90 dBFS, was also flat because the analysis window nearly removes it.
Above the floor the slope can be tiny, and it can favor silence. The clipped
score has its own plateau. One example stayed at 0 with zero clipped gradient
even at -72 dBFS.

**Through 0.9.7, the batch and single-clip gradients can differ.** With identical
stereo channels, rounding could give the gradient of the maximum to one channel.
The derivative along one direction differed by at most 0.2% in
[our study](experiments/precision-search/README.md), and by up to 9% when we reran
its clips on the 0.9.7 wheel. It differed by 2.5% on one nearly equal mono clip
(seed 201516). From 0.9.8 on, tied channels share the gradient, and we found no
difference beyond rounding on 213 clips with identical channels.

**The gradient can change direction after a tiny step on clean tones.**
One cause is an estimate that repeats every 1,024 samples.
The score takes the absolute value of the change between frames, and an exact
repeat sits on its kink. For a 750 Hz tone, moving the estimate by a relative
10⁻¹² left a gradient cosine of 0.11, while the slope along gain agreed.
From 0.9.8 on, two values within 2⁻⁴⁰ of their size count as tied, and the absolute
value then has a zero derivative. That makes a gradient set by rounding rare, but
it can still happen: a gap close to that limit can fall on either side of it. In 3
of 11,589 comparisons, CPU and CUDA gradients of the same input still differed, by
up to 2 × 10⁻², while the scores agreed. A real change of the signal above that size
can change these gradients too.
[Other clean tones](https://github.com/turian/torch2fmodel/issues/552) changed direction too, including harmonic and
vibrato tones, after random noise smaller than one 16-bit step. Broadband
noise did not. On six sine, harmonic and vibrato signals, we traced this
in the modulation feature, not in the complete score, to
[sign flips in two absolute values and, at larger noise, the squaring of the spectrum](experiments/clean-tones/README.md#why-does-the-2f-gradient-jump-on-clean-tones).
The gradient is the correct derivative there. The score has many kinks close together
in nearly silent bands, so higher precision does not help. At half amplitude, a step of
10⁻⁶ RMS along the gradient already lowered the score on each of the six.
Avoid relying on
individual gradient samples for such signals. For exact repeats, we
[kept PyTorch's gradient](https://github.com/turian/torch2fmodel/issues/335).
One alternative took about 2.5 times as long in our instrumented run and still
jumped. We have not tested how our tie rule affects training.

**The gradient does not know pitch.** For 1,000 random pairs of sine tones, it
pointed toward the target pitch in 50%, the same as guessing. Many audio
distances share this weakness
([Turian and Henry, 2020](https://arxiv.org/abs/2012.04572)). Pair 2f with a
loss that handles pitch. [Our tests](experiments/clean-tones/README.md) also
cover level and Zimtohrli.

> [!WARNING]
> **A correct local derivative does not make a useful optimization direction.
> Autograd can push predictions away from the reference.** Inside a
> `torch.trunc(signed_db)` cell ([`torch2fmodel/detection.py:129-133`](torch2fmodel/detection.py#L129-L133)),
> `trunc_db` has zero local derivative, but the denominator `sensitivity`
> remains differentiable with respect to prediction level. Raising a quieter
> prediction toward the reference lowers `sensitivity`, raises
> `steps = trunc_db.abs() / sensitivity` (and `ADBB`) and therefore lowers the
> score locally. The score traces a sawtooth whose true local derivative points
> opposite to global improvement.
>
> [`tests/test_gradient_direction.py`](tests/test_gradient_direction.py)
> (`LevelDirection`, tracked in [issue 333](https://github.com/turian/torch2fmodel/issues/333))
> shows this on an 8,192-sample noise reference (`< 24` retained frames,
> `ADBB`-only regime) attenuated by `-1`, `-3`, `-6` and `-12 dB`. A `+1 dB`
> gain step toward the reference raises the score by `> 0.5` points. Both local
> centered finite differences (`eps = 1e-6`) and autograd report a negative
> log-gain slope (`< -1`). From `-6 dB`, 41 steps of
> `torch.optim.Adam(lr=3e-5)` that maximize `two_f_model(preds, target)` fail to
> raise the score or reduce error to the reference. A test-only straight-through
> `torch.trunc` control restores positive slope and convergent ascent.
>
> We intentionally preserve the true local derivatives of the historical
> formula and do not silently substitute a straight-through estimator for
> `torch.trunc`. Do not treat standalone torch2fmodel gradients as a drop-in
> training loss. Pair `two_f_model_details(...).raw` with smooth complementary
> waveform or spectral losses, and verify the optimization direction on your
> target task.

**We tried that substitute and removed it.** Releases 0.9.7 to 0.9.9 offered it as
`torch2fmodel.experimental.two_f_model_details_straight_through`, with the same scores and a surrogate
gradient that passes through the truncation. Version 0.9.10 removes the module. For the released gradient, call
`two_f_model_details` with the same arguments.

**It had no useful advantage over the released gradient.** We [optimized the waveform directly](https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/fsd50k.md)
on 400 held-out FSD50K recordings, half of the damage from MP3, AAC and Opus. Ranges are 98.75% intervals:

- It raised SNR by 0.16 dB more than the released gradient (0.11 to 0.19), below the 0.3 dB that
  we act on. On codecs alone it did slightly worse, by 0.06 dB (0.004 to 0.14).
- It reduced band error by 0.37 dB more (0.21 to 0.52). On codecs the difference was inconclusive.
- Adding 2f to a multi-resolution STFT loss was not shown to help. Against that loss alone, the released
  gradient changed SNR by -0.09 dB (-0.12 to -0.06) on all damage and +0.28 dB (0.24 to 0.32) on codecs. It made
  band error about 1 dB worse on both.
- The straight-through one changed SNR by +0.03 dB (-0.01 to 0.07) and +0.40 dB (0.34 to 0.46). It lowered band error by
  0.20 dB (0.12 to 0.29) and 0.43 dB (0.32 to 0.56).
- On codecs, both combinations still lost SNR against the untouched audio, by 0.28 and 0.16 dB.
- That STFT loss alone raised SNR by 1.01 dB on all damage, but lowered it by 0.55 dB on codecs. We
  recommend none of these losses.
- In 17% of its runs the 2f score rose while SNR fell, against 9% with the released gradient. We ran no listening test and trained no model.

An [earlier, smaller study](https://github.com/turian/torchzimtohrli/blob/main/experiments/real-audio/README.md) on 15 ODAQ originals had found an advantage of 0.40 dB SNR.

On `two_f_model` and `two_f_model_details`, we support `torch.func.grad`,
`torch.func.vjp`, `torch.func.jacrev` and `torch.func.hessian`. We do not
support `torch.func.vmap`, because scoring uses data-dependent frame selection
and detection thresholds. Both functions reject `vmap` inputs with a
`RuntimeError`. For per-example gradients, pass a batch directly to
`two_f_model` or `two_f_model_details` and differentiate `.sum()`. The batch
Jacobian is block diagonal, so this yields each example's gradient. The
stateful `TwoFModel` module updates running buffers in place, so it is not a
`torch.func` transform target. Use `two_f_model` or `two_f_model_details` under
`torch.func` transforms.

Inside `torch.func.functionalize`, alone or combined with other transforms, plain
waveforms get the same score as outside it, and the same gradient when you call
backward outside it. Two uses raise `RuntimeError`:

- Scoring a waveform that a transform wraps there, such as an argument of the
  functionalized function. A tensor made inside it may be wrapped too. Use a waveform
  made outside the function.
- Calling backward there on the score of a clip with active frames. PyTorch has no
  rule for custom gradients inside `functionalize`.

Compiled code that runs inside `functionalize` and reads `details.score_or_nan` with
gradients also raises, with PyTorch's `NYI: Functionalize rule for custom_function_call`.
Read it in eager code or outside `functionalize`.

Up to 0.9.8, scoring there raised PyTorch's own
`NYI: Functionalize rule for custom_function_call`, except in `TwoFModel` and for
silent clips in `two_f_model`.

`copy.deepcopy(metric)`, `metric.clone()` and `metric.state_dict()` do give the
right totals inside a transform, alone or through a parent module or
`MetricCollection`. Up to 0.9.8, such a copy made inside `torch.func.functionalize`
held arbitrary totals, usually without an error, because PyTorch's own tensor copy
does there. Indexing a `MetricCollection` that groups equal metrics, or calling its `items()` or
`values()`,
[copies their totals in TorchMetrics](https://github.com/Lightning-AI/torchmetrics/blob/v1.9.0/src/torchmetrics/collections.py#L338-L356),
which we cannot correct, so do that outside the transform.

Some rare metric subclasses still see a difference inside a transform. If `__reduce_ex__` returns a
new state instead of editing ours, a copy made inside `functionalize` raises `RuntimeError`. Copy
such a metric outside the transform. Up to 0.9.8, that copy held arbitrary totals, without an error,
and so did a copy of a subclass whose `__getstate__` returns a pair of dicts, which is now right.
Tensors that such a subclass adds itself can stay tied to `grad` or `jvp`. We cannot refuse the copy
if the new state also leaves out `_defaults` or makes it a plain dict. That copy still holds
arbitrary totals.

Two other differences leave the totals right. A subclass with its own `__setstate__`
receives a dict type of ours from `copy.copy`, with the same items in the same order. And if a subclass
edits the state from our `__reduce_ex__` in place, `copy.deepcopy` keeps the edits but copies item by
item. If that state is a dict type with its own `__deepcopy__`, `__copy__`, `clear` or attributes, the
copy can then differ from one made outside.

Use `torch.compile` for the model and leave the scorer as it is. Our scoring
and its backward pass always run eagerly, so their values match an eager call.

```python
model = torch.compile(model)
details = twof.two_f_model_details(reference=clean, degraded=model(noisy), fs=48_000)
loss = 100 - details.raw.mean()
loss.backward()
```

We can also call the scorer or `TwoFModel` inside a compiled function, including
a whole training step that calls `backward()`. PyTorch then compiles the code
around the scorer and leaves a graph break at our call. Passing the scorer or
metric itself to `torch.compile` changes nothing, because it still runs eagerly.
`torch.compile(..., fullgraph=True)` around our call and `torch.export` are not
supported, and PyTorch raises an error. This includes copying a metric or calling
`state_dict()` on one, or on a model that holds one: do that outside the compiled
or exported code. With `strict=False`, `torch.export`
accepts `state_dict()` while the metric has its default, non-persistent state. Second derivatives do not work through a
compiled function, because PyTorch does not support them there. With
`mode="reduce-overhead"` on CUDA, PyTorch reuses the memory of a compiled
function's outputs, so call `.clone()` on any output you keep for a later step,
and clear gradients with `zero_grad(set_to_none=True)` before the next step.
Importing torch2fmodel does not load the compiler.

We know of these limits on derivatives ([how we found them](https://github.com/turian/torch2fmodel/issues/600)).
The last three concern magnitudes or calls that scoring does not produce or
need. We measured on CPU.

- **Compiled transforms of our internal functions.** Inside a
  `torch.compile`d `torch.func` transform, PyTorch ignores the `jvp` and
  `backward` of a custom `autograd.Function` and differentiates its `forward`.
  Our internal functions then lose the rules we give them for edge values, such
  as the zero derivative of `es**0.3` at zero excitation, without an error.
  Data-dependent checks keep our functions out of the compiled graph, and we
  test that two stage functions agree with eager mode. Do not compile
  transforms of private functions. On Torch 2.8.0, compiling `jacrev` of one
  also made later, unrelated compiled `jacrev` calls in the same process
  return zero.
- **Weighted mean.** `jacrev(jacfwd(f))` can give NaN or infinity when values
  and weights differ in magnitude by about 2^1023. `torch.func.hessian` keeps
  the entries that `float64` can represent.
- **Detection.** When an excitation is below about `1e-153`, a second
  derivative of `mcgill_detection` can be NaN, infinite or zero where the true
  value is finite. Which entries fail depends on the order of forward and
  reverse mode. For reference `2.3e-308` and test `1e-20`, `autograd.grad` of
  the reference gradient is NaN, while the other order of the mixed derivative
  is right. We test that no order gives NaN at `1e-150` against ordinary
  partners. Second derivatives can also overflow or underflow to zero when the
  two excitations differ by hundreds of orders of magnitude. We saw no NaN in
  first derivatives. Scoring supplies at least about 1.04.
- **Checkpointing.** A vectorized Hessian of the score through a checkpoint
  has raised PyTorch's `vmap: We do not yet support calling random operations
  inside of vmap`. It is an error, not a wrong value. We could not reproduce it
  on Torch 2.13.0 with a non-reentrant checkpoint around the score. If you hit
  it, compute the Hessian without vectorizing.

We refuse `torch.jit.trace`. A trace records the example's frame selection as
constants. Traced on a silent reference, the scorer returned 100 for an active
pair that scores 69.9. Scoring now raises `RuntimeError` while tracing.
0.9.6 and earlier releases have no such check.

**Before PyTorch 2.12, we refuse a compiled Jacobian.** There, `torch.compile`
around a `torch.func.jacrev` or `torch.func.vjp` call that reaches our score
raises `RuntimeError`. PyTorch could return zeros from such a call without an
error, as in `torch.compile(torch.func.jacrev(lambda a: 100 - score(a)))`. Use
PyTorch 2.12 or later, or take the gradient of a scalar loss with
`loss.backward()` or `torch.func.grad`. We do not refuse those, or
`torch.func.hessian`. Otherwise keep the whole derivative out of `torch.compile`:
the `jacrev` or `vjp` call, and also the function that `vjp` returns.

- **Cause.** The fault is in PyTorch. Our score runs outside the compiled graph,
  and PyTorch then compiles the second half of `jacrev` on its own, without the
  history it needs. A graph break in any other code has the same effect.
- **We also refuse calls that could be right,** such as `jacrev` of the score
  alone. While our score runs, we cannot see what follows it.
- **After the error,** call `torch._dynamo.reset()` before you compile another
  `jacrev` or `vjp` in that process. Until then PyTorch can return zeros for it,
  even if it does not use torch2fmodel.
- **What we cannot catch.** If `torch.func.vjp` runs uncompiled but the function
  it returns runs inside `torch.compile`, the gradient can still be zero without
  an error. Our score has already run, so we cannot raise. This includes
  `torch.compiler.disable` on the `torch.func.vjp` call alone, inside a compiled
  function. Disable one function that makes both calls instead.
- torch2fmodel 0.9.6 and earlier raise no error.

This example adds a disturbance before the first retained frame. The filters
carry its effect into the scored interval.

```pycon
>>> import torch
>>> import torch2fmodel as twof
>>> i = torch.arange(65_536)
>>> def pulse(period, amplitude):
...     return amplitude * (2 * ((i // period) % 2) - 1)
>>> ref_pcm = torch.stack([pulse(37, 6000), pulse(53, 4500)]).to(torch.int16)
>>> ref_pcm[:, :1504] = 0
>>> test_pcm = ref_pcm.to(torch.float64)
>>> test_pcm[0, :1024] = pulse(7, 22000)[:1024]
>>> reference = ref_pcm.to(torch.float64) / 32768
>>> estimate = (test_pcm / 32768).requires_grad_()  # stand-in for a normalized model output
>>> result = twof.two_f_model_details(reference=reference, degraded=estimate, fs=48_000, channel_dim=0)
>>> round(result.clipped.item(), 3)
57.233
>>> result.raw.backward()
>>> bool(torch.isfinite(estimate.grad).all() and estimate.grad.abs().max() > 0)
True

```

## Speed and memory frontier

We measured `torch2fmodel==0.9.3` (`48 kHz` mono) alongside persistent McGill
`PQevalAudio-v1r0` under GNU Octave `8.4.0` (`1` thread) in ephemeral Modal
containers (`NVIDIA L4 sm_89`, `8` vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`).
Wall-clock latency, throughput `RTF = B × D / wall_s` and reported GPU memory
are `MEASURED` in
[verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621).
The full table is in [docs/performance.md](docs/performance.md#modal-l4-and-cpu-frontier-vs-mcgill-octave).
Each cell gives latency, then RTF and, for CUDA, GPU memory.

| Implementation / device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- |
| torch2fmodel L4 CUDA (`float64` internal) | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | **`974.8 ms` (`656.5x`, `1,566.6 MiB`)** |
| torch2fmodel CPU (`8` threads) | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | **`698.4 ms` (`91.6x`)** | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| torch2fmodel CPU (`1` thread) | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — |
| McGill `PQevalAudio-v1r0` Octave (`1` thread) | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — |

- **Batched L4 CUDA reaches `656.5x` RTF, `~5,300×` faster than McGill Octave.**
  At `B = 64 × 10 s` it scores `640` audio-seconds in `974.8 ms` with
  `1,566.6 MiB` GPU memory. No tested `B ≤ 64, D ≤ 10 s` cell hit a
  batch-extent rejection.
- **8-thread CPU beat L4 at `B = 1` in `0.9.3`.** `8`-thread CPU (`22.8x–23.9x` RTF) was
  faster than unbatched L4 CUDA (`17.0x–17.6x` RTF). [Later CUDA code](docs/performance.md#modal-l4-and-cpu-frontier-vs-mcgill-octave)
  scores one clip in about a third of the time. In `0.9.3`, L4 latency grew
  sublinearly from `B = 1` to `B = 64` (`569.7 ms` → `974.8 ms` at `10 s`),
  which suggested that unbatched L4 was bound by latency more than by FP64
  throughput. We have not isolated the cause. Batched, the 8-thread CPU reaches
  `76.5x–91.6x` RTF (`~626×–730×` faster than persistent Octave across
  `B = 8..64`). Single-thread CPU (`13.0x–14.1x` RTF) trailed L4 CUDA by
  `1.22×–1.31×` at `B = 1` and still ran `103×–116×` faster than persistent
  Octave (`0.12x–0.13x` RTF).
- **Differentiable forward+backward on L4 CUDA (`MEASURED`).** `B = 1 × 5 s`
  takes `631.2 ms` (`7.92x` RTF, `120.6 MiB` GPU memory) and `B = 8 × 5 s`
  takes `633.8 ms` (`63.1x` RTF, `979.1 MiB` GPU memory).

### First and later calls, with and without `torch.compile`

How long does the first call take, and does `torch.compile` change that? It compiles the code around our
scorer. The scorer itself always runs eagerly, so compiling makes the first call slower and leaves the later
calls about as fast as before. For the same estimate, our score and its gradient kept the same bits in every
row. Compiled CPU code can round its own operations differently. Here that moved the estimate, and with it
the score, by 8 × 10⁻¹⁰.

| Device | Clips | Call | First call | Later calls | First call, compiled loss | Same, second start | Later calls, compiled loss |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU, 1 thread | 1 × 1 s | Score | 107 ms | 104 ms | 24,492 ms | 5,202 ms | 108 ms |
| CPU, 1 thread | 1 × 1 s | Score and `backward()` | 207 ms | 136 ms | 24,994 ms | 5,206 ms | 160 ms |
| CPU, 8 threads | 1 × 1 s | Score | 88 ms | 70 ms | 23,728 ms | 5,030 ms | 69 ms |
| CPU, 8 threads | 1 × 1 s | Score and `backward()` | 132 ms | 100 ms | 25,436 ms | 5,274 ms | 102 ms |
| NVIDIA L4 | 1 × 1 s | Score | 635 ms | 27 ms | 9,129 ms | 6,826 ms | 28 ms |
| NVIDIA L4 | 1 × 1 s | Score and `backward()` | 796 ms | 50 ms | 9,326 ms | 6,588 ms | 52 ms |
| NVIDIA L4 | 8 × 5 s | Score | 722 ms | 110 ms | 9,037 ms | 6,634 ms | 108 ms |
| NVIDIA L4 | 8 × 5 s | Score and `backward()` | 1,031 ms | 207 ms | 9,696 ms | 6,901 ms | 206 ms |

**MEASURED** for torch2fmodel 0.9.9 with `48 kHz` mono clips. The NVIDIA L4 ran in Modal containers
with four CPU threads and PyTorch 2.14.1. The CPU rows come from one rented AMD EPYC (Genoa) machine with
PyTorch 2.13.0. Each row is one run. An earlier run on other machines of the same types took as little as
half as long for some calls.

- **First call:** the first in a new process, without the time to import PyTorch and move the clips. With
  `torch.compile` it includes that call itself, which spent 2.3 to 3.9 s loading the compiler. The script
  drops one run before these, so PyTorch's files are already in memory. The first start on a fresh machine
  is slower.
- **Later calls:** the median of the next five.
- **Compiled loss:** a small function that changes the estimate and calls our scorer, passed to
  `torch.compile` with its default compiler. A larger model takes longer to compile.
- **Second start:** a new process that finds what PyTorch compiled and saved in the first one.

Passing the scorer itself to `torch.compile` compiles nothing, so its later calls took about as long as
without it. Its first call still waited for the compiler to load. On a CPU the default compiler needs `g++`
and Python's header files (`python3-dev` on Debian).
`make compile-times` repeats the CPU rows. For the L4 rows we ran
[the same script](https://github.com/turian/torch2fmodel/blob/e4ccce172680ee8669201f7c3269c48e6fe063c3/benchmarks/compile_times.py) with
`--device cuda --threads 4`, and `--batch 8 --seconds 5` for eight clips.

## Psychoacoustic blind spots and cross-corpus summary

We ran `69` deterministic `48 kHz` psychoacoustic probes (`MEASURED` in
[verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621),
with the reference taxonomy in [verify2fmodel#294](https://github.com/turian/verify2fmodel/issues/294)
and [verify2fmodel's reference ledger](https://github.com/turian/verify2fmodel/blob/main/docs/reference-bugs.md)).
`torch2fmodel==0.9.3` CPU matches pinned McGill `PQevalAudio-v1r0` Octave to
`≤ 1.05e-02` on all `39/39` Octave-checked probes. Typical differences of
`~1e-4`–`3e-3` come from PCM16 WAV quantization of `preds` in Octave against
unquantized `float32` `preds` in `two_f_model`. L4 CUDA matches CPU to
`≤ 6.39e-13` on all `69/69` probes. The scorer is strictly monotonic on AWGN
SNR (`60 → 0 dB`), low-pass cutoff (`16 → 3.5 kHz`) and hard clipping
(`-9 → -18 dBFS`). It shows strong simultaneous masking (`100.0000` in-band
`1.05 kHz` vs. `42.58` out-of-band `4.0 kHz`) and penalizes trailing noise in a
silent tail (`29.51`). Practitioners should account for the measured blind
spots below. McGill `PQevalAudio-v1r0` has all of them, so we inherited them. That
explains where they come from. It does not make them acceptable.

- **Errors above 18 kHz or near DC.** The model analyzes 109 bands from 80 Hz
  to 18 kHz. We added one tone to a one-second mono reference. At a peak of 0.3,
  each tone carried 1.1 dB more power than the whole reference. Tones at 18.5,
  20, 22 and 23.5 kHz scored `100`, and the same tone at 4 kHz scored `32.91`.
  A constant offset of 0.3, faded in and out, also scored `100`. The low edge is
  gradual: at a peak of 0.1, tones at 10 and 20 Hz scored `100`, 40 Hz scored
  `85.30` and 80 Hz scored `59.24`. The score therefore cannot report hiss above
  about 18.5 kHz or guide a model to remove it. Check those regions separately.
  We measured the [full table](https://github.com/turian/torch2fmodel/issues/325)
  on macOS arm64, and Linux x86-64 gave the same scores to two decimals, both
  on CPU with PyTorch 2.13.0.
  [`tests/test_band_limits.py`](tests/test_band_limits.py) checks 20 kHz,
  23.5 kHz and a faded offset of 0.1 in Linux CI. The original McGill program
  has the same blind spot: on [identical PCM16 copies of these inputs](experiments/blind-spots/README.md)
  the largest raw-score difference was 2.84 × 10⁻¹⁴. Other references and levels
  can move the edges, and we make no claim about audibility.
- **Small errors can also cost far more than their level suggests.** We searched
  for a perturbation between 100 Hz and 17 kHz, 45 dB below a 0.68-second
  reference. It lowered McGill's raw score, and ours, from 118.5 for identical
  audio to 60.6. Random noise of equal power gave 117.0. On a one-second
  clip the same search gave 67.0. This is
  [one synthetic reference](experiments/blind-spots/README.md) and a search
  aimed at our scorer, not a typical error.
- **Silent-reference ceiling (`100.0`).** `silent_ref (0, x)` scores `100.0000`
  in both McGill and torch2fmodel (`0` active reference frames under
  `DataBounds=1`), whereas `silent_deg (x, 0)` scores `6.6693`. Check reference
  coverage before averaging.
- **Polarity invariance (mono and single-channel stereo).** `polarity_invert
  (x, -x)` and `stereo_single_ch_polarity (L, -R)` both score `100.0000` in
  both McGill and torch2fmodel (channel swap `(R, L)` scores `2.94` and mono
  collapse scores `13.02`). In particular, stereo `[x, -x]` against `[x, x]`
  achieves a perfect `100.0` score on active frames despite complete
  mono-downmix cancellation (`preds.mean(0) == 0`, tested in
  [`tests/test_band_limits.py`](tests/test_band_limits.py)). For stereo codecs,
  spatial rendering, or source separation, pair torch2fmodel with phase-sensitive
  or interchannel-coherence checks/losses (such as mono-downmix energy or
  mid/side losses) rather than relying on the 2f-model score alone.
- **Level and SPL dependence below `92 dB SPL`.** Jointly scaling a fixed
  `20 dB SNR` degraded pair from `0 dBFS` down to `-48 dBFS` shifts the score
  from `21.12` (`0 dBFS`) → `23.50` (`-12 dBFS`) → `29.92` (`-24 dBFS`) →
  `50.82` (`-36 dBFS`) → `100.0000` (`-48 dBFS`) as quiet audio falls below
  PEAQ's loudness/activity floor. Every frame can still count, so `require_score()` passes. Raise both
  signals by the same gain and score again.
- **Severe pure-delay sensitivity (and argument-order asymmetry).** Scores drop
  monotonically past `4` samples (`0.08 ms`): `16` samples (`0.33 ms`) →
  `97.40`, `48` samples (`1.0 ms`) → `87.36`, `240` samples (`5.0 ms`) →
  `74.30`, `480` samples (`10.0 ms`) → `60.98`, `4,800` samples (`100 ms`) →
  `16.26`. Swapping `(ref, deg)` changes `awgn20` from `23.51` to `24.50` in
  both McGill Octave and torch2fmodel. In torch2fmodel it also changes
  `lpf_4000Hz` from `42.55` to `29.69`. Swapped `lpf_4000Hz` is `UNMEASURED`
  in Octave.

On open human-listening corpora (`MEASURED` in
[verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621)):

- **Time-aligned speech codecs (`mcernak/EARS-EMO-OpenACE`, `N = 144`, strictly held-out).**
  torch2fmodel ties torchzimtohrli in global `|ρ|` (`0.7437` vs. `0.7437`,
  torch2fmodel `95% CI [0.698, 0.791]`), with P.1401 `r = 0.7929` (vs. `0.7949`
  for torchzimtohrli). It leads within-trial (`|ρ| = 0.7889` vs. `0.7000`).
- **Simulated VoIP and packet-loss speech (`NISQA_TEST_FOR` & `NISQA_TEST_P501`, `N = 240` each, strictly held-out).**
  Global `|ρ|` is `0.3328` (`80/240` length-mismatched pairs) and `0.3896`
  (`96/240` length-mismatched pairs), trailing torchzimtohrli by `-0.306` and
  `-0.311` Spearman. This drop is consistent with the measured sample-delay
  sensitivity above. The corpus comparison does not isolate timing jitter from
  length mismatches or other VoIP degradations.
- **Source separation (`SEBASS-DB`, global `|ρ|`).** torch2fmodel leads
  torchzimtohrli on `SASSEC` (`0.8999` vs. `0.8797`), which is an exposed
  calibration corpus for torch2fmodel per Kastner 2024 §7.8.2. It also leads on
  held-out `SiSEC08` (`0.8737` vs. `0.8414`) and `SiSEC18` (`0.7957` vs.
  `0.6858`, `+0.110`). It trails torchzimtohrli on `SAOC` (`0.7838` vs.
  `0.8044`) and `PEASS-DB` (`0.4393` vs. `0.5202`).
- **`UNMEASURED`.** `WASPAA 2025 Metrics Bake-Off` (Zenodo returned `HTTP 403`
  to Modal cloud egress), full four-cohort `ODAQ-Collection` statistics,
  Torcoli et al. (2021) `boundary_disabled` comparison, sharp-onset
  `2,043`-sample cliff probe, and targeted 1-ULP frame-detection discontinuity
  audit.

## Implementation status

We implement the [April 2020 AudioLabs recalibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams)
with the historical McGill `PQevalAudio` Basic v1r0 auditory model (Kabal, 2002;
v2, 2003; derived from ITU-R BS.1387-1, later superseded by ITU-R BS.1387-2 in
2023).
For [the published 0.9.10 files](https://pypi.org/project/torch2fmodel/0.9.10/#files),
the [qualification report](https://github.com/turian/verify2fmodel/tree/v0.9.10/results/torch2fmodel/0.9.10)
identifies both archives, the source and verifier commits, and the tested
environments. The wheel and source distribution each passed 49 quickstart
examples and a check of all 16 installed modules.

On CPU, scalar and batch scores differed from McGill by less than 2.14 × 10⁻¹⁴
points across 182 SASSEC pairs and 210 ODAQ trials. All eight GPUs passed
SASSEC, six traces, all five frozen cases and the sustained samplewise gradient
check, as in 0.9.8 and 0.9.9. That covers three gradients on two signals,
and [other signals can still differ](#known-limitations-of-torch2fmodel).
The separate two-L40S run passed 18 device tests. The
[0.9.9](https://github.com/turian/verify2fmodel/tree/v0.9.9/results/torch2fmodel/0.9.9),
[0.9.8](https://github.com/turian/verify2fmodel/tree/v0.9.8/results/torch2fmodel/0.9.8),
[0.9.7](https://github.com/turian/verify2fmodel/tree/v0.9.7/results/torch2fmodel/0.9.7),
[0.9.6](https://github.com/turian/verify2fmodel/tree/v0.9.6/results/torch2fmodel/0.9.6)
and [0.9.5](https://github.com/turian/verify2fmodel/tree/v0.9.5/results/torch2fmodel/0.9.5)
reports are separate.

The table below preserves the earlier results through 0.9.4.
We tested on Linux x86-64. Cross-platform smoke checks also ran on Linux arm64,
macOS arm64 and Windows x86-64, and a CI leg introduced in `0.9.4` tests the
lowest floor (Python 3.11.14 / Torch 2.8.0+cpu / TorchMetrics 1.7.0). Each full SASSEC
CPU run used Python 3.12.12, Torch 2.13.0+cpu and one Torch thread. The
`0.9.2`–`0.9.4` eight-GPU CUDA sweeps tested `T4`, `A10`, `A100-40GB`, `L40S`
and `H200` on Torch 2.13.0+cu126 and `B200`, `RTX-PRO-6000` and advisory `B300`
on Torch 2.14.1+cu130. The
[0.9.4 installed CPU matrix](https://github.com/turian/verify2fmodel/blob/v0.9.4/results/torch2fmodel/0.9.4/matrix.json)
lists the other tested combinations. The installation requirements alone do not
establish compatibility with every Python and Torch version.

See the [0.9.10 hardware and dependency matrix](docs/support-matrix.md)
for the tested releases of Torch, driver versions and CUDA gradient results.

| Qualification check | [0.9.4](https://github.com/turian/verify2fmodel/tree/v0.9.4/results/torch2fmodel/0.9.4) | [0.9.3](https://github.com/turian/verify2fmodel/tree/v0.9.3/results/torch2fmodel/0.9.3) | [0.9.2](https://github.com/turian/verify2fmodel/tree/v0.9.2/results/torch2fmodel/0.9.2) | [0.9.1](https://github.com/turian/verify2fmodel/tree/v0.9.1/results/torch2fmodel/0.9.1) | [0.9.0](https://github.com/turian/verify2fmodel/tree/v0.9.0/results/torch2fmodel/0.9.0) |
| --- | --- | --- | --- | --- | --- |
| CPU SASSEC 182 (scalar & batch vs. McGill) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.84 × 10⁻¹⁴) |
| CPU ODAQ 210 trials (194 distinct pairs, 121,191 frames) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (fresh, ≤ 2.14 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) | **PASS** (≤ 2.85 × 10⁻¹⁴) |
| CPU 6-env matrix & independent Rust replay | **PASS** (37 examples) | **PASS** (37 examples) | **PASS** (37 examples) | **PASS** (39 examples) | **PASS** (37 examples) |
| CPU sustained & asymmetric gradients | **PASS** (0 failed) | **PASS** (0 failed) | **PASS** (0 failed) | **FAIL** (41,495 / 131,072) | **FAIL** (29,165 / 131,072) |
| CUDA SASSEC 182 & native traces | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (8 GPUs, ≤ 2.85 × 10⁻¹⁴) | **PASS** (A100 40/80 GB) | **PASS** (A100 40 GB) |
| CUDA frozen-challenge strict branch sign (cases A–C) | **FAIL** (frame 85, band 101, 8 GPUs) | **FAIL** (frame 85, band 101, 8 GPUs) | **FAIL** (frame 84, band 105, 8 GPUs) | **FAIL** (frame 84, 189 signs / 141 exp) | **FAIL** (frame 84, 189 signs / 141 exp) |
| CUDA sustained samplewise gradient parity | **FAIL** (41,954–46,720 / 131,072, 8 GPUs) | **FAIL** (41,954–46,720 / 131,072, 8 GPUs) | **FAIL** (46,063–47,412 / 131,072, 8 GPUs) | **FAIL** (59,804 / 131,072, A100) | **FAIL** (59,804 / 131,072, A100) |
| Multi-GPU `L4:2` wheel smoke (incl. `TwoFModel`) | **PASS** (`0.0` max abs) | **PASS** (`0.0` max abs) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Modal L4 5-section CUDA & `TwoFModel` audit ([docs/cuda.md](docs/cuda.md)) | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) audit **PASS**, 11/11) | **NOT RUN** on wheel (post-[torch2fmodel#429](https://github.com/turian/torch2fmodel/pull/429) audit **PASS**, 11/11) | **NOT RUN** | **NOT RUN** | **NOT RUN** |
| Custom CUDA C++/NVRTC kernel sanitizer (`memcheck`/`racecheck`) | **NOT APPLICABLE** (pure ATen/cuFFT) | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** | **NOT APPLICABLE** |

The SASSEC calibration checks verify numerical parity with the AudioLabs
reference table. They do not test perceptual generalization to unseen audio.
In `0.9.2`–`0.9.4`, frozen-challenge cases D and E, `ADBB` gradients and
bilateral finite differences all passed on all eight tested GPUs. See
[docs/verification.md](docs/verification.md#release-qualification-matrix) for
exact per-version commits, run IDs and receipt links.

At raw scores exactly 0 and 100, the derivative through clipping depends
on the Torch build. We observed a slope of one on the CPU reference and
zero in both compatibility tests. The forward endpoint scores agreed. On
Torch 2.15.0+cpu we also [measured zero slope through the score
head](https://github.com/turian/torch2fmodel/issues/261#issuecomment-7734955810),
so a training loss receives no gradient from a score exactly at either limit.

| CPU test | Python | Torch | Clamp slopes at 0 and 100 |
| --- | --- | --- | --- |
| [0.9.0 reference](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373894) | 3.12.12 | 2.13.0+cpu | 1, 1 |
| [0.9.0 compatibility](https://github.com/turian/torch2fmodel/actions/runs/49541653586/job/152532373898) | 3.13.18 | 2.15.0+cpu | 0, 0 |
| [Earlier development test](https://github.com/turian/torch2fmodel/actions/runs/49514982029/job/152439379326) | 3.13.18 | 2.14.1+cpu | 0, 0 |

We report local derivatives. Numerical agreement alone cannot establish
listening quality, training utility or full PEAQ conformance. The Rust and
Lean proofs cover selected discrete algorithms. We test PyTorch empirically.

[Stage evidence](docs/stages.md) · [Verification methods](docs/verification.md) · [Performance profiles](docs/performance.md) · [Release checks](docs/release.md)

## Development and research

We use uv 0.13.10 and a checked-in lock for Linux x86-64 CPU and Apple
Silicon. On CI or a warm devbox, use `uv sync --locked` and
`uv run --locked python -m unittest discover -s tests -v` for the checkout
tests. [Reproduce the reference environment](docs/verification.md#test-an-installed-wheel)
to compare with the installed scorer. On a Linux devbox, `make box-test`
installs the locked environment with the `metrics` extra and runs those checkout
tests. `make test` runs a first-slice smoke test. The [hosted wheel tests](https://github.com/turian/torch2fmodel/actions/workflows/waveform-score.yml)
also exercise installed examples and the full SASSEC comparison.

The research environments carry their own pins, which `uv.lock` does not cover:
[clean tones](experiments/clean-tones/requirements.txt),
[precision search](experiments/precision-search/requirements.txt) and the
[six-pair comparison](experiments/six-pairs/requirements.lock), with its
[Rust lock](experiments/six-pairs/Cargo.lock). Change a study's pin in its own
file, and use that file to reproduce the study.

- [Independent Rust and Lean verification roadmap](https://github.com/turian/verify2fmodel/issues/1)
- [How the score works](docs/research.md)
- [Why implementations differ](research/implementation-comparison.md)
- [What the Rust and Lean proofs establish](formal-methods-trials.md)
- [What listener studies tell us](research/listening-evidence.md)
- [Research and verification index](docs/omnibus.md)

## Citation and license

We cite the [software](CITATION.cff) separately from the
[AudioLabs model and calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
For an exact revision, run `uv run --script scripts/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_torch2fmodel,
  author = {Turian, Joseph},
  title = {{torch2fmodel}},
  version = {0.9.10},
  note = {Development snapshot},
  url = {https://github.com/turian/torch2fmodel}
}
```
<!-- citation:end -->

We license original project code under [Apache-2.0](LICENSE). We credit the
critical-band table and score calibration in the accompanying notices.
[Third-party notices](THIRD_PARTY_NOTICES.md) · [Releases](https://github.com/turian/torch2fmodel/releases)
