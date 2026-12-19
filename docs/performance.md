# Batch performance and gradients

We measure throughput in clips per second. For the same workload, batching
helps the tested A100 and slows the single-thread CPU case. These results
describe the measured machines, clip length and batch size. They do not
predict performance for another device or recording length.

**Batch throughput.** Each measurement scored eight stereo pairs of 65,536 samples (1.37 seconds) using 16-frame chunks. The serial runs make eight calls to `score_batch` at batch size one. The batched runs make one call at batch size eight. Values are median clips per second over three warmed runs. The A100 comparison used on-device inputs, synchronized timing and the same CPU frame planner in both paths. Forward plus backward differentiates the sum of the raw scores.

| Device | Forward, eight individual calls | Forward, one batch | Forward + backward, eight individual calls | Forward + backward, one batch |
| --- | ---: | ---: | ---: | ---: |
| Blacksmith 4-vCPU runner, one thread | 28.1 | 26.6 | 8.6 | 6.4 |
| NVIDIA A100 40 GB | 23.3 | 176.8 | 10.0 | 79.5 |

At this clip and chunk size, batching increased A100 throughput 7.6×, from 23.3 to 176.8 clips/s. It reduced single-thread CPU throughput from 28.1 to 26.6 clips/s. The 7.6× ratio compares batched PyTorch on A100 with sequential batch-1 PyTorch on A100. At batch size one, the A100 (`23.3 clips/s`) was slower than one-thread CPU (`28.1 clips/s`). This benchmark timed no native C or Rust scorer. The A100 batch used 198 MiB of peak PyTorch allocations for forward and 824 MiB with backward. The separate host-to-device input transfer took 2.3 ms. [CPU benchmark and chunk-size sweep](https://github.com/turian/torch2fmodel/actions/runs/49408780755) · [A100 timings, memory and environment](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)

> [!WARNING]
> **Consumer and inference GPUs throttle `float64`.** torch2fmodel executes in
> `float64` to match McGill’s double-precision reference. Datacenter GPUs with
> a 1:2 theoretical FP64:FP32 arithmetic ratio (such as NVIDIA A100, H200 and
> B200, measured on A100 40 GB above) accelerate batched scoring. Inference and
> consumer GPUs have much lower theoretical FP64:FP32 throughput (1:32 on T4,
> 1:64 on L4, L40S and consumer RTX 30xx/40xx/50xx GPUs). On the `MEASURED`
> NVIDIA L4 (`1:64` FP64) below, unbatched `B = 1` (`17.0x–17.6x` RTF) trails
> `8`-thread CPU (`22.8x–23.9x` RTF), although this gap does not isolate FP64
> throttling. Large batches (`B = 64 × 10 s`) reach `656.5x` RTF. T4, L40S and
> consumer RTX throughput remain `UNMEASURED`.

## Modal L4 and CPU frontier vs. McGill Octave

We measured `torch2fmodel==0.9.3` (`48 kHz` mono) alongside persistent McGill
`PQevalAudio-v1r0` under GNU Octave `8.4.0` (`1` thread) in ephemeral Modal
containers (`NVIDIA L4 sm_89`, `8` vCPU / `16 GiB` RAM, `torch 2.16.0+cu132`,
`MEASURED` in
[verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621)).
Each cell reports measured wall-clock latency, real-time factor
(`RTF = B × D / wall_s`), and GPU memory as recorded in that run.

| Implementation / device | `B=1, 1 s` | `B=1, 5 s` | `B=1, 10 s` | `B=8, 5 s` | `B=32, 5 s` | `B=64, 1 s` | `B=64, 5 s` | `B=64, 10 s` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| torch2fmodel L4 CUDA (`float64`) | `58.9 ms` (`17.0x`, `7.1 MiB`) | `289.8 ms` (`17.3x`, `15.3 MiB`) | `569.7 ms` (`17.6x`, `25.8 MiB`) | `283.8 ms` (`141.0x`, `118.8 MiB`) | `304.8 ms` (`525.0x`, `470.0 MiB`) | `110.7 ms` (`577.9x`, `436.5 MiB`) | `492.5 ms` (`649.8x`, `939.6 MiB`) | **`974.8 ms` (`656.5x`, `1,566.6 MiB`)** |
| torch2fmodel CPU (`8` threads) | `43.8 ms` (`22.8x`) | `209.1 ms` (`23.9x`) | `428.9 ms` (`23.3x`) | `489.9 ms` (`81.6x`) | `2,092 ms` (`76.5x`) | **`698.4 ms` (`91.6x`)** | `3,828 ms` (`83.6x`) | `7,703 ms` (`83.1x`) |
| torch2fmodel CPU (`1` thread) | `77.3 ms` (`13.0x`) | `353.9 ms` (`14.1x`) | `733.0 ms` (`13.6x`) | — | — | — | — | — |
| McGill `PQevalAudio-v1r0` Octave (`1` thread) | `7,982 ms` (`0.13x`) | `40,934 ms` (`0.12x`) | `80,695 ms` (`0.12x`) | — | — | — | — | — |
| Forward+backward (torch2fmodel L4 CUDA) | — | `631.2 ms` (`7.92x`, `120.6 MiB`) | — | **`633.8 ms` (`63.1x`, `979.1 MiB`)** | — | — | — | — |

A separate, shorter autograd cell matches torchzimtohrli's maximum
differentiable window (`B = 1`, `16,384` samples = `0.341 s`). The paired report
is in
[verifyzimtohrli#370](https://github.com/turian/verifyzimtohrli/issues/370#issuecomment-7838735948)
alongside
[verify2fmodel#295](https://github.com/turian/verify2fmodel/issues/295#issuecomment-7838752621).
In that cell, forward+backward on L4 CUDA took `51.8 ms` (`6.59x` RTF,
`11.7 MiB` GPU memory).

Persistent single-thread Octave `PQevalAudio-v1r0` runs at `0.12x–0.13x` RTF.
Against it, torch2fmodel is `103×–116×` faster on `1`-thread CPU
(`13.0x–14.1x` RTF), `~626×–730×` faster on batched `8`-thread CPU
(`76.5x–91.6x` RTF across `B = 8..64`) and `~5,300×` faster on batched L4 CUDA
(`656.5x` RTF at `B = 64 × 10 s`). Modal containers are shared cloud VMs, so we
treat these numbers as diagnostic cross-engine frontier measurements. They do
not serve as exclusive release baselines.

## Memory budget per channel-second

`two_f_model`, `two_f_model_details` and `TwoFModel` accept any duration and
batch size without a hard extent guard. Before scoring or training on long
batches, callers need separate memory budgets for forward-only scoring and
forward plus backward. Internally, `two_f_model` scales normalized inputs in
`float64` under disabled autocast (rounding the detached fixed target to
`int16` PCM counts and keeping predictions in `float64`). In
`torch2fmodel/batch.py`, `_batch_precursors` computes CPU frame read plans,
slices both streams to `needed = (stop - 1) * 1024 + 2048` samples before
promoting active lanes to `float64` (padding on the right only when `needed`
exceeds the input length), and evaluates the two streams separately. The fixed
reference stream runs inside `torch.no_grad()`, so when gradients are enabled
PyTorch retains only the test stream's per-chunk spreading, temporal,
modulation and detection intermediates across active lanes for `backward()`.

Within the measured spans, memory scales proportionally with active
**channel-seconds** (`batch × channels × seconds` at 48 kHz). The spans reach
32 channel-seconds at `68fbb83` and on the historical A100 run, and 64
channel-seconds on the historical macOS CPU run. The slope is much steeper
during training than during inference, roughly 19× steeper on the `68fbb83`
CPU allocator measurement. Scaling beyond those extents is **UNMEASURED**.

The measurements below use two different memory metrics. One is the OS
process peak RSS delta on CPU. The other is a PyTorch allocator peak above the
pre-call baseline, from `torch.profiler` CPU memory events or
`torch.cuda.max_memory_allocated`. Allocator peaks exclude allocator pool
headroom and CUDA context overhead. We exclude caller input tensors, except on
the `test_peak_memory` backward harness. There `scores_and_gradient` clones
`preds` and returns a gradient tensor inside the measured window (about
0.73 MiB per channel-second).

### CPU allocator memory growth (`68fbb83`)

We **MEASURED** [`68fbb83`](https://github.com/turian/torch2fmodel/commit/68fbb83ab82978d56abb13fd4ea259fc87974af9)
(after [active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346),
[batch chunk invariance](https://github.com/turian/torch2fmodel/pull/348),
[autocast guards](https://github.com/turian/torch2fmodel/pull/338) and
[detached reference evaluation](https://github.com/turian/torch2fmodel/pull/341))
on Linux x86-64 (Modal CPU sandbox `ap-48DiB4ADZxmUP4lzrIzkWs`, gVisor),
Python 3.12.12, Torch 2.13.0+cpu, one Torch thread, in a fresh process per
point ([measurement receipt and script](https://github.com/turian/torch2fmodel/pull/367#issuecomment-7789710563)).
Peak memory comes from `torch.profiler` CPU allocator events above the pre-call
baseline. This is the CPU analogue of `torch.cuda.max_memory_allocated`, and it
reproduced the historical A100 receipt at `2dc7b1b` within 0.2% to 4.2%. We
also record deterministic saved-for-backward storage via `saved_tensors_hooks`,
excluding caller inputs. Inputs are the `test_peak_memory` fixture (seed 328,
stereo batch of two, `two_f_model(..., channel_dim=-2)`, forward under
`torch.no_grad()`). We measured two sizes (`16` and `32` channel-seconds) at
`chunk_frames=16`, and one size (`32` channel-seconds) at `chunk_frames=64`.

| Channel-seconds | `chunk_frames` | Forward MiB (per channel-second) | Forward + backward MiB (per channel-second) | Saved-for-backward MiB |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 16 | 38.9 (2.43) | 375.3 (23.46) | — |
| 32 | 16 | 58.3 (1.82) | 747.4 (23.36) | 706.0 |
| 32 | 64 | 116.0 (3.63) | 761.1 (23.78) | — |

At `68fbb83` with the default `chunk_frames=16`, forward alone is about
**20 MiB fixed plus 1.2 MiB per channel-second**. Forward plus backward is
proportional at about **23.4 MiB per channel-second** (23.46 and 23.36 MiB per
channel-second across the two measured sizes). At 32 channel-seconds,
deterministic saved-for-backward storage is **706.0 MiB**, or 22.1 MiB per
channel-second.

We reran the `float32` peak-RSS workload from
[the memory-budget issue](https://github.com/turian/torch2fmodel/issues/328) on
the same Linux sandbox (`MALLOC_MMAP_THRESHOLD_=131072`) at `68fbb83`.

- Forward-plus-backward RSS deltas were **228 MiB** (mono, 8 channel-seconds),
  **820 MiB** (mono, 32 channel-seconds, two-point slope **24.6 MiB** per
  channel-second), **429 MiB** (stereo batch of eight, 16 channel-seconds) and
  **775 MiB** (stereo batch of eight, 32 channel-seconds, two-point slope
  **21.7 MiB** per channel-second).
- Stereo batch-of-eight forward-only RSS deltas were **123 MiB** (16
  channel-seconds) and **137 MiB** (32 channel-seconds). Two-point slopes
  ranged from 0.84 to 0.93 MiB per channel-second across the `float32` layouts.

Across these layouts, `68fbb83` uses roughly **22 to 25 MiB per
channel-second** during training. Later changes on `main` had three effects.

- [Positive-endpoint inward gradients](https://github.com/turian/torch2fmodel/pull/350)
  added ~0.37 MiB per channel-second to forward-only memory.
- [Threaded `pow` chunking](https://github.com/turian/torch2fmodel/pull/383)
  left single-thread saved-for-backward bytes unchanged (and up to 0.60% higher
  at 8 threads).
- [`tests/test_memory_budget.py`](../tests/test_memory_budget.py) now pins live
  saved-for-backward storage in CPU CI with a 25.0 MiB per channel-second
  ceiling. It **MEASURED** 20.878 MiB per channel-second at `18064ed` on an
  8-channel-second stereo fixture, closing
  [the saved-storage CI pin issue](https://github.com/turian/torch2fmodel/issues/372).

A100 CUDA peak memory after `2dc7b1b` is **UNMEASURED**.

#### How recent commits shifted training memory

We measured the same `test_peak_memory` 32-channel-second (`chunk_frames=16`)
point across commits in the same Linux sandbox. The results show why
pre-`68fbb83` receipts no longer describe post-detached-reference memory.

| Commit | Forward MiB | Forward + backward MiB (per channel-second) | Saved-for-backward MiB |
| --- | ---: | ---: | ---: |
| [`2dc7b1b`](https://github.com/turian/torch2fmodel/commit/2dc7b1b2156cb24c7faaf99bccb86967fd780d1a) (baseline before the changes below) | 78.9 | 1,057.6 (33.1) | 1,005.0 |
| [`ea1238f`](https://github.com/turian/torch2fmodel/commit/ea1238fecbb04fc1c32f3ae1e0f02f9581dddb1b) (after [active-lane slicing](https://github.com/turian/torch2fmodel/pull/346) and [chunk invariance](https://github.com/turian/torch2fmodel/pull/348)) | 77.0 | 1,407.9 (44.0) | 1,362.0 |
| [`82e8019`](https://github.com/turian/torch2fmodel/commit/82e80195137d36693f6be7d3a502e54ce20863ff) (after [autocast guards](https://github.com/turian/torch2fmodel/pull/338)) | 77.0 | 1,410.6 (44.1) | 1,364.8 |
| [`68fbb83`](https://github.com/turian/torch2fmodel/commit/68fbb83ab82978d56abb13fd4ea259fc87974af9) (after [detached reference](https://github.com/turian/torch2fmodel/pull/341)) | **58.3** | **747.4 (23.4)** | **706.0** |

We **INFERRED** the attribution by commit elimination, without isolated
reverts. The +33% training-memory increase between `2dc7b1b` and `ea1238f`
comes from
[batch chunk invariance](https://github.com/turian/torch2fmodel/pull/348).
That change replaced `sum` and grouping matmul in `excitation.py` with
`cumsum(...)[..., -1]` and therefore retains the prefix tile for backward.
[Active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346)
reported identical saved bytes on its fully active control. The −47% drop at
`68fbb83` comes from
[detached reference evaluation](https://github.com/turian/torch2fmodel/pull/341),
which slices streams before `float64` promotion and runs the fixed reference
stream under `torch.no_grad()`.

### Historical pre-`68fbb83` baselines

The two earlier measurement sets below predate
[active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346),
[batch chunk invariance](https://github.com/turian/torch2fmodel/pull/348) and
[detached reference evaluation](https://github.com/turian/torch2fmodel/pull/341).
We retain them as historical baselines for the A100 OOM check and the wider
64-channel-second CPU diagnostic span. They do **not** reflect the lower
post-`68fbb83` training cost of ~22 to 25 MiB per channel-second.

**Historical A100 CUDA baseline (`2dc7b1b`, MEASURED).** We **MEASURED**
`torch.cuda.max_memory_allocated` above the pre-call baseline on
`test_peak_memory` (seeded stereo noise in batches of two,
`two_f_model(..., channel_dim=-2)`, `torch.no_grad()` for forward;
[CUDA stress battery](https://github.com/turian/torch2fmodel/issues/347),
[receipt](https://github.com/turian/torch2fmodel/issues/347#issuecomment-7787011392),
[summary](https://github.com/turian/torch2fmodel/issues/328#issuecomment-7787033070))
once on Modal (`ap-LDdpBvCmizKerMt3ZiS5RU`): NVIDIA A100-SXM4-40GB, driver
620.70.10, CUDA 12.6, Python 3.12.3, Torch 2.13.0+cu126, torch2fmodel at
[`2dc7b1b`](https://github.com/turian/torch2fmodel/commit/2dc7b1b2156cb24c7faaf99bccb86967fd780d1a)
(an earlier run at `ba6a0ac` gave the same numbers). Two sizes were measured at
`chunk_frames=16` and one size (`32` channel-seconds) at `chunk_frames=64`.

| Channel-seconds | `chunk_frames` | Forward MiB (per channel-second) | Forward + backward MiB (per channel-second) |
| ---: | ---: | ---: | ---: |
| 16 | 16 | 61.5 (3.84) | 541.7 (33.85) |
| 32 | 16 | 82.0 (2.56) | 1,084.1 (33.88) |
| 32 | 64 | 193.3 (6.04) | 1,110.2 (34.69) |

At `2dc7b1b` with `chunk_frames=16`, forward alone was about 41 MiB fixed plus
1.3 MiB per channel-second and forward plus backward was about 34 MiB per
channel-second (including the ~0.73 MiB per channel-second clone and gradient
inside `scores_and_gradient`). In the same A100 run, after a forced
`torch.cuda.OutOfMemoryError` (`set_per_process_memory_fraction` capped 256 MiB
above the reserved pool on 64 channel-seconds with backward),
`torch.cuda.memory_allocated` returned to its exact baseline (74,449,408 bytes)
and the next call was bitwise identical to the call before the error.

**Historical macOS CPU RSS baseline (`c9002cf`, OBSERVED, diagnostic only).**
We scored seeded white-noise pairs (targets on the PCM16 grid, predictions with
added noise, interior scores) with `two_f_model(..., channel_dim=-2)` at
`chunk_frames=16`, one Torch thread, in a fresh process per point, recording
process peak RSS minus RSS after creating the inputs alongside wall time
(including `backward()` on the score sum where marked). **OBSERVED** once on
macOS arm64 (Apple M5), Python 3.12.12, Torch 2.13.0, torch2fmodel at
[`c9002cf`](https://github.com/turian/torch2fmodel/commit/c9002cf83cb15c9a35b6efda4ebb7d81d7962e5e),
on a shared, heavily loaded laptop
([measurement details and script](https://github.com/turian/torch2fmodel/issues/328)).
The host was shared and loaded, so we label this table **OBSERVED**
(diagnostic only) instead of **MEASURED**. Wall times reflect host contention,
and these rows do not replace the dedicated CPU profile below.

| Layout | Channel-seconds | Forward MiB | Forward s | Forward + backward MiB | Forward + backward s |
| --- | ---: | ---: | ---: | ---: | ---: |
| mono, batch 1 | 2 | 24 | 0.17 | 100 | 0.30 |
| mono, batch 1 | 8 | 31 | 0.61 | 324 | 1.19 |
| mono, batch 1 | 32 | 71 | 1.84 | 1,238 | 5.13 |
| mono, batch 1 | 64 | 129 | 4.53 | — | — |
| stereo, batch 8 | 16 | 202 | 1.69 | 677 | 5.31 |
| stereo, batch 8 | 32 | 226 | 2.76 | 973 | 10.44 |
| stereo, batch 8 | 64 | 242 | 5.69 | 1,777 | 16.15 |

At `c9002cf`, least-squares fits gave about 0.8 to 1.7 MiB per channel-second
plus a fixed 20 to 200 MiB overhead forward, about 23 to 38 MiB per
channel-second forward plus backward, and diagnostic single-thread wall times
of about 0.07 to 0.09 s per channel-second forward and 0.16 to 0.22 s with
backward (fitted exponents 0.8 to 1.03).

### What changes the budget (`chunk_frames`, grad mode, checkpointing and active lanes)

- **`chunk_frames` bounds the forward tile, not the backward graph.** Each
  chunk evaluates up to `chunk_frames` frames (default `16`) across all
  currently active lanes at once, including the 109 × 109 spreading matrix per
  frame. Raising `chunk_frames` from `16` to `64` at 32 channel-seconds (the
  only size measured at `chunk_frames=64`) raised peak forward allocation about
  **2.0-fold** at `68fbb83` (CPU: 58.3 MiB to 116.0 MiB) and
  about 2.4-fold on the historical A100 baseline (`2dc7b1b`: 82.0 MiB to
  193.3 MiB). It changed forward plus backward by only about **1.8%** at
  `68fbb83` (747.4 MiB to 761.1 MiB) and 2.4% on `2dc7b1b` (1,084.1 MiB to
  1,110.2 MiB), because the retained autograd graph across all chunks dominates.
  **UNMEASURED.** Lowering `chunk_frames` below `16` may trim the fixed forward
  tile on wide inference batches. It will not meaningfully reduce the retained
  backward graph, and it adds loop and kernel-launch overhead. CPU RSS
  sensitivity to `chunk_frames` across wider layouts is also **UNMEASURED**.
- **Disable autograd when scoring without training.** Always wrap evaluation,
  validation or logging calls in `torch.no_grad()` or `torch.inference_mode()`.
  This includes `two_f_model`, `two_f_model_details` and `TwoFModel`
  (`forward` or `update`). **INFERRED.** Scoring a prediction tensor with
  `requires_grad=True` outside a no-grad context still builds the full ~22 to
  25 MiB per channel-second autograd graph measured at `68fbb83` (about
  23.4 MiB per channel-second on the `test_peak_memory` fixture), even if
  `backward()` is never called.
- **Activation checkpointing for `TwoFModel`.** Since
  [detached reference evaluation](https://github.com/turian/torch2fmodel/pull/341),
  `TwoFModel` guards its running-mean updates during autograd recomputation, so
  it is safe to wrap in `torch.utils.checkpoint` during training. Wrapping the
  whole metric call frees its autograd graph between forward and backward. Backward
  still recomputes and holds the full graph, so the metric's own backward peak
  does not fall. Net memory savings inside larger training graphs are
  **UNMEASURED**.
- **Mixed-activity batches drop finished lanes at chunk boundaries.** Since
  [active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346)
  (addressing [mixed-activity batch occupancy](https://github.com/turian/torch2fmodel/issues/307)),
  `_batch_precursors` skips lanes whose reference has no retained frames
  (returning with zero FFTs when every lane is empty) and drops completed lanes
  at chunk boundaries. Each active lane pays from the file origin (`0`,
  including preroll `0 .. retained.start - 1`) through the chunk covering its
  own `retained.stop`, and is dropped at the next chunk boundary. Both streams
  are sliced to `needed = (stop - 1) * 1024 + 2048` before promoting active
  lanes to `float64` (padded on the right only when `needed` exceeds the input
  length). We **MEASURED** the effect in
  [active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346),
  before [batch chunk invariance](https://github.com/turian/torch2fmodel/pull/348)
  and [detached reference evaluation](https://github.com/turian/torch2fmodel/pull/341)
  (Linux x86-64 AVX2, Modal CPU sandbox `sb-01MA0DYZR93CFDWF3K6140CFX2`,
  Python 3.12.12, Torch 2.13.0+cpu, one Torch thread, commit hash not recorded
  in receipt). On the `(128, 32, 0, 0)` mixed-activity fixture at
  `chunk_frames=16`, active-lane slicing reduced saved backward bytes **3.15×**
  (348,792,408 to 110,610,112 bytes) and FFT windows **3.20×** (1,024 to 320).
  The fully active `128 × 4` control kept identical saved bytes. The
  `68fbb83`, `2dc7b1b` and `c9002cf` tables above used fully active noise, so
  those rows do not reflect mixed-activity savings.

### Extrapolation and recommended extent guidance

> **UNMEASURED extrapolations.** At `68fbb83` and on the historical A100 run
> (`2dc7b1b`), we measured only two sizes (`16` and `32` channel-seconds) at
> `chunk_frames=16`, and only one size (`32` channel-seconds) at
> `chunk_frames=64`. The historical macOS CPU diagnostic (`c9002cf`) reached
> 64 channel-seconds. Two measured sizes show proportionality. They do not
> confirm linearity, and scaling beyond those extents is unconfirmed. The
> projections below extrapolate linearly beyond measured sizes and exclude
> caller input tensors, model parameters, activations and optimizer state.

- **Training (`requires_grad=True` with `backward()`).** Budget roughly
  **22 to 25 MiB per active channel-second**, based on the `68fbb83` CPU
  allocator measurement of about **23.4 MiB per channel-second**. A100 CUDA
  after `2dc7b1b` is **UNMEASURED**. As an **UNMEASURED** linear planning estimate
  at 23.4 MiB per channel-second, **64 channel-seconds** uses about
  **1.5 GiB**, **256 channel-seconds** uses about **5.9 GiB** and
  **512 channel-seconds** uses about **11.7 GiB** before counting caller inputs
  or the model being trained. Segment long recordings into short training crops
  (for example, 2 to 10 s per clip) or split large batches into smaller
  microbatches with gradient accumulation so each backward call stays within
  device memory. Because the 2f model carries temporal and modulation state
  across frames and averages features over a clip's retained frames, scoring
  separate crops is not mathematically identical to scoring one unsegmented
  recording. Callers trade full-recording context for bounded backward memory.
- **Example long batch (UNMEASURED).** For a ten-minute stereo batch of eight
  (9,600 channel-seconds), linear extrapolation from `68fbb83` predicts roughly
  **8 to 11 GiB forward** (across the 0.84 to 0.93 MiB per channel-second
  `float32` RSS slopes and the ~1.2 MiB per channel-second four-lane `float64`
  allocator slope) and **200 to 230 GiB forward + backward** (across 21.7 to
  24.6 MiB per channel-second), on top of about 3.4 GiB for two `float32` input
  tensors. (The historical `c9002cf` fits predicted 7 to 16 GiB forward, 220 to
  360 GiB forward + backward, and diagnostic one-thread laptop times of 11 to 14
  minutes forward and 26 to 35 minutes with backward.)
- **Inference and evaluation (`torch.no_grad()` / `torch.inference_mode()`).**
  Budget roughly **1.2 MiB per active channel-second** (plus ~0.37 MiB per
  channel-second after [positive-endpoint inward gradients](https://github.com/turian/torch2fmodel/pull/350)),
  plus the fixed chunk-tile overhead. That overhead is ~20 MiB at 4 parallel
  channels on `68fbb83` CPU and rises with parallel lane count. For example, a
  stereo batch of eight at `68fbb83` reached 123 and 137 MiB total RSS at 16
  and 32 channel-seconds. Much longer extents fit without gradients, but
  multi-minute wide batches still reach several GiB. Split large evaluation
  sets into sequential calls and accumulate the exact example-weighted mean
  with `TwoFModel.update()`.

### Unmeasured memory follow-ups

A100 CUDA peak memory after `2dc7b1b`, dedicated CPU and GPU measurements
confirming linearity up to at least 600 channel-seconds before stating any hard
limit, `chunk_frames` sweeps across wider layouts, and activation-checkpointing
memory savings remain **UNMEASURED** or open under
[the memory-budget issue](https://github.com/turian/torch2fmodel/issues/328)
and [the dedicated hardware profiling plan](https://github.com/turian/torch2fmodel/issues/305).
The deterministic CPU CI saved-storage regression check is now enforced in
[`tests/test_memory_budget.py`](../tests/test_memory_budget.py)
([closed issue](https://github.com/turian/torch2fmodel/issues/372)).

## Why gradients can differ

The historical scorer contains absolute values and maxima. On a sustained
fixture, the A100 and standalone CPU returned the same raw score and the same
derivative along the tested preroll disturbance. Roundoff changed which side
of an absolute-value tie some bands occupied, producing a largest samplewise
gradient difference of 2.16 × 10⁻⁶ or less. On an asymmetric fixture with
matching branch decisions, the largest raw-score gradient difference was
4.75 × 10⁻²⁰ or less. [A100 gradient measurements](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172)

Historically in 0.9.0, on the [sustained CPU fixture](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731318862),
29,165 of 131,072 coordinates exceeded the original tolerance. In a controlled
backward pass we substituted the scalar signs at two absolute values.
All coordinates then agreed within tolerance. Restoring native signs brought
back all 29,165 differences. The forward scores stayed unchanged. In
[0.9.3](https://github.com/turian/verify2fmodel/tree/v0.9.3/results/torch2fmodel/0.9.3),
full sustained CPU gradients passed with 0 failed coordinates and 0 branch
changes, whereas samplewise CUDA gradients on the sustained fixture still
differed from scalar gradients at 41,954–46,720 of 131,072 coordinates across
eight tested GPUs.

For a fresh comparison, enable the optional timing study in the
[waveform workflow](../.github/workflows/waveform-score.yml).
The [benchmark](../experiments/batch/timing.py) separates forward and
backward work. Keep the device, thread count, batch size, tile size, input
placement and synchronization policy fixed when comparing two runs.

## Comparable release measurements

We keep correctness checks on hosted CI. For performance we reserve the
machine for one benchmark at a time and record its actual resources. A
vCPU count or an accelerator family alone cannot identify a comparable run.

| Profile | Resources and software to hold fixed | Status |
| --- | --- | --- |
| CPU reference | One Hetzner CCX53, 32 dedicated vCPUs, 128 GB, no concurrent jobs. Record the CPU model, affinity, quota and RAM at runtime. Use Linux x86-64, Python 3.12.12 and Torch 2.13.0+cpu with one Torch, OMP and MKL thread. | Proposed baseline. No dedicated CPU timing yet. |
| GPU reference | One full NVIDIA A100-SXM4 40 GB, driver 620.70.10, CUDA 12.6, Python 3.12.3 and Torch 2.13.0+cu126. Record CPU model and allocation for the host planner, GPU memory, sharing status, driver and image digest. | [Earlier measurement](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929). Candidate timing unmeasured. |

A different CPU model, CCX63 fallback, GPU partition, L4, driver or Torch
build gets its own row. If we cannot establish exclusive use, we label
the result diagnostic. The Blacksmith row above cannot serve as the
dedicated CPU baseline.

We install the same wheel on each worker, check its digest and import path
and use the same stereo fixture at 48 kHz. From outside the source tree,
with `repo` pointing at the reviewed checkout and `device` set to `cpu` or
`cuda`, we run the benchmark in that installation.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$repo/experiments/first-slice" \
  python "$repo/experiments/batch/timing.py" --device "$device" \
  --sizes 1 8 --chunks 16 --repeats 10 --wheel "${wheel:?absolute wheel path}"
```

We retain the [timing output](https://github.com/turian/torch2fmodel/pull/240)
with its wheel and signal digests, individual timings, median latency and
clips/s. We derive audio seconds/s by multiplying clips/s by 65,536 / 48,000.
Process lifetime peak RSS and per-measurement CUDA allocations measure
different kinds of memory. We report forward alone and
forward plus backward of the raw score sum separately. We synchronize CUDA
and measure input transfers separately. The CPU planner stays in the timed
operation. We verify scores and gradients before interpreting a speedup.
The older three-repeat measurements have their own scope.
