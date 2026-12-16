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

At this clip and chunk size, batching increased A100 throughput and reduced single-thread CPU throughput. The A100 batch used 198 MiB of peak PyTorch allocations for forward and 824 MiB with backward. The separate host-to-device input transfer took 2.3 ms. [CPU benchmark and chunk-size sweep](https://github.com/turian/torch2fmodel/actions/runs/49408780755) · [A100 timings, memory and environment](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)

## Memory budget per channel-second

`two_f_model`, `TwoFModel`, `score_batch` and `features_batch` accept any
duration and batch size without a hard extent guard. Before scoring or training
on long batches, callers need separate memory budgets for forward-only scoring
and forward plus backward. Internally, `two_f_model` scales normalized inputs
in `float64` (rounding the fixed target to `int16` PCM counts) and
`_batch_precursors` stacks `float64` copies of active reference and test
streams padded to the final retained window. When gradients are enabled,
PyTorch retains every chunk's spreading, temporal, modulation and detection
intermediates across the active span for `backward()`.

Memory therefore scales linearly with active **channel-seconds**
(`batch × channels × seconds` at 48 kHz), with a much steeper slope during
training than during inference (roughly 26× steeper on the measured A100). All
measurements below exclude the caller's own input tensors and measure two
different kinds of memory: OS process peak RSS delta on CPU versus PyTorch's
`torch.cuda.max_memory_allocated` delta on CUDA (which excludes the CUDA
context and caching-allocator reserved headroom).

### Observed CPU memory growth (diagnostic)

We scored seeded white-noise pairs (targets on the PCM16 grid, predictions with
added noise, interior scores) with `two_f_model(..., channel_dim=-2)` at the
default `chunk_frames=16`, one Torch thread, in a fresh process per point, and
recorded process peak RSS minus RSS after creating the inputs alongside wall
time (including `backward()` on the score sum where marked). **OBSERVED** once
on macOS arm64 (Apple M5), Python 3.12.12, Torch 2.13.0, torch2fmodel at
[`c9002cf`](https://github.com/turian/torch2fmodel/commit/c9002cf), on a
shared, heavily loaded laptop ([measurement details and script](https://github.com/turian/torch2fmodel/issues/328)).
Because the host was shared and loaded, wall times are diagnostic only and
these rows do not replace the dedicated CPU profile below.

| Layout | Channel-seconds | Forward MiB | Forward s | Forward + backward MiB | Forward + backward s |
| --- | ---: | ---: | ---: | ---: | ---: |
| mono, batch 1 | 2 | 24 | 0.17 | 100 | 0.30 |
| mono, batch 1 | 8 | 31 | 0.61 | 324 | 1.19 |
| mono, batch 1 | 32 | 71 | 1.84 | 1,238 | 5.13 |
| mono, batch 1 | 64 | 129 | 4.53 | — | — |
| stereo, batch 8 | 16 | 202 | 1.69 | 677 | 5.31 |
| stereo, batch 8 | 32 | 226 | 2.76 | 973 | 10.44 |
| stereo, batch 8 | 64 | 242 | 5.69 | 1,777 | 16.15 |

Least-squares fits against channel-seconds over these observed points give:

- **Forward alone:** about **0.8 to 1.7 MiB per channel-second** plus a fixed
  **20 to 200 MiB** overhead (larger for the stereo batch of eight, consistent
  with the 109 × 109 frequency-spreading tile per frame across a 16-frame chunk
  and all active lanes).
- **Forward + backward:** about **23 to 38 MiB per channel-second**, dominated
  by intermediates retained for autograd.
- **Diagnostic wall time (one thread, loaded laptop):** close to linear (fitted
  exponents 0.8 to 1.03), at about 0.07 to 0.09 s per channel-second forward
  and 0.16 to 0.22 s with backward.

### Observed A100 CUDA memory growth

We also measured `torch.cuda.max_memory_allocated` above the pre-call baseline
for seeded stereo noise in batches of two with `two_f_model(..., channel_dim=-2)`
(`torch.no_grad()` for forward; `test_d5_peak_memory` in the
[CUDA stress battery](https://github.com/turian/torch2fmodel/issues/347),
[receipt](https://github.com/turian/torch2fmodel/issues/347#issuecomment-7787011392),
[summary](https://github.com/turian/torch2fmodel/issues/328#issuecomment-7787033070)).
**OBSERVED** once on Modal (`ap-LDdpBvCmizKerMt3ZiS5RU`): NVIDIA A100-SXM4-40GB,
driver 620.70.10, CUDA 12.6, Torch 2.13.0+cu126, torch2fmodel at
[`2dc7b1b`](https://github.com/turian/torch2fmodel/commit/2dc7b1b2156cb24c7faaf99bccb86967fd780d1a)
(an earlier run at `ba6a0ac` gave the same numbers).

| Channel-seconds | `chunk_frames` | Forward MiB (per channel-second) | Forward + backward MiB (per channel-second) |
| ---: | ---: | ---: | ---: |
| 16 | 16 | 61.5 (3.84) | 541.7 (33.85) |
| 32 | 16 | 82.0 (2.56) | 1,084.1 (33.88) |
| 32 | 64 | 193.3 (6.04) | 1,110.2 (34.69) |

At the default `chunk_frames=16`, forward alone is about **41 MiB fixed plus
1.3 MiB per channel-second**, and forward plus backward is linear at about
**34 MiB per channel-second**, inside the 23 to 38 MiB per channel-second CPU
range. In the same A100 run, after a forced `torch.cuda.OutOfMemoryError`
(`set_per_process_memory_fraction` capped 256 MiB above the reserved pool on 64
channel-seconds with backward), `torch.cuda.memory_allocated` returned to its
exact baseline (74,449,408 bytes) and the next call was bitwise identical to
the call before the error.

### What changes the budget (`chunk_frames`, grad mode and active-lane chunking)

- **`chunk_frames` bounds the forward tile, not the backward graph.** Each
  chunk evaluates up to `chunk_frames` frames (default `16`) across all
  currently active lanes at once, including the 109 × 109 spreading matrix per
  frame. Raising `chunk_frames` from `16` to `64` on the A100 at 32
  channel-seconds raised forward peak allocation about 2.4-fold (82.0 MiB to
  193.3 MiB) while barely changing forward plus backward (1,084.1 MiB to
  1,110.2 MiB, about 2.4%) because the retained autograd graph across all
  chunks dominates. Lowering `chunk_frames` below `16` can trim the fixed
  forward tile on wide inference batches, but will not make a long training
  batch fit in memory and adds loop and kernel-launch overhead. Whether
  `chunk_frames` changes the CPU RSS fixed term across wider layouts is
  **UNMEASURED**.
- **Disable autograd when scoring without training.** Always wrap evaluation,
  validation or logging calls to `two_f_model` or `score_batch` in
  `torch.no_grad()` or `torch.inference_mode()`, or call `TwoFModel.update()`
  (which runs under `@torch.no_grad()`). Scoring a prediction tensor that has
  `requires_grad=True` outside a no-grad context builds the full ~23 to 38 MiB
  per channel-second autograd graph even if `backward()` is never called. If
  `TwoFModel` is constructed inside `torch.inference_mode()`, keep `forward`,
  `update` and `reset` in `torch.inference_mode()` as well.
- **Mixed-activity batches pay only for active lanes per chunk.** Since
  [active-lane chunk slicing](https://github.com/turian/torch2fmodel/pull/346)
  (addressing [mixed-activity batch occupancy](https://github.com/turian/torch2fmodel/issues/307)),
  `_batch_precursors` skips lanes whose reference has no retained frames
  (returning with zero FFTs when every lane is empty) and drops completed lanes
  at chunk boundaries. Inactive lanes are neither transformed nor saved for
  backward after the chunk in which they finish, so effective chunk and
  backward-graph memory tracks active retained channel-seconds rather than
  `batch × channels × padded_duration`. Active lanes still carry their
  file-origin preroll (`0 .. retained.start - 1`) through the chunk covering
  their own `retained.stop`, and the stacked `float64` copies of active streams
  span the input length (padded to the batch's longest active window when
  needed). Because the CPU (`c9002cf`) and A100 (`2dc7b1b`) tables above used
  fully active noise, mixed-activity savings are not reflected in those rows.

### Extrapolation and recommended extent guidance

> **UNMEASURED extrapolations.** Linearity has been observed only up to 64
> channel-seconds on CPU and 32 channel-seconds on A100 CUDA (two sizes per
> CUDA setting). The projections below extrapolate linearly beyond measured
> sizes and exclude the caller's own input tensors, model parameters,
> activations and optimizer state.

- **Example long batch (UNMEASURED):** For a ten-minute stereo batch of eight
  (9,600 channel-seconds), the CPU linear fits predict roughly **7 to 16 GiB
  forward** and **220 to 360 GiB forward + backward** (plus about 3.5 GiB for
  two `float32` input tensors), and roughly 11 to 14 minutes forward / 26 to
  35 minutes with backward on one loaded laptop CPU thread.
- **Training (`requires_grad=True` with `backward()`):** Budget roughly
  **34 MiB per active channel-second** on CUDA (and **23 to 38 MiB** on CPU)
  for torch2fmodel alone. As an **UNMEASURED** linear planning estimate at
  34 MiB per channel-second, 64 channel-seconds uses about 2.1 GiB, 256
  channel-seconds uses about 8.5 GiB and 512 channel-seconds uses about 17 GiB
  before counting caller inputs or the model being trained. Segment long
  recordings into short training crops (for example, 2 to 10 s per clip) or
  split large batches into smaller microbatches with gradient accumulation so
  each backward call stays within device memory. Because the 2f model carries
  temporal and modulation state across frames and averages features over a
  clip's retained frames, scoring separate crops is not mathematically
  identical to scoring one unsegmented recording; callers trade full-recording
  context for bounded backward memory.
- **Inference and evaluation (`torch.no_grad()` / `torch.inference_mode()`):**
  Budget roughly **0.8 to 1.7 MiB per active channel-second** (~1.3 MiB on
  A100) plus the fixed chunk-tile overhead (~20 to 200 MiB on CPU for 1 to 16
  channels, ~41 MiB on A100 for 4 channels at `chunk_frames=16`). Much longer
  extents fit without gradients, but multi-minute wide batches still reach
  several GiB; split large evaluation sets into sequential calls and accumulate
  the exact example-weighted mean with `TwoFModel.update()`.

### Unmeasured memory follow-ups

Direct saved-tensor storage counting (as in
[the mixed-activity occupancy check](https://github.com/turian/torch2fmodel/issues/307)),
CPU sensitivity to `chunk_frames`, and dedicated CPU and GPU measurements
confirming linearity up to at least 600 channel-seconds before stating any hard
limit remain **UNMEASURED** under
[the memory-budget issue](https://github.com/turian/torch2fmodel/issues/328) and
[the dedicated hardware profiling plan](https://github.com/turian/torch2fmodel/issues/305).

## Why gradients can differ

The historical scorer contains absolute values and maxima. On a sustained
fixture, the A100 and standalone CPU returned the same raw score and the same
derivative along the tested preroll disturbance. Roundoff changed which side
of an absolute-value tie some bands occupied, producing a largest samplewise
gradient difference of 2.16 × 10⁻⁶ or less. On an asymmetric fixture with
matching branch decisions, the largest raw-score gradient difference was
4.75 × 10⁻²⁰ or less. [A100 gradient measurements](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172)

On the [sustained CPU fixture](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731318862),
29,165 of 131,072 coordinates exceeded the original tolerance. In a controlled
backward pass we substituted the scalar signs at two absolute values.
All coordinates then agreed within tolerance. Restoring native signs brought
back all 29,165 differences. The forward scores stayed unchanged.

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
