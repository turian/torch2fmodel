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
> NVIDIA L4 (`1:64` FP64) below, unbatched `B = 1` in `0.9.3` (`17.0x–17.6x` RTF) trailed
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

The table above describes 0.9.3, which launched every frame's state updates
separately on CUDA. We now step them together. On the same GPU type and
PyTorch version we timed main at `99f041f` before and after this change, with
seven calls per cell. **MEASURED**, median ms (range):

| Mono clips | Score, before | Score, after | Forward+backward, before | Forward+backward, after |
| --- | ---: | ---: | ---: | ---: |
| `B=1, 1 s` | 62.2 (61.9–63.2) | 20.6 (20.5–20.9) | 135 (134–137) | 43.2 (42.3–44.6) |
| `B=1, 5 s` | 315 (306–316) | 86.6 (86.5–107.4) | 685 (668–720) | 181 (179–188) |
| `B=8, 5 s` | 298 (297–306) | 81.4 (81.0–82.2) | 654 (651–670) | 181 (176–187) |
| `B=32, 5 s` | 314 (313–315) | 232 (232–233) | 688 (675–723) | 428 (426–430) |
| `B=64, 1 s` | 112 (112–112) | 107 (107–108) | 211 (210–212) | 188 (187–189) |
| `B=64, 5 s` | 492 (491–492) | 466 (465–469) | — | — |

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
batch size. How much memory does a batch need? Count **channel-seconds**
(clips × channels × seconds per clip) and the channels scored together
(clips × channels). Peak CPU memory, beyond PyTorch itself and the caller's
tensors, is about:

| Call | MiB needed | Error on fitted sizes | Error on sizes we did not fit |
| --- | --- | ---: | ---: |
| Score under `torch.no_grad()` | 20 + 6.5 × channels + 1.15 × channel-seconds | −22% to +29% | −20% to +19% |
| Score and `backward()` | 27 + 24.4 × channel-seconds | −9% to +11% | −7% to +12% |

A positive error means that the call used more than the rule predicts. Allow
30% extra for scoring and 15% for gradients. For gradients on clips shorter than
1.5 seconds, also add 5 MiB per channel in the batch (clips × channels).

| Batch, 8 threads | Channel-seconds | Score | Score and `backward()` |
| --- | ---: | ---: | ---: |
| 1 mono clip × 10 s | 10 | 40 MiB | 273 MiB |
| 1 mono clip × 90 s | 90 | 120 MiB | 2.1 GiB |
| 8 stereo clips × 10 s | 160 | 244 MiB | 3.6 GiB |
| 5 stereo clips × 50 s | 500 | 712 MiB | 12.6 GiB |
| 8 stereo clips × 75 s | 1,200 | 1.6 GiB | not run |

**What to do when a batch does not fit**

- Score inside `torch.no_grad()` or `torch.inference_mode()`. Without it, a
  prediction that requires gradients builds the whole graph even if `backward()`
  never runs. Four 10-second stereo clips took 1.8 GiB that way, against 168 MiB
  without gradients.
- Split the clips over several calls. Each clip's score stays the same, and
  gradients of a sum add up across calls. `TwoFModel.update()` accumulates the
  exact mean.
- Shorten clips only as a last resort. The model carries state across frames and
  averages over each clip, so separate crops score differently from one clip.
- Checkpointing the metric alone does not lower its own `backward()` peak, because
  `backward()` recomputes and holds the full graph.
- Leave `chunk_frames` at 16 for gradients. On eight 10-second stereo clips,
  values of 4, 16 and 64 took 4.2, 3.6 and 3.8 GiB with `backward()`, and 198,
  244 and 562 MiB for scoring.

**How we measured.** We ran each case in a fresh process on Linux x86-64 (8 vCPU,
AVX-512, Python 3.13.5, Torch 2.13.0+cpu) and read the kernel's peak resident
memory, minus resident memory once the inputs existed. Inputs were `float32`
noise that stays active to the end. A clip whose reference falls silent early
leaves the calculation at the next chunk and costs less. We fitted 1 to 16
channels of 2 to 30 seconds at 1, 4 and 8 threads, then checked other shapes,
up to 1,200 channel-seconds for scoring and 500 with gradients. Repeats of the
same case differed by up to 6%. The `backward()` figures include the input's
gradient. Larger batches, other allocators and CUDA are `UNMEASURED`. An [A100 run](https://github.com/turian/torch2fmodel/issues/347#issuecomment-7787011392)
of a much older version (`2dc7b1b`) allocated about 34 MiB per channel-second
with gradients, which does not describe the current code.

**Threads.** The rules hold at 1, 4 and 8 threads. We pad some power
calculations so that scores have the same bits at every thread count. Through
0.9.6 that padding grew to three frames of one channel per thread, and autograd
kept it for every chunk, so small batches needed more memory on machines with
many cores. We now split the calculation by frequency band instead. Scores and
gradients kept the same bits in every case we compared.

| Peak with `backward()` | 1 thread | 8 threads | 16 threads | 64 threads |
| --- | ---: | ---: | ---: | ---: |
| 1 mono clip × 10 s, before | 265 MiB | 293 MiB | 369 MiB | 818 MiB |
| 1 mono clip × 10 s, now | 265 MiB | 268 MiB | 272 MiB | 273 MiB |
| 4 mono clips × 10 s, before | 978 MiB | 1,102 MiB | 1,084 MiB | 1,402 MiB |
| 4 mono clips × 10 s, now | 978 MiB | 1,067 MiB | 1,079 MiB | 992 MiB |

We ran 16 and 64 threads on 8 vCPUs, which measures memory but not speed.
[`tests/test_memory_budget.py`](../tests/test_memory_budget.py) fails if memory
saved for `backward()` exceeds 25 MiB per channel-second on its stereo fixture,
or grows with the thread count on one mono clip.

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

**From 0.9.8 on, two values count as tied when they differ by
[at most 2⁻⁴⁰ of their size](https://github.com/turian/torch2fmodel/pull/694)**,
which is 4,096 rounding units. For two probabilities the cut is 2⁻⁴⁰ itself. The
absolute value then has a zero derivative. The temporal maximum and the maximum over
two channels give each side half. A level difference below 10 × 2⁻⁴⁰ dB has no sign.
The scores keep every bit. On a chord whose first 1,024 samples we halved, the gradient missed the score change over steps
of 0.001 PCM units by 2.3 × 10⁻⁴, against 4.6 × 10⁻⁴ before and 2.5 × 10⁻³ for a
zero gradient.

A signal whose real differences lie near the cut can still give two devices
different gradients. Moving every power value by up to two rounding units moved the
compared differences of one tone by at most 8 units. Another accurate FFT moved
one of them by 232 units, about 18 times below the cut. On loud high tones it moved
some by more than the cut, but those were far from a tie, and no gradient failed.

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
