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

At this clip and chunk size, batching increased A100 throughput (7.6× from 23.3 to 176.8 clips/s) and reduced single-thread CPU throughput (from 28.1 to 26.6 clips/s). That 7.6× ratio compares batched PyTorch on A100 against sequential batch-1 PyTorch on A100; at batch size one, the A100 (`23.3 clips/s`) was slower than one-thread CPU (`28.1 clips/s`), and no native C or Rust scorer was timed in this benchmark. The A100 batch used 198 MiB of peak PyTorch allocations for forward and 824 MiB with backward. The separate host-to-device input transfer took 2.3 ms. [CPU benchmark and chunk-size sweep](https://github.com/turian/torch2fmodel/actions/runs/49408780755) · [A100 timings, memory and environment](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929)

> [!WARNING]
> **Consumer and inference GPUs throttle `float64`.** Because torch2fmodel
> executes in `float64` to match McGill’s double-precision reference,
> datacenter GPUs with a 1:2 theoretical FP64:FP32 arithmetic ratio (such as
> NVIDIA A100, H200 and B200; measured on A100 40 GB above) accelerate batched
> scoring, whereas inference and consumer GPUs have much lower theoretical
> FP64:FP32 throughput (1:32 on T4; 1:64 on L4, L40S and consumer RTX
> 30xx/40xx/50xx GPUs) and may be slower than CPU (end-to-end scorer throughput
> on those throttled GPUs is unmeasured).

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
