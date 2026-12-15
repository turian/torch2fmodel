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

At this clip and chunk size, batching increased A100 throughput and reduced single-thread CPU throughput. The A100 batch used 198 MiB of peak PyTorch allocations for forward and 824 MiB with backward. The separate host-to-device input transfer took 2.3 ms. [CPU benchmark and chunk-size sweep](https://github.com/turian-2027/2f-model/actions/runs/49408780755) · [A100 timings, memory and environment](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715522929)

## Why gradients can differ

The historical scorer contains absolute values and maxima. On a sustained
fixture, the A100 and standalone CPU returned the same raw score and the same
derivative along the tested preroll disturbance. Roundoff changed which side
of an absolute-value tie some bands occupied, producing a largest samplewise
gradient difference of 2.16 × 10⁻⁶ or less. On an asymmetric fixture with
matching branch decisions, the largest raw-score gradient difference was
4.75 × 10⁻²⁰ or less. [A100 gradient measurements](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715480172)

For a fresh comparison, enable the optional timing study in the
[waveform workflow](../.github/workflows/waveform-score.yml).
The [benchmark](../experiments/batch/timing.py) separates forward and
backward work. Keep the device, thread count, batch size, tile size, input
placement and synchronization policy fixed when comparing two runs.
