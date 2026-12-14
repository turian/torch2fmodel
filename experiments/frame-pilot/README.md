# Differential pilot for the McGill frame selector

Freeze 32 sparse stereo PCM16 operands before observing black-box outputs. Compare both inclusive sample endpoints and all absolute frame indices stored by the original McGill v1r0 Basic driver against native Torch. The generator pairs onset and offset bursts across channels around hop and 2,044-sample block edges, signed extrema and threshold sums 199/200/201. Two generated silence cases vary the input length. Each case serializes as a length and a list of zero-based [sample, channel, value] triples. All other sample values are zero.

Three independent mutations must each disagree with Octave on at least one case: accept equality at 200, observe only the left channel, shift the upper endpoint by one. Shrink with fresh Octave measurements while preserving which outputs disagree, check the original selector on the minimized control, then replay in a new Octave process. Record sample data, expected and observed decisions and elapsed times. Rates cover the measured inputs and invocation style. The reference program determines replication behavior. A difference from a separately named publication profile is a separate question.

## Blacksmith results

The original McGill driver and Torch agreed on both endpoints and every retained frame for all 32 distinct reference WAVs. The driver actually stored one or more frames on 22 clips. The 32 Octave invocations took 17.765 seconds in aggregate (108.1 clips/minute). Timing includes process startup and driver execution for each clip. Setup, waveform generation, Torch, shrinking and replays are outside this sum. [First measurement](https://github.com/turian-2027/2f-model/actions/runs/49258255552/job/151545359223) · [Frozen operands, per-WAV SHA-256 and Octave outputs](reference.jsonl)

| Changed behavior | Original case | Reduced length | Nonzero events | Expected bounds | Mutant bounds | Expected / mutant frame indices |
| --- | --- | ---: | --- | --- | --- | --- |
| inclusive | pilot-00 | 4087 | `[[0, 1, 40], [1, 1, -40], [2, 1, 40], [3, 1, -40], [4, 1, 40], [4086, 0, 32767]]` | `[4082, 4086]` | `[0, 4086]` | `[]` / `[0, 1, 2]` |
| high-plus-one | pilot-00 | 1 | `[[0, 0, 32767]]` | `[0, 0]` | `[0, 1]` | `[]` / `[]` |
| left-only | pilot-01 | 4100 | `[[4099, 1, 201]]` | `[4095, 4099]` | `[0, 0]` | `[3]` / `[]` |

The unchanged Torch implementation passed each reduced input; a separate fresh Octave run reproduced its observations. Shrinking greedily removes events, shifts them earlier or trims the tail while preserving the three mismatch flags. This produces reproducible witnesses with no claim of global minimality. No unexplained Torch/McGill difference occurred in this corpus. This pilot used a fixed-seed, standard-library generator and a bounded reducer; it did not compare property-testing libraries, measure throughput on full recordings, or establish publication conformance.

To replay one case on a worker configured by [the workflow](../../.github/workflows/frame-pilot.yml), save a row's `case` object as JSON and run `python experiments/frame-pilot/pilot.py --replay case.json`. Single-case replay checks the native result against Octave. The full corpus run also checks the frozen observations, active storage control and the three mutations.

## A one-sample change at the historical block boundary

Set the left channel to 400 over [2048,12288) in 16,384 sample instants. Move only the right start from 4091 to 4092 with the same amplitude and exclusive end. The first qualifying five-sample starts on the two channels change from (2044,4087) to (2044,4088). Predictions were recorded before running the original driver. [Preregistration and outcome](https://github.com/turian-2027/2f-model/issues/69)

| Right start | Predicted McGill sample bounds | Predicted McGill stored frames | Publication reading, complete frames |
| ---: | --- | --- | --- |
| 4091 | [4087,12291] | 3–11 | 0–12 |
| 4092 | [2044,12291] | 1–11 | 0–12 |

All ranges in the table are inclusive. The independent Python oracle scans each channel from beginning to end for complete windows whose sum of absolute PCM counts exceeds 200. A full 2,048-sample block contains exactly 2,044 possible window starts. If both channels first qualify in the same block, the later of their two starts wins. If they qualify in different blocks, the earlier start wins. A single active channel supplies its own first start. Appending samples to an incomplete winning block may introduce another qualifying channel and change the answer. The experiment exercises this with five then six sample instants. [Oracle and Octave replay](block_law.py) · [Owned Rust forward scanner tests](../first-slice/rust/tests/starts.rs)

[Stock Lean](McGillBlock.lean) models an optional earliest complete qualifying window per channel. It states the unique block partition, shows how the first hit restricts to the earliest active block, and proves that the resulting historical onset is at least the paper onset and at most 2,043 samples later. The first fixture reaches the bound. The theorem's inputs are window positions. Connecting those positions and the chosen block to the actual extracted McGill Rust loop is the [next implementation proof](https://github.com/turian-2027/2f-model/issues/83).

The reverse loop uses the greatest qualifying end from either channel in the first active block it encounters scanning backward. For a file of at least five samples, the reversed blocks partition complete-window ends in descending groups. A leftover block of one to four samples lies inside an already examined complete window at the file edge. Its nonnegative magnitude sum cannot pass the threshold unless that enclosing window does too. This explains why the greatest complete qualifying window end predicts the historical upper endpoint. The full-driver comparisons test this reasoning on the two variants, the short and append controls and the 32 shared pilot inputs. A historical no-hit sentinel of [0,0] and a genuine one-sample hit can have identical endpoints. The oracle treats files shorter than five separately.

At a shared nonnegative origin and on the same available frame grid, the overlap interpretation keeps frame starts at or before the upper sample whose 2,048-sample windows reach the paper onset. McGill starts at the hop containing its historical onset and stops before frame index floor((upper+1)/1024). On a common available grid and an active interval of at least one qualifying window, its stored indices form a subset of the overlap selection. Before availability restrictions the start indices can differ by up to three hops, and the upper cut removes up to one hop. The 4091 fixture reaches both endpoint differences. Comparing padded historical frames directly with complete-only paper frames can violate containment because a retained final frame may require padding. An empty half-open historical range has no last frame. These frame and reverse-loop arguments remain separate from the kernel-checked forward block model.
