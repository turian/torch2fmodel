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
