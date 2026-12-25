# Original McGill v1r0 on SASSEC

The unchanged original driver reproduced all 168 published interior SASSEC scores within the inclusive 0.0005 interval and clipped all 14 identities to exactly 100. Native PyTorch matched those 182 original rows within 2.1317 × 10⁻¹⁴ score points ([measured results](#measured-results)).

This census measures McGill's original Basic driver under Octave for the 182 ordered reference/test pairs in the pinned AudioLabs CSV. Two finite feature values can produce the same clipped score. The private JSONL checkpoint therefore retains ADBB and AvgModDiff1B (including their Octave binary64 words), the raw and clipped AudioLabs scores, both canonical interleaved stereo PCM16 SHA-256 values, CSV paths and the rounded target. The complete ZIP hash binds the original WAV containers. The CSV uses `anchor/` where the ZIP uses `anker_mix/`. [Study and budget](https://github.com/turian-2027/2f-model/issues/106) · [14-reference frame census](https://github.com/turian-2027/2f-model/issues/104)

The original `PQevalAudio` runs separately for each pair with the unchanged McGill defaults, the existing Octave WAV shim and two case-sensitive filename aliases. The adapter calls the original `PQavgMOVB` on the surviving state with its historical warmup and checks both displayed MOVs. The six known pairs must first reproduce the binary64 features archived from the original driver. Runtime on those six estimates the remaining budget. The corpus comparison reports the count of 168 interior scores within the inclusive 0.0005 interval and the count of 14 identities clipped to exactly 100. A discrepancy is a measured outcome. Membership, PCM identity, finite values, calibration, and the six control features are checked independently.

The [CI workflow](../../.github/workflows/original-mcgill-182.yml) stages the published inputs and checks their hashes. On a warm worker with the same staged inputs and environment, run `python3 experiments/original-mcgill-182/census.py --checkpoint "$DEVBOX_OUT_DIR/rows.jsonl"`. A fresh collection prints every completed pair immediately and appends it to the checkpoint. Reusing that path reruns the six controls and continues the remaining pairs. After a worker interruption, recover the JSON after each `MCGILL182 ` marker from the private job log, starting with the profile. Supply the recovered lines in a fresh checkpoint on the same numerical profile. In CI, put the recovered lines in `experiments/original-mcgill-182/partial.jsonl` on the study branch and rerun with the full option. The workflow stages that checkpoint before the scorer starts. Remove the partial file after capturing the finished receipt. Invalid rows, duplicates and changed profiles fail. Supply `--full` with a fresh checkpoint to remeasure every pair against a frozen archive.

Once a complete receipt exists, the ordinary run checks its membership, input hashes and score arithmetic for all 182 records, then recomputes the six controls and two additional pairs from WAV. The workflow's manual full option recomputes all 182 from WAV. Only numeric receipts enter this repository.

## Exporting a complete measurement

We keep the append-only checkpoint in completion order. On the measurement
worker with the staged inputs, we export a complete checkpoint to **new**
files in the published CSV order. For example, from the repository root we run

```sh
uv run --locked python experiments/original-mcgill-182/finalize.py --checkpoint "$DEVBOX_OUT_DIR/rows.jsonl" --output "$DEVBOX_OUT_DIR/published.jsonl"
```

We check the measurement profile, CSV, decoded PCM digests, feature words,
score arithmetic and exact membership before writing the 182 records after the
profile header. The sidecar `published.sha256` contains the exported file's
SHA-256. We also accept a checkpoint with the frozen profile so CI can
reorder a reversed copy of the archived records and compare both files byte
for byte. Reordering a checkpoint does not authenticate a measurement.

## Measured results

The untouched original driver produced both features for all 182 pairs on 14 references (182 distinct WAV paths). All six controls reproduced their archived feature words exactly before expansion. The capture used Octave 8.4.0 on x86-64 with FFTW 3.3.10 (three FFTW threads) and no explicit OMP or OpenBLAS thread override. The six wall times ranged from 60.4 to 66.7 seconds per pair with three pairs running concurrently. They predicted 63.3 minutes for the remaining 176. The complete scoring step took 64.2 minutes.

Against the published CSV, 168/168 interior scores fell within the inclusive 0.0005 interval and 14/14 identity scores clipped to exactly 100. The largest absolute difference was 0.000498691749229238 score points for `Algo3/nodrums_inst_sim_1.wav` (McGill 38.24050130825077, published 38.241). 14 raw scores changed under clipping. [Full capture on Blacksmith](https://github.com/turian-2027/2f-model/actions/runs/49292789227/job/151664288613)

The first trial forced OMP and OpenBLAS to one thread. Its Algo7 feature words differed from the archive by one and ten binary64 steps, despite agreeing with the published rounded score. Restoring the historical workflow environment and process concurrency recovered the six anchors. A [later bisect](https://github.com/turian/verify2fmodel/issues/268#issuecomment-7823611582) isolated part of the cause. With `OMP_NUM_THREADS` unset, Octave 8.4.0 runs FFTW on up to three threads, as this capture did, and one thread changes the rounding of the 2,048-point FFT, including Algo7's AvgModDiff1B by one step. The ten-step difference was not reproduced and its cause is unmeasured. [First trial](https://github.com/turian-2027/2f-model/actions/runs/49291809249/job/151660927538)

A separate comparison joined native PyTorch's fresh waveform outputs to the original rows. All 182 ordered pairs, both PCM hashes per pair and all clipping decisions matched. Maximum absolute differences were 1.4211 × 10⁻¹³ for AvgModDiff1B, 4.4409 × 10⁻¹⁶ for ADBB, and 2.1317 × 10⁻¹⁴ points for both raw and clipped scores. Counts of numerically identical values were 50, 160, 130 and 130 respectively. All met the budgets fixed before seeing the original corpus receipt. [Pair-level comparison and frozen budgets](https://github.com/turian-2027/2f-model/issues/105#issuecomment-7699649682)
