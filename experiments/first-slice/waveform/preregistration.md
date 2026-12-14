# Six-pair and synthetic waveform acceptance

Record the budgets before examining output from the waveform port. The pinned McGill Basic driver ran the six archived SASSEC files and the existing 65,536-sample, early-distortion synthetic pair. The ground truth includes the two reducer features and their ordered operands for every retained frame. The six-pair WAV archive and each decoded source file have recorded SHA-256 digests. Reuse these captures. [Complete six-pair operands](../results/sassec-reducer-inputs.tsv) · [Exact native feature words](../results/sassec-reducer-arms.json) · [Synthetic and original six-pair outputs](../results/mcgill-trace-49228900211.json)

| Quantity | Criterion |
| --- | --- |
| Sample bounds, ordered retained frame IDs, warmup count, detected mask (Pc > 0.5) and final clipping branch | Exact agreement for every case; report the first mismatching absolute frame. |
| Per-channel modulation Mt1B; pooled steps Qc | Per-value absolute error ≤ 1e-9 + 1e-9 × abs(native). |
| Per-channel weights Wt | Per-value absolute error ≤ 1e-10 + 1e-10 × abs(native). |
| Pooled probability Pc | Per-value absolute error ≤ 1e-10. |
| AvgModDiff1B and ADBB | Absolute error ≤ 1e-8 and 1e-9 respectively on outputs of public `features`. |
| Raw and clipped score | Absolute error ≤ 4e-8 on public `score`. For the six published pairs, also require exact three-decimal rounding and exact clipping to 100 for identity. |

These are CPU float64 engineering budgets. A full 2f point is the scale unit. The raw-score allowance includes the modulation feature allowance multiplied by 0.898 and the ADB allowance multiplied by 27.1451, with room for elementary evaluation roundoff. No tolerance applies to a branch decision. Check both public entry points separately. Require the same reference selection when the synthetic test waveform is replaced by the reference. Compare that identity to the perturbed native case, and exercise integer-count and floating PCM-count paths. The first differing stage localized by this replay is the earliest failing *observed* checkpoint, in frame order for row comparisons. Raw upstream FFT or filter state beyond the archived checkpoints requires a smaller targeted probe. Predicted pass criteria are independent of speed and listener judgments.
