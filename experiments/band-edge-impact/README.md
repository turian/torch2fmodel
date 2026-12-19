# Effect of the three published band edges on the six calibration scores

McGill's band table departs from the published ITU band edges at three places.
Replacing all three with the published values changed the clipped score on
five of the six calibration pairs, by at most 0.080375 points (Algo9). The
[measurements](#measured-on-the-six-calibration-pairs) follow the protocol
below.

Freeze both arms before observing score differences. Run original McGill Basic v1r0 and a byte-identical copy with three numeric literals replaced in `CB/PQCB.m`. In the copy, change band 28's upper edge from 933.113 to 933.119 Hz, band 66's lower edge from 3853.817 to 3853.348 Hz, and band 70's upper edge from 4643.482 to 4616.482 Hz (zero-based bands). Keep center frequencies, other band edges, frame selection, state and score mapping as implemented. This is a single joint intervention. [ITU-R BS.1387-1 Table 6, pp. 37–38](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=37) · [Source comparison](https://github.com/turian-2027/2f-model/issues/58#issuecomment-7697287921)

Use the six fixed SASSEC reference/test pairs on the repository manifest. Require the pinned archives, the individual WAV digests, the exact source hashes before and after the edit, and a fresh Octave process per arm and pair. Require all twelve historical MOV bit patterns to reproduce the earlier unmodified-driver receipt. Check that each historical clipped score agrees with its published value at three-place rounding precision. For the identity pair both MOVs must equal zero and the score must clip to 100 in both arms. As a positive control, energize only zero-based FFT bin 198 at unit power. With 48 kHz/2048 bin spacing, some of this bin contributes to historical band 70. The replacement must leave exactly the band floor there. [Frozen pair manifest](../six-pairs/inputs.json) · [Earlier binary64 feature observations](../first-slice/results/mcgill-trace-49228900211.json)

Record ADBB, AvgModDiff1B, raw and clipped 2f scores for all pairs. Report signed differences as the three-edge arm minus the historical arm. Any finite size and either sign are admissible, including zero. Measurements apply to these six examples and five distinct reference recordings. Listening quality and attribution to a single edge require separate evidence. [Study issue](https://github.com/turian-2027/2f-model/issues/61)

## Measured on the six calibration pairs

Replacing the three edges together changed the clipped score for five of the six pairs. One of the six scores still rounds to the historical three-decimal value. The largest absolute change was 0.080375 points on Algo9. The single-bin control put 0.621898667 power in historical band 70 and 1e-12 in the three-edge arm. The identity control stayed at 100. [Blacksmith run](https://github.com/turian-2027/2f-model/actions/runs/49276752530/job/151608789710) · [Full-precision MOVs, scores and input provenance](results.json)

| Test signal | Historical clipped 2f | Three-edge clipped 2f | Δ clipped | Δ ADBB | Δ AvgModDiff1B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Algo14 | 0.533084 | 0.529618 | -0.003467 | -0.000061880 | +0.394573606 |
| Algo9 | 21.412897 | 21.493272 | +0.080375 | -0.002007186 | -0.232189933 |
| Algo2 | 34.549621 | 34.553887 | +0.004266 | -0.000186259 | +0.002635868 |
| Algo7 | 63.713515 | 63.715739 | +0.002224 | -0.000018805 | -0.003004652 |
| Algo8 | 89.367411 | 89.367791 | +0.000380 | +0.000005908 | -0.000727682 |
| Identity | 100.000000 | 100.000000 | +0.000000 | +0.000000000 | +0.000000000 |
