# Basic FFT power to frequency-spread excitation

## Acceptance criteria fixed before measuring

Use the SHA-checked McGill v1r0 release and the same stereo PCM pair as the temporal trace. Run the unmodified analysis first, then insert passive probes and rerun the full driver. Require identical complete MOV precursor structures and both resulting MOVs. Observe left reference and test at sample starts 0 and 1024. Preserve native CPU float64 precision throughout.

* Starting from each native 1,025-bin power vector, compare each weighted bin with an absolute limit of 2e-13 times the magnitude of the reference (exact zero for a reference zero). Compare independently the 109 grouped powers, the 109 noise-added powers, and the 109 normalized frequency-spread outputs with relative limits of 5e-13, 5e-13 and 2e-11. The grouping sum spans at most a few dozen positive bins. Spreading includes 109-term sums, power laws and geometric-series normalizations, and has a larger rounding budget.
* Run the composed path from original PCM through the existing Torch FFT. At every weighted bin use the earlier FFT amplitude error budget scaled into weighted power units, plus the weighting allowance. At grouped/noise-added powers, frequency-spread excitation and carried temporal state/output, compare each value to the native trace with mixed limits of 1e-8 absolute plus 1e-9 relative. Absolute slack covers cancellation in individually weak bins. Require the original Es and both temporal state/output arrays to join the existing pinned trace at every signal, frame and band.
* Exercise silence and require the 1e-12 band floor. Use a deliberate one-bin permutation of the captured spectrum as a wrong implementation and require a frequency-spread comparison failure. In a positive broadband power spectrum, check the derivative of a nonuniform weighted sum of excitation along a nonconstant direction with centered differences (relative step 1e-5, relative error at most 1e-6, positive finite directional response). This checks autograd away from floor ties. The step 1e-5 multiplies the whole test direction, whose components set the change in each bin.
* Report absolute errors and fractions of the error budgets by stage. This slice stops at unsmeared excitation plus its existing temporal consumer. Noise-difference spectra, modulation, adaptation, final features and time/channel aggregation require additional comparisons.

The fixed lookup tables and processing order target the behavior of the McGill Basic implementation at 48 kHz. A separate comparison to the publication is required before attributing its constants or behavior to BS.1387.

### Grouping on every unit basis spectrum

The same native replay calls the original `PQgroupCB` directly with unit weighted power in one bin at a time. It compares all 1,025 × 109 floored outputs with the grouping operation used in `mcgill_excitation`, and checks a separate silent spectrum. An independent interval calculation uses integer ticks of 1/4000 Hz for both the decimal table and FFT half-bin edges. It checks that every positive overlap at unit power is observable above the floor. The preregistered per-cell absolute tolerance is 2e-13 and floor membership must agree exactly. These checks exercise one coefficient at a time. The earlier waveform spectra exercise sums with multiple contributions.

Changing one edge at a time in the Torch grouping function must affect exactly four bin/band cells across the three changes. The two gap corrections increase contributions at (40, 28) and (164, 66), and narrowing the historical overlap reduces contributions at (197, 70) and (198, 70). The replay also compares raw FFT powers on all four traced spectra with the calibrated-power error budget before weighting, and compares all 1,025 ear gains on an all-ones spectrum. [Preregistered criteria](https://github.com/turian-2027/2f-model/issues/68)

### Exact frequency geometry

[BandGeometry.lean](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/excitation/BandGeometry.lean) (archived at pre-prune commit `95d8be29`; tracked for `verify2fmodel` in [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311)) models each band and bin as an interval on a signed integer frequency axis. The bin width at 48 kHz and a 2,048-point FFT is exactly 93,750 quarter-millihertz ticks. Bin zero extends down to −46,875 ticks. The universal statements bound each pre-floor overlap numerator between zero and one bin width, give zero for disjoint intervals, and show that splitting an ordered band at a shared edge preserves its contribution. Dividing by 93,750 gives the exact rational coefficient.

In the archived [`BandGeometry.lean`](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/excitation/BandGeometry.lean) at `95d8be29`, a separate closed Lean proposition checked four rows of [pre-floor numerators](band-edges.tsv) (tracked for `verify2fmodel` in [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311)). Each row gives the zero-based bin, zero-based band, historical numerator, and printed-edge numerator. The original-Octave unit-basis replay checks the historical columns after flooring and the Torch intervention checks the alternate columns. Both use the same four rows and the already declared 2e-13 coefficient budget. The full 111,725-cell numerical study exercises all band-table entries. The universal proof concerns mathematical interval geometry. Floating-point sums on arbitrary spectra, exposure to the band floor and the rest of the auditory model each require their own evidence. [Preregistered values](https://github.com/turian-2027/2f-model/issues/68#issuecomment-7698782945) · [Original all-bin measurement](https://github.com/turian-2027/2f-model/pull/84#issuecomment-7698828811)

### Derivative at the band floor

Grouped band power is max(sum, 10⁻¹²), which has a kink where the sum equals the floor. [The floor test](../../../tests/test_band_floor.py) uses adjacent binary64 powers whose weighted values fall just below, exactly at and just above 10⁻¹², in four FFT bins from low to high frequency.

| Weighted band sum | Band power | Derivative with respect to the bin's power |
| --- | --- | --- |
| Below the floor | 10⁻¹² | 0 |
| Equal to the floor | 10⁻¹² | the bin's ear gain on PyTorch 2.8 to 2.13, 0 on 2.14 to 2.16 |
| Above the floor | the sum | the bin's ear gain |

Differences taken on one side recover 0 and the ear gain. At equality, autograd follows PyTorch's rule for `clamp_min`, which changed in 2.14.0. PyTorch 2.8 to 2.13 give the right-hand derivative, and 2.14.0 to 2.16.0 give the left-hand one. Both are valid at the kink, so the test accepts either and nothing else. A centered difference across the kink gives half the ear gain and matches neither side, so it cannot serve as an oracle there. The test also shows that a floor written with `torch.maximum`, which halves the derivative at the tie, is rejected.

We measured this on CPU with ten releases, from 2.8.0 to 2.16.0. The tie needs a band sum of exactly 10⁻¹². Digital silence gives a sum of 0, which is below the floor, so its derivative is 0 on every version.

## How the check runs

The original-McGill CI job regenerates six checkpoints in its working directory on each run, using a passive hook placed immediately after the original spreading calls. It then runs the Torch comparison in the same job. The independently frozen temporal fixture binds the end of this stage to two consecutive driver calls. Both signal streams belong to the left channel of one synthetic stereo pair. CI's PyTorch feature job runs the silence and derivative controls through `make test`.

The broadband derivative above uses low powers. A second control takes the four PCM spectra that the whole-driver trace observes, with a direction equal to each bin's power times 0.25 to 1.25, so the step 1e-5 changes every bin by that fraction of 1e-5. Autograd must match the centered difference to a relative 1e-6. Detaching the level-dependent upward slope leaves the value unchanged and must move the derivative by more than a relative 1e-4.

The 109 lower edges, centres and upper edges in `torch2fmodel/_basic_bands.py` are the tabulated frequencies from McGill v1r0's `PQCB('Basic')`. Three neighbouring boundaries in this table differ from ITU-R BS.1387-1 Table 6 (November 2001, PDF pages 37–38). Band indices start at zero. Kabal's v2 technical report §2.6 describes fractional bin overlaps. [McGill release](https://www.mmsp.ece.mcgill.ca/Documents/Downloads/PQevalAudio/) · [ITU-R BS.1387-1, Table 6](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=38) · [Kabal §2.6](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf#page=11)

| Bands | McGill preceding upper / following lower (Hz) | Printed shared boundary (Hz) |
|---|---:|---:|
| 28 / 29 | 933.113 / 933.119 | 933.119 |
| 65 / 66 | 3853.348 / 3853.817 | 3853.348 |
| 70 / 71 | 4643.482 / 4616.482 | 4616.482 |

The first two pairs leave gaps and the last counts part of two FFT bins in both bands. Preserving the historical table is necessary for McGill replication. The discrepancy by itself gives no estimate of its effect on listening-test predictions.

### Additional single-bin experiment preregistration

Starting from known all-zero power or a single bin of power 1024 at zero-based bin 197 or 198, compare all four Torch stages against the individual unmodified Octave reference routines with the same direct-power tolerances above. Require every silent band to reach exactly the floor and acquire positive internal noise. On **both** active probes, require a deliberate change from McGill band's 70 upper edge to the published 4616.482 Hz to violate the direct grouped-power tolerance in that band. The replay makes this change in the band table from which the scorer builds its grouping, and requires the two active probes to differ from McGill in band 70 and nowhere else. These extra stimuli enter after the FFT. The whole-driver trace above exercises the audio path.

## Which spectra the historical spreading formula supports

`mcgill_excitation` accepts finite nonnegative CPU float64 powers whose computed one-sided sum per 1,025-bin spectrum is at most **2³⁵**. This bound covers physically calibrated PCM16 with headroom and excludes large injected spectra that can overflow or make the native geometric sum divide by zero.

For the unnormalized 2,048-point DFT, Parseval bounds the one-sided power sum by the two-sided sum, `2048 × Σ(g × w[j] × x[j])²`. Here `g` is the calibration gain, `w` the symmetric Hann window and `|x[j]| ≤ 32768`. The squared window sum is 3 × 2047 / 8 < 768. The calibration offset `d` is between zero and one half. Concavity gives sin(πd) ≥ 2d, so the peak factor sin(πd) / (πd(1−d²)) ≥ 2/π. Substitution in the [native gain formula](../../../torch2fmodel/power.py) gives g < 0.004. The power sum is at most 2048 × 768 × (0.004 × 32768)² < 2.703 × 10¹⁰. The API limit is about 27% higher. This derivation concerns the mathematical transform. The native replay separately checks the binary64 frontend.

The outer-ear power gain is at most 10^(6.5/10) < 4.5. Each single band's overlap weights are in [0,1], including the historical noncontiguous boundaries. The group floor is 10⁻¹² and internal noise is less than 10 (the lowest center is 91.708 Hz). Each pitch is therefore at most 4.5 × 2³⁵ + 10 on the accepted domain. Its upward spreading coefficient is below 10^(−0.6) × (4.5 × 2³⁵ + 10)^0.05 < 0.911. The tighter PCM16 power bound gives 0.901 as an upper bound. This margin lets the port keep the original `(1−uᵐ)/(1−u)` expression. The program checks the input budget before ear weighting.
