# Publications-only specification

This track derives expected behavior from published equations and prose before consulting an implementation. The English specification records the reading, units, hypotheses and unresolved choices. Its Lean companion makes selected claims executable or states them as theorems.

## Stereo PCM boundaries

The first reader used ITU-R BS.1387-1, Kabal’s v2 report and the cited calibration publications. The reader reports no implementation checkout, execution or reference outputs, and discloses incidental search snippets from a code appendix and software documentation. The English file also identifies the original conference paper for which full text was unavailable. The following SHA-256 digests identify the two files preserved byte for byte at the original freeze. [Frozen commit](https://github.com/turian-2027/2f-model/commit/68a921c33b9aa064972b028e36e310fc595cde0e) · [Source clauses and reading record](spec.md)

| File | SHA-256 |
| --- | --- |
| [spec.md](spec.md) | `109ebc876028f4a1c4c8750fd657ac3b0b95f3b963d6659261276dcdd1ce2a15` |
| [PaperBounds.lean](PaperBounds.lean) | `6bef037c5daad6d96c5ad2b18fe6fae80c3ab898ef77f8603bda1c8166461654` |

- **Required by the cited boundary criterion.** On an aligned 48 kHz reference, five absolute PCM16 counts in either channel must sum to strictly more than 200. The channels and sample instants retain their identity. Test samples do not enter the calculation.
- **Reader’s interpretation.** Search complete, unpadded windows. Use the earliest qualifying start and the final sample of the latest qualifying window as inclusive bounds. The Lean representation encodes signed PCM16 in offset binary. The caller supplies frame starts and frame width is 2,048 samples. An absent bound under this profile retains no frames.
- **Open choices.** File-end padding, candidate-frame origin, the first filter update and the origin for modulation averaging can change results. The English file also identifies competing readings of the ADB numerator. A complete waveform score and the temporal feature reductions are outside this Lean module.

The module proves two definitional consequences, reference-only dependence and the absent-bound frame rule. Concrete kernel examples cover a short signal, strict equality, a right-channel hit, signed minimum, an impulse and overlap at supplied frame starts. On 14 December 2026 Blacksmith’s `paper-bounds` stage checked the frozen file with stock Lean 4.36.0 and warnings as errors, exiting 0. [Kernel run](https://github.com/turian-2027/2f-model/actions/runs/49238867747/job/151480247988) · [Formal workflow](../../.github/workflows/first-slice.yml) · [Standard runner](../../experiments/first-slice/run.py)

The post-review frame-policy companion adds the disabled boundary gate and signed physical frame starts. It checks the negative half-frame origin and the three candidate grids from the original English reading. [Acceptance criteria and provenance](frame-policy.md) · [Lean companion](PaperFramePolicy.lean)

## Coverage of the published metric

| Quantity | Source-derived English | Lean coverage in this track | Open choices or work |
| --- | --- | --- | --- |
| Data bounds and frame grid | Strict five-sample reference gate and overlap of complete 2,048-sample frames | `PaperBounds` defines sample bounds. `PaperFramePolicy` handles both gate modes and signed starts | Padding and grid origin at file ends |
| Complex spectrum and playback calibration | 2,048-sample symmetric Hann, normalized forward DFT, ten-frame calibration tone and playback level | `PaperSpectrum` specifies the finite sums and calibration, proves the shared sample address, checks frame counts, and identifies the endpoint, phase and scaling expressions | Underlying real arithmetic and trigonometry, calibration phase and PCM quantization, finite-file extension |
| Ear-model memory and initialization | Zero initial filtered excitation, separate histories by signal and channel, half-second exclusion for modulation averaging | `PaperFeatures` models separate states with supplied band inputs and explicit update and clock origins | Finite-file initial-state convention and clock origin |
| Stereo MOVs | Average independently weighted AvgModDiff1B channel values. For ADBB take the per-band maxima of probability and step contribution before combining bands | `PaperFeatures` gives both reductions from retained observations, represents missing values, and checks distinguishing fixtures | Which ADB numerator profile to apply and when the inputs reach the specified domain |
| 2019 2f and April 2020 recalibration | Authors distinguish the original internal PEAQ model from the McGill-based fit. The supplement gives the latter's two-feature mapping | `PaperFeatures` specifies the April 2020 raw and clipped head with supplied real operations and an executable rational interval path | The 2019 full text was unavailable to the first reader. Replicating the complete metric from waveforms remains open |

Each reader gives clause locations and numerical probes. [Boundaries, MOVs and 2f calibration](spec.md) · [Spectrum and playback calibration](spectrum.md) · [Feature equations](features.md) · [Feature verification](feature-verification.md) · [Four blind English comparisons](../publications-round-trip/README.md)

## Spectrum reader and assumptions

A fresh reader received images of printed pages 35–36 of ITU-R BS.1387-1 (2001) and used the 48 kHz sampling context and Annex 2 §§2.1.2–2.1.3, equations (1)–(6). The reader reports seeing no project code, project documents, implementation outputs or earlier findings. A separate commit preserves both submissions with the SHA-256 digests supplied by the reader, before integration and comparison. [Source freeze](https://github.com/turian-2027/2f-model/commit/0170927ce0bca1322cb9e77dc89b3385635bf361) · [Reader’s English submission and exposure statement](spectrum.md) · [Lean submission](PaperSpectrum.lean)

`adjacentFrameSample` applies to any indexed signal and every offset in the 1,024-sample overlap. `hannEndpoints` proves equality of two expressions after reduction modulo one turn. `forwardQuarterTurn` checks the sign supplied to the imaginary component, and `rawImaginaryNormalization` checks the `1/2048` factor symbolically. The operations in `ScalarOps` have no imposed algebraic laws. Interpreting the transform and calibration numerically requires real arithmetic, real trigonometry, a digital full-scale convention and a positive calibration norm. The complete-frame count chooses a zero-origin grid. The impulse spectrum and calibrated peak in the English record are mathematical predictions awaiting numerical comparison.

## Comparing a reading with an implementation

Have a fresh reader derive the English claims, source locations, assumptions, Lean statements and witness predictions from the named publications. Freeze the reader’s exact submission and its source-access disclosure before sharing implementation code or outputs. An integrator can then check the frozen files, recording any elaboration repair separately. Compare a named implementation and version using the same assumptions. When they disagree, preserve both predictions and localize the first differing quantity, including plausible alternatives wherever the publications leave the choice open.
