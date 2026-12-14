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

The module proves two definitional consequences, reference-only dependence and the absent-bound frame rule. Concrete kernel examples cover a short signal, strict equality, a right-channel hit, signed minimum, an impulse and overlap at supplied frame starts. The `paper-bounds` stage loads the original file in the existing Blacksmith formal job with stock Lean 4.36.0 and warnings as errors. The job log records the result for the commit it checks. [Formal workflow](../../.github/workflows/first-slice.yml) · [Standard runner](../../experiments/first-slice/run.py)

## Comparing a reading with an implementation

Have a fresh reader derive the English claims, source locations, assumptions, Lean statements and witness predictions from the named publications. Freeze the reader’s exact submission and its source-access disclosure before sharing implementation code or outputs. An integrator can then check the frozen files, recording any elaboration repair separately. Compare a named implementation and version using the same assumptions. When they disagree, preserve both predictions and localize the first differing quantity, including plausible alternatives wherever the publications leave the choice open.
