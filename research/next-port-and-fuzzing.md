# How we test the historical waveform scorer

We compare two claims separately. For historical replication we ask whether
the scorer agrees with the pinned McGill Basic driver. For a publication
reading we ask whether a particular interpretation accounts for the same
observations. A single input can support the first claim and contradict the
second.

## Finish lines and warning signs

We require exact sample bounds, frame order and branch decisions. For
continuous quantities we set tolerances before a confirmatory comparison.
When the results diverge, we locate the first different operands and replay
that operation. We keep the smallest distinguishing input and the control
that still passes. A matching clipped score cannot recover a lost frame or
identify which exceptional branch ran.

The [verification guide](../docs/verification.md) covers the installed
package. We use the examples below to explain how we design its checks.

## Implementation and verification

### Frame selection and the shared corpus

**Native Torch matched the original McGill driver on every tested input.** `torch2fmodel.mcgill_frames(reference)` takes decoded CPU PCM16 in channel-first order. It returns inclusive zero-based sample endpoints and a tensor of absolute retained frame indices. The first twelve synthetic probes matched. Across the six SASSEC pairs, all twelve endpoints and all 2,748 stored frame indices matched. Those pairs contain five distinct reference waveforms. [Port and merged-main verification](https://github.com/turian-2027/2f-model/pull/50#issuecomment-7696816592)

We froze a seeded generator of 32 distinct sparse stereo WAVs before observing the new outputs. Native Torch reproduced both McGill endpoints and the entire stored frame list for every clip. Twenty-two clips produced at least one stored frame. For this pilot we used Python’s standard library to generate the corpus and a bounded reducer to shrink witnesses. The proposed Hypothesis versus Rust proptest comparison remains unmeasured. Thirty-two original-Octave invocations took 17.765 seconds in the first run and 21.213 seconds in the second. These timings exclude setup and shrinking and apply to these short signals. [Pilot and frozen observations](https://github.com/turian-2027/2f-model/pull/49) · [First Blacksmith measurement](https://github.com/turian-2027/2f-model/actions/runs/49258255552/job/151545359223)

All three seeded faults disagreed with original McGill and survived reduction and independent replay. The inclusive-threshold variant kept three extra frames. Dropping the right channel lost the single retained frame on a right-only input. An upper endpoint shifted by one gave [0, 1] on a one-sample, full-scale-positive clip, against McGill’s [0, 0]. Both frame lists were empty. Thus [0, 0] can also be a genuine endpoint pair on short input. Scorers returning only a frame list would conceal this particular error. [Reduced fixtures](../experiments/frame-pilot/README.md#blacksmith-results)

### Where the publication reading differs

Native Rust and the executable frozen Lean definitions processed the same 32 decoded stereo inputs. The Rust lower endpoint and its first covering frame agreed with the independently checked expectation on all 26 hits and six no-hit outcomes. Lean also evaluated the high endpoint and both gate modes, including a signed grid starting at −1,024 samples. The replay includes right-only, swapped-channel and lost-channel controls. The compiled Rust executable and Lean’s `--run` evaluator exercise the input representation on these cases. The earlier theorem covers all aligned inputs for the lower endpoint under its extraction assumptions. [Cross-language replay](https://github.com/turian-2027/2f-model/pull/52) · [Actual Rust and Lean rows](https://github.com/turian-2027/2f-model/actions/runs/49269620372/job/151584209895)

The two scientific questions give different counts on identical operands. We joined the measured McGill and Lean rows by case and checked the hashes of both the interleaved PCM bytes and the WAV containing them. For six clips with no qualifying window we aligned Lean’s absent bound with McGill’s observed [0, 0]. For comparing frame membership, we expressed Lean’s signed sample starts as zero-origin frame indices and restricted **both** observed lists to complete 2,048-sample frames on the same 1,024-sample hop.

| Comparison, 32 inputs | Cases that disagreed |
| --- | ---: |
| Torch versus original McGill on endpoints or stored frames | 0 |
| McGill versus the paper reading on the lower endpoint | 8 |
| McGill versus the paper reading on the upper endpoint, including agreement on absence | 0 |
| McGill versus the paper reading on the complete-frame list | 16 |
| Complete-frame list differed despite identical sample endpoints | 12 |

For example, `pilot-01` has 6,149 samples per channel. Both readings yield inclusive bounds [2040, 4103]. McGill stores frames 1–3. The paper overlap rule keeps frames 0–4, all of them complete. Padding cannot account for that difference. All eight differing lower endpoints occur in the deliberately staggered two-channel input family. These frequencies describe the generator’s choices. The pilot has no listener labels or population sampling. [All 32 paired observations](framing-profile-comparison.tsv)

### From one decoded frame to calibrated spectral power

`torch2fmodel.power.mcgill_frame_power(frame)` takes 2,048 CPU float64 samples in PCM-count units and returns 1,025 calibrated power bins. The trace used the degraded left channel at sample zero of the existing 65,536-sample fixture. The original Octave routine received exactly that frame, bypassing file reads and frame selection. All 1,025 Torch bins met their predeclared per-bin bounds. The largest absolute difference was 1.1921 × 10⁻⁷ in power units. A one-sample misalignment violated the comparison as intended. A weighted sum of the bins had directional derivative 1,247,642,596.8688152 by autograd and 1,247,642,596.8687744 by centered differences. This tests a derivative with respect to floating sample amplitudes for that fixed frame. [Power stage and controls](https://github.com/turian-2027/2f-model/pull/51) · [Measured Torch replay](https://github.com/turian-2027/2f-model/actions/runs/49273098237/job/151596150505)

### State, timing and reduction

We distinguish every physical FFT read from the observations stored for
feature reduction. In the [preroll fixture](../experiments/first-slice/mcgill/README.md)
the first frame updates the filters but does not enter the feature arrays.
We compare the emitted values on the next frame before measuring any
score difference. For the [end-of-file intervention](../experiments/first-slice/mcgill/sassec-end.md)
we keep the preceding observations and the clock fixed and change only the
membership of the last observation.

For numerical differences we compare the unrounded features independently.
For autograd we perturb the test waveform along a direction with stable branch
decisions and compare the derivative with centered differences. Deliberately
detaching a carried state must break the corresponding gradient check.
[Waveform probe](../experiments/first-slice/waveform/gradient.py) ·
[Batch probes](../experiments/batch/probe_gradients.py)

## How we design new challenges

Generate structured stereo clips. Place the first qualifying burst on one channel, the last on the other, then vary their separation and the file length around a hop or McGill block boundary. Include windows with magnitude sums 199, 200 and 201, signed extrema, silence and incomplete tails. These combinations probe interactions that single examples can miss. Uniform full-range PCM usually triggers at the beginning and gives little information about the onset search.

Run each chosen input under two named comparisons.

| Question | What to compare | Meaning of disagreement |
| --- | --- | --- |
| Does native Torch replicate McGill? | Compare both sample endpoints and the actual frame list with the pinned Octave driver. Record the no-hit representation and any error separately. | An unexplained discrepancy on a supported input blocks this stage. First confirm the same inputs, coordinates and observations. |
| Does a candidate implement the chosen paper reading? | Obtain the reference bounds from the archived [`PaperBounds`](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperBounds.lean) definition and pass the selected gate and an explicit list of candidate starts to [`PaperFramePolicy.selectFrames`](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFramePolicy.lean) (both tracked for `verify2fmodel` in [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311)). The Rust scanner in [verify2fmodel](https://github.com/turian/verify2fmodel/tree/main/formal/rust) supplies an additional check on the lower endpoint. | A different permitted finite-file grid is a separate profile. A result that violates a fixed clause under the same assumptions is a counterexample to that implementation’s conformance claim. The Rust and Lean onset results share a proven relationship. |

The scope of a clause matters when naming a discrepancy. The finite-file origin and padding admit alternatives in the reading. The five-sample boundary criterion says **strictly greater than 200**. Accepting exactly 200 conflicts with that clause when the gate is applied under the same PCM scale. The two ADB numerator interpretations concern a different stage. They yield different numbers on the existing reducer fixture, where McGill and its Python port both produce log₁₀(2). [Boundary criterion, ITU-R BS.1387-1 (2001), Annex 2 §5.2.4.4](https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1387-1-200111-S%21%21PDF-E.pdf#page=67) · [Two-reducer measurement](upstream-mov-reductions/README.md)

We concentrate new cases at thresholds, block crossings, partial windows and
asymmetric channel onsets. We vary one condition at a time when attributing
a difference. For example, a five-sample sum of 200 distinguishes strict
from inclusive comparison. A length change near the end of a recording
distinguishes implicit zero extension from a complete-window requirement.

We separate development examples from new challenges, save minimized PCM
and generation parameters, and distinguish rediscovered behavior from new
failures. We stop adding cases when they no longer exercise a new distinction.
A universal claim about indices or arithmetic needs a separate
[mathematical argument](../formal-methods-trials.md).
