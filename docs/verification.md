# What the 2f-model checks establish

The historical profile reproduces the two PEAQ Basic features used by the
April 2020 AudioLabs calibration. The reference is McGill PQevalAudio Basic
v1r0 running under GNU Octave with a WAV compatibility adapter. The comparison
covers neither the remaining PEAQ features nor ITU conformance.

## Evidence from the research runs

| Claim | Evidence | Scope |
| --- | --- | --- |
| Calibration | [Six McGill and 182 Rust feature pairs](../experiments/first-slice/README.md) | Supplied features bypass the auditory model. |
| Reference frames | [14 original-driver reference schedules](../experiments/reference-census/README.md) and [32 structured cases](../experiments/frame-pilot/README.md) | Reference-only gating, including a stereo onset discontinuity. |
| Waveform computation | [Six-pair replay](../experiments/first-slice/waveform/README.md) | 2,748 retained observations. Processing also advances state on preroll frames. |
| CPU comparisons | [Original-driver receipt](../experiments/original-mcgill-182/README.md), [scalar results](../experiments/six-pairs/results/sassec-native-torch.jsonl) and [batch run](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7716098608) | 182 ordered pairs share 14 references. The six development pairs are included. |
| CUDA batches | [A100 forward results](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715522929) and [gradient comparison](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715480172) | Historical run on one GPU configuration. A later wheel needs its own CUDA measurement. |
| Waveform autograd | [Fixed-branch checks and detachment control](../experiments/first-slice/waveform/gradient.py) | Derivatives are local. Absolute-value ties can change samplewise gradients. Listener benefit remains unmeasured. |
| Formal refinement | [Extracted Rust and Lean proofs](../experiments/first-slice/aeneas/README.md) | Selected discrete algorithms and their stated preconditions. PyTorch execution has empirical coverage only. |

## Evidence by computation stage

| Stage and profile | What the evidence establishes | Remaining gap |
| --- | --- | --- |
| PCM16 bounds, publication reading | Lean refines the extracted Rust five-sample gate and lower-bound scan on aligned channels. The upper theorem covers the inclusive endpoint or absence given correctly reversed slices. A regenerated remap fault returned [5, 6] on two inputs whose correct ends are [4, 5]. [Endpoints](https://github.com/turian-2027/2f-model/pull/57#issuecomment-7697768456) · [Remap control](https://github.com/turian-2027/2f-model/pull/87#issuecomment-7699244552) | WAV decoding and the native caller's buffer reversal sit outside the upper theorem. |
| [Frame selection](../torch2fmodel/frames.py), McGill | Torch matched Octave's ordered frame indices on 12 probes, 32 structured cases and six SASSEC pairs (2,748 retained indices). Delaying one channel's onset by one sample on a block boundary moved the native start 2,043 samples earlier. [Six pairs](https://github.com/turian-2027/2f-model/pull/50#issuecomment-7696816592) · [Structured cases](https://github.com/turian-2027/2f-model/pull/49#issuecomment-7696942109) · [Block-boundary witness](https://github.com/turian-2027/2f-model/pull/80#issuecomment-7699011643) | Torch agreement here is empirical. |
| [Waveform read schedule](../torch2fmodel/read_plan.py), McGill | On six pairs Torch matched the 2,766 ordered paired read addresses and 2,748 retained frames. A synthetic preroll case exercised 64 reads, 63 stored frames and 40 modulation-eligible frames. [Read and clock controls](https://github.com/turian-2027/2f-model/pull/101#issuecomment-7699792155) · [Merged six-pair run](https://github.com/turian-2027/2f-model/actions/runs/49292543763/job/151663440395) | Window contents were checked against decoded PCM at the observed addresses. Octave’s in-memory sample buffers were not captured. |
| Rust forward scan, McGill | Lean proves the extracted Rust stereo selector implements the historical block rule for every pair of equal-length decoded PCM16 channels with at least five samples, including partial final blocks. Its onset can lag the earliest qualifying window by at most 2,043 samples when activity exists. [Merged proof and regenerated mutant](https://github.com/turian-2027/2f-model/pull/108#issuecomment-7700471562) | The proof assumes the pinned extraction and primitive models. The Torch selector and reverse search have separate evidence. |
| [Spectral power](../torch2fmodel/power.py) and [band grouping](../torch2fmodel/excitation.py), McGill | All four available raw spectra met the FFT budgets. All 111,725 floored unit-basis outputs matched Octave exactly, including the band overlaps. [Merged spectral checks](https://github.com/turian-2027/2f-model/pull/84#issuecomment-7699015944) | The basis check isolates one input bin at a time. General floating-point accumulation and FFT error bounds remain open. |
| [Frequency spreading](../torch2fmodel/excitation.py) and [temporal state](../torch2fmodel/temporal.py), McGill | Torch reproduced 436 excitation values on two frames from the left reference and test channels. On one fixed-branch probe, the derivative from earlier test PCM to the next emitted band-63 value matched centered differences. Detaching the carried state zeroed the later derivative. [Excitation replay](https://github.com/turian-2027/2f-model/pull/59#issuecomment-7697540329) · [Composed gradient](https://github.com/turian-2027/2f-model/pull/81#issuecomment-7698959742) | This derivative used supplied frame starts and temporal coefficients. The public waveform derivative agreed with centered differences along one direction at two branch-stable step sizes. Crossing a detection truncation boundary changed the measured slope. [Waveform gradient](https://github.com/turian-2027/2f-model/issues/93#issuecomment-7699932378) |
| [Feature reduction](../torch2fmodel/reducers.py), McGill | Native Torch produces AvgModDiff1B and ADBB from supplied ordered observations. It reproduced six reducer fixtures and two exceptional outcomes. On McGill observations for the six pairs, both MOVs matched in every historical, earlier-start and complete-frame-only run (36 values). [Fixtures](https://github.com/turian-2027/2f-model/pull/86#issuecomment-7698990523) · [Six-pair replay](https://github.com/turian-2027/2f-model/pull/88#issuecomment-7699590201) | The waveform driver now generates these values. Intermediate comparisons cover selected traces. [Modulation history](https://github.com/turian-2027/2f-model/pull/110#issuecomment-7699968621) · [Detection branches](https://github.com/turian-2027/2f-model/pull/109#issuecomment-7700245770) |
| [Feature-to-score calibration](../torch2fmodel/score.py), AudioLabs | From six archived McGill feature pairs and 182 archived Rust feature pairs, Torch reproduced the published rounded scores. A centered difference checked a local feature-space derivative. [Score replay](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153596) | Waveform parity is measured on the SASSEC corpus below. Training utility and listener agreement on new material remain open. |

## Reproduce a private wheel check

Run the [wheel workflow](../.github/workflows/waveform-score.yml) on the
revision being evaluated. It builds the source archive and its wheel once,
checks metadata and file contents, and records SHA-256 values in the build
summary. Each test job verifies those hashes, installs the wheel into a clean
locked CPU environment, and runs the examples and API checks outside the
checkout. The optional timing study is separate from acceptance.

The reference Python job also runs waveform and gradient probes and scores all
182 pairs individually and in batches. It fetches SASSEC separately. Input
archive, CSV, frozen original-driver receipt and decoded PCM hashes must match.
The [comparison](../experiments/six-pairs/torch_sassec.py) checks absolute
errors of at most 1e-8 for AvgModDiff1B, 1e-9 for ADBB and 4e-8 for raw and
clipped scores. It compares clipping decisions separately. All 168 interior
scores must fall within 0.0005 inclusive of the published values and all 14
identities must clip to exactly 100.

For a release, cite the workflow run, source revision, environment and both
artifact hashes. Any rebuild needs new qualification. The research results
above do not qualify a new archive. [Release record](https://github.com/turian-2027/2f-model/issues/141)
