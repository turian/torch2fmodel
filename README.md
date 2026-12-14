# 2f-model

A correctness-first PyTorch port of the April 2020 AudioLabs 2f calibration for McGill's Basic auditory model. Use `twof.features(reference, test)` for the two unrounded features and `twof.score(reference, test)` for the raw and clipped scores. The [waveform API](experiments/first-slice/waveform/README.md) accepts aligned, channel-first 48 kHz PCM on CPU. The reference uses signed int16 counts. The test also accepts continuous float64 amplitudes in the same units. On six historical waveform pairs, all 2,748 retained frame indices and detection decisions matched McGill, and the largest raw-score difference was 1.43 × 10⁻¹⁴ points. [Six-pair receipt](https://github.com/turian-2027/2f-model/pull/119#issuecomment-7699931820)

## Score equal-length clips together

Give each pair its own row in tensors shaped `[batch, channels, samples]`. Use
48 kHz, one or two channels, and the same device for both tensors. Reference
samples use signed int16 PCM counts. Test samples can also use float64 PCM counts
for waveform gradients.

```python
import torch
import twof

device = "cuda" if torch.cuda.is_available() else "cpu"
samples = torch.arange(32768, device=device, dtype=torch.float64)
tones = torch.tensor([440., 660.], device=device, dtype=torch.float64)
phase = 2 * torch.pi * tones[:, None] * samples / 48000
reference = (12000 * phase.sin()).round().to(torch.int16)[:, None, :]
test = (0.7 * reference.double()).requires_grad_()
result = twof.score_batch(reference=reference, test=test, chunk_frames=8)
print(result.raw, result.clipped)  # two [batch] tensors on device
result.raw.sum().backward()         # test.grad has shape [2, 1, 32768]
```

`device` can be `"cpu"` or `"cuda"`. Each reference determines its own frame
schedule on CPU. Scoring runs in float64 on the input device. Use
`twof.features_batch` for the two unrounded features. The optional
`chunk_frames` argument (default 16) bounds the number of frames per spectral
tile. Autograd retains information across tiles when the test requires gradients.
The historical scorer contains absolute values and maxima. On a sustained
fixture, the A100 and standalone CPU returned the same raw score and the same
derivative along the tested preroll disturbance. Roundoff changed which side
of an absolute-value tie some bands occupied, producing a largest samplewise
gradient difference of 2.16 × 10⁻⁶ or less. On an asymmetric fixture with
matching branch decisions, the largest raw-score gradient difference was
4.75 × 10⁻²⁰ or less. [Batch verification](experiments/batch/probe_gradients.py)

## Implementation status

Audited December 14, 2026 at [`29f2faa`](https://github.com/turian-2027/2f-model/commit/29f2faa9c6ce8ee2af83c8dc0a78bb3457adda2e). The McGill rows target historical replication at 48 kHz. The publication row targets a separately frozen interpretation of complete five-sample windows. Each evidence link identifies the revision or job that established the result. [Finish lines and warning signs](research/next-port-and-fuzzing.md#finish-lines-and-warning-signs) · [Roadmap for a trustworthy native PyTorch 2f-model](https://github.com/turian-2027/2f-model/issues/74)

| Stage and profile | What the evidence establishes | Remaining gap |
| --- | --- | --- |
| PCM16 bounds, publication reading | Lean refines the extracted Rust five-sample gate and lower-bound scan on aligned channels. The upper theorem covers the inclusive endpoint or absence given correctly reversed slices. A regenerated remap fault returned [5, 6] on two inputs whose correct ends are [4, 5]. [Endpoints](https://github.com/turian-2027/2f-model/pull/57#issuecomment-7697768456) · [Remap control](https://github.com/turian-2027/2f-model/pull/87#issuecomment-7699244552) | WAV decoding and the native caller's buffer reversal sit outside the upper theorem. |
| [Frame selection](twof/frames.py), McGill | Torch matched Octave's ordered frame indices on 12 probes, 32 structured cases and six SASSEC pairs (2,748 retained indices). Delaying one channel's onset by one sample on a block boundary moved the native start 2,043 samples earlier. [Six pairs](https://github.com/turian-2027/2f-model/pull/50#issuecomment-7696816592) · [Structured cases](https://github.com/turian-2027/2f-model/pull/49#issuecomment-7696942109) · [Block-boundary witness](https://github.com/turian-2027/2f-model/pull/80#issuecomment-7699011643) | Torch agreement here is empirical. |
| [Waveform read schedule](twof/read_plan.py), McGill | On six pairs Torch matched the 2,766 ordered paired read addresses and 2,748 retained frames. A synthetic preroll case exercised 64 reads, 63 stored frames and 40 modulation-eligible frames. [Read and clock controls](https://github.com/turian-2027/2f-model/pull/101#issuecomment-7699792155) · [Merged six-pair run](https://github.com/turian-2027/2f-model/actions/runs/49292543763/job/151663440395) | Window contents were checked against decoded PCM at the observed addresses. Octave’s in-memory sample buffers were not captured. |
| Rust forward scan, McGill | Lean proves the extracted **one-channel** helper returns the earliest complete qualifying window or absence for any valid range of at least five samples. The strict-guard mutant missed a window at the last valid start. [Extracted theorem and mutant](https://github.com/turian-2027/2f-model/pull/90#issuecomment-7699254102) | The historical stereo choice and outer block loop still need an extracted refinement. |
| [Spectral power](twof/power.py) and [band grouping](twof/excitation.py), McGill | All four available raw spectra met the FFT budgets. All 111,725 floored unit-basis outputs matched Octave exactly, including the band overlaps. [Merged spectral checks](https://github.com/turian-2027/2f-model/pull/84#issuecomment-7699015944) | The basis check isolates one input bin at a time. General floating-point accumulation and FFT error bounds remain open. |
| [Frequency spreading](twof/excitation.py) and [temporal state](twof/temporal.py), McGill | Torch reproduced 436 excitation values on two frames from the left reference and test channels. On one fixed-branch probe, the derivative from earlier test PCM to the next emitted band-63 value matched centered differences. Detaching the carried state zeroed the later derivative. [Excitation replay](https://github.com/turian-2027/2f-model/pull/59#issuecomment-7697540329) · [Composed gradient](https://github.com/turian-2027/2f-model/pull/81#issuecomment-7698959742) | This derivative used supplied frame starts and temporal coefficients. Full-score gradients remain open. |
| [Feature reduction](twof/reducers.py), McGill | Native Torch produces AvgModDiff1B and ADBB from supplied ordered observations. It reproduced six reducer fixtures and two exceptional outcomes. On McGill observations for the six pairs, both MOVs matched in every historical, earlier-start and complete-frame-only run (36 values). [Fixtures](https://github.com/turian-2027/2f-model/pull/86#issuecomment-7698990523) · [Six-pair replay](https://github.com/turian-2027/2f-model/pull/88#issuecomment-7699590201) | The waveform port still has to generate the modulation histories, detection probabilities and step counts. |
| [Feature-to-score calibration](twof/score.py), AudioLabs | From six archived McGill feature pairs and 182 archived Rust feature pairs, Torch reproduced the published rounded scores. A centered difference checked a local feature-space derivative. [Score replay](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153596) | Waveform-to-score parity and gradients remain open. |

**What changes at EOF?** Three of the six pairs had a final retained frame requiring 258 zeros per channel. Dropping that padded observation in McGill reproduced PyEvalAudio's six archived clipped scores within 1.43 × 10⁻¹⁴. The largest shift was +0.722262 points. This explains the measured six-pair score pattern. How another scorer handles EOF needs its own trace. [Six-pair intervention](https://github.com/turian-2027/2f-model/issues/71#issuecomment-7699021849)

**Why keep the native band table?** Substituting three printed ITU band edges into the original McGill scorer changed all five nonidentity scores in the six-pair comparison. The largest difference was 0.080375 points. The effect on agreement with listeners is unmeasured. [Six-pair intervention](https://github.com/turian-2027/2f-model/pull/62#issuecomment-7697899520)

Pull requests run the first-slice checks through GitHub Actions on Blacksmith. Devbox runs use already-provisioned warm workers. [Warm-worker availability](https://github.com/turian-2027/devbox/issues/1271)

**SASSEC waveform coverage.** The original McGill driver ran on all 182 ordered pairs. Its clipped scores met 168/168 published interior targets within 0.0005 and 14/14 identity targets exactly. Native PyTorch and audioeval-rs each met 168/168 and 14/14 on fresh waveform runs. Across all 182 pairs, Torch agreed with the original on both decoded PCM hashes and every clipping decision. The largest raw-score difference was 2.14 × 10⁻¹⁴ points. [Original McGill study](https://github.com/turian-2027/2f-model/issues/106) · [Native PyTorch comparison](https://github.com/turian-2027/2f-model/issues/105#issuecomment-7699649682) · [Rust waveform regression](https://github.com/turian-2027/2f-model/pull/99#issuecomment-7699506232)

Start with the [tool-by-tool go/no-go register for the two equal goals](formal-methods-trials.md), the [preliminary plan and smoke tests](2f-model-research.md#preliminary-plan-and-first-smoke-tests), the [frozen publications-only specification](research/publications-only/spec.md), and the [three experts on tooling and process](panel-review.md#publications-mcgill-defects-and-process).

The [publications-only track](research/publications-only/README.md) records which source claims have Lean checks, where the papers leave choices open, and how to compare a frozen reading with code.

Read the [research report](2f-model-research.md) for the numerical parity plan, published implementations, listening studies, and evidence about differentiability.

- [Which architecture can serve PyTorch, TensorFlow and JAX, and what Lean can verify](2f-model-research.md#14-choosing-a-verified-implementation-and-a-path-to-three-frameworks)
- [What Neon, Opus and Astra recommend building first](2f-model-research.md#16-what-the-three-experts-would-build-first)
- [Which ideas from Growing Verified Systems transfer to 2f](2f-model-research.md#15-which-ideas-from-growing-verified-systems-transfer-to-2f)
- [Anneal’s Rust-to-Lean proof boundary](2f-model-research.md#google-anneal-and-other-leads-from-the-lean-tooling-review) and [what the isolated TorchLean retry established](2f-model-research.md#what-the-isolated-allocator-retry-established)
- [TorchLean devbox sizing and upstream issue audit](2f-model-research.md#were-the-devboxes-too-small)
- [Rust-to-Lean tools](2f-model-research.md#what-the-rust-to-lean-ecosystem-can-genuinely-prove) and [C-GRiD requirements discovery](2f-model-research.md#where-c-grid-fits)
- [Existing stereo scorers and six-pair comparison](2f-model-research.md#13-which-public-implementations-can-reproduce-the-six-reference-pairs)
- [TorchLean maturity, smoke-test design and the latest panel review](2f-model-research.md#12-torchlean-maturity-and-the-next-smoke-test)
- [Expert advice on Lean, ONNX and multiple frameworks](2f-model-research.md#what-the-panel-recommended-about-generating-multiple-implementations)
- [What the score can measure](2f-model-research.md#5-what-the-score-can-measure)
- [How DeePAQ and other metrics compare](2f-model-research.md#7-which-modern-alternatives-actually-beat-2f)
- [PyTorch implementations and waveform gradients](2f-model-research.md#8-existing-pytorch-implementations-and-gradients)
- [Annotated literature guide](2f-model-research.md#10-annotated-literature-guide)
- [Panel feedback and the three follow-up experiments](2f-model-research.md#11-panel-review-of-the-expanded-report-and-follow-up-work)
- [Full replies from all three panelists](panel-review.md)
- [First reference-trace milestone](https://github.com/turian/2f-model/issues/1)
