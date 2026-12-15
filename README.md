# torch2fmodel

Score audio quality against a reference with a native PyTorch implementation of the April 2020 AudioLabs 2f calibration and the historical McGill Basic auditory model. Higher scores indicate better quality on the model’s 0–100 scale.

| To score | Input shape at 48 kHz | Device | API |
| --- | --- | --- | --- |
| One aligned pair | `[channels, samples]` | CPU | `twof.score` or `twof.features` |
| Equal-length pairs | `[batch, channels, samples]` | CPU or CUDA | `twof.score_batch` or `twof.features_batch` |

CPU and NVIDIA A100 float64 batches reproduced all **182 published SASSEC scores**, including 14 exact identity scores of 100. The 182 pairs share 14 distinct references. On the six pairs with per-frame traces, all 2,748 retained frame indices and detection decisions agreed with McGill. [CPU verification](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7716098608) · [A100 verification](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715522929)

## Install and score a waveform

**0.9.0 is being qualified privately.** From this checkout, use `uv pip install .`
in a Python 3.10+ environment with PyTorch 2.13 or later. Import the package as
`import torch2fmodel as twof`. Scoring needs neither Octave nor MATLAB.

To score two aligned PCM16 WAVs from the checkout, run
`python examples/score_wav.py reference.wav estimate.wav`. The example
checks the sample rate and reports both scores and the retained frame count.

**A score of 100 can mean an empty analysis.** A silent or very short
reference can retain zero frames even when the estimate contains audible errors.
Check `twof.mcgill_read_plan(reference)` before interpreting that result.
The scorer does no resampling, alignment, downmixing or gain normalization.

Pass one aligned 48 kHz pair as CPU tensors shaped `[channels, samples]`. Keep the reference as decoded signed PCM16. The test can be PCM16 or float64 in the same PCM-count units. For a model output in signed PCM16 normalized units, −1 maps to −32,768 counts and the largest supported positive value is 32,767/32,768. A model that can emit +1 needs an explicit upstream range policy. Scaling in float64 preserves gradients through the estimate.

The example adds a disturbance to the first 1,024 left-channel samples. McGill scores this stereo fixture 57.233 even though the disturbance ends before the first retained frame, because the auditory filters retain its history. [Original waveform and score](experiments/first-slice/mcgill/README.md)

```pycon
>>> import torch
>>> import torch2fmodel as twof
>>> i = torch.arange(65_536)
>>> def pulse(period, amplitude):
...     return amplitude * (2 * ((i // period) % 2) - 1)
>>> reference = torch.stack([pulse(37, 6000), pulse(53, 4500)]).to(torch.int16)
>>> reference[:, :1504] = 0
>>> test = reference.to(torch.float64)
>>> test[0, :1024] = pulse(7, 22000)[:1024]
>>> estimate = (test / 32768).requires_grad_()  # stand-in for a normalized model output
>>> test_counts = estimate.to(torch.float64) * 32768
>>> result = twof.score(reference=reference, test=test_counts, sample_rate=48_000)
>>> round(result.clipped.item(), 3)
57.233
>>> result.raw.backward()
>>> bool(torch.isfinite(estimate.grad).all() and estimate.grad.abs().max() > 0)
True

```

`result.raw` is the calibrated score before clipping. Use `result.clipped` for the reported quality score on the 0–100 scale, where higher is better. A minimizing optimizer would use the negative raw score as its objective. Clipping gives zero gradient when the raw score is outside the reporting range. Whether optimizing the score improves listener-rated quality is a separate question. For evaluation alone, use `torch.no_grad()`. For the two underlying features, call `twof.features(reference=reference, test=test)` and read `.avg_mod_diff_1b` and `.adb_b`.

## Score equal-length clips together

Give each pair its own row in tensors shaped `[batch, channels, samples]`. Use
48 kHz, one or two channels, and the same device for both tensors. Reference
samples use signed int16 PCM counts. Test samples can also use float64 PCM counts
for waveform gradients.

```pycon
>>> import torch
>>> import torch2fmodel as twof
>>> device = "cuda" if torch.cuda.is_available() else "cpu"
>>> samples = torch.arange(32768, device=device, dtype=torch.float64)
>>> tones = torch.tensor([440., 660.], device=device, dtype=torch.float64)
>>> phase = 2 * torch.pi * tones[:, None] * samples / 48000
>>> reference = (12000 * phase.sin()).round().to(torch.int16)[:, None, :]
>>> test = (0.7 * reference.double()).requires_grad_()
>>> result = twof.score_batch(reference=reference, test=test, chunk_frames=8)
>>> [round(value, 3) for value in result.clipped.tolist()]
[58.28, 57.324]
>>> result.raw.sum().backward()
>>> test.grad.shape == test.shape and bool(torch.isfinite(test.grad).all() and test.grad.abs().max() > 0)
True

```

For mixed durations, group pairs by their original sample count. Padding every clip to a common length changes the input seen by the historical end-of-file rule. The current batch API takes one shared length.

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
4.75 × 10⁻²⁰ or less. [A100 gradient measurements](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715480172)

**Batch throughput.** Each measurement scored eight stereo pairs of 65,536 samples (1.37 seconds) using 16-frame chunks. The serial runs make eight calls to `score_batch` at batch size one. The batched runs make one call at batch size eight. Values are median clips per second over three warmed runs. The A100 comparison used on-device inputs, synchronized timing and the same CPU frame planner in both paths. Forward plus backward differentiates the sum of the raw scores.

| Device | Forward, eight individual calls | Forward, one batch | Forward + backward, eight individual calls | Forward + backward, one batch |
| --- | ---: | ---: | ---: | ---: |
| Blacksmith 4-vCPU runner, one thread | 28.1 | 26.6 | 8.6 | 6.4 |
| NVIDIA A100 40 GB | 23.3 | 176.8 | 10.0 | 79.5 |

At this clip and chunk size, batching increased A100 throughput and reduced single-thread CPU throughput. The A100 batch used 198 MiB of peak PyTorch allocations for forward and 824 MiB with backward. The separate host-to-device input transfer took 2.3 ms. [CPU benchmark and chunk-size sweep](https://github.com/turian-2027/2f-model/actions/runs/49408780755) · [A100 timings, memory and environment](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715522929)

## Development and verification

On CI or a warm devbox use uv 0.13.8 with `uv sync --locked` and
`uv run --locked python -m unittest discover -s tests -v`. The root lock
pins the internal Python dependencies for Linux x86-64 CPU and Apple Silicon.
The reference job uses Python 3.12.12 and Torch 2.13.0+cpu. Package
requirements allow compatible Torch installations, including CUDA builds.
The independent research reproductions retain their own toolchain pins.
The [verification guide](docs/verification.md) describes the installed-wheel
checks and the scope of the historical evidence.

## Implementation status

Audited December 14, 2026 at [`011d694`](https://github.com/turian-2027/2f-model/commit/011d6946faba4520dfb367a0f41eca68baa4a6c9). The McGill rows target historical replication at 48 kHz. The publication row targets a separately frozen interpretation of complete five-sample windows. Each evidence link identifies the revision or job that established the result. [Finish lines and warning signs](research/next-port-and-fuzzing.md#finish-lines-and-warning-signs) · [Roadmap for a trustworthy native PyTorch 2f-model](https://github.com/turian-2027/2f-model/issues/74)

| Stage and profile | What the evidence establishes | Remaining gap |
| --- | --- | --- |
| PCM16 bounds, publication reading | Lean refines the extracted Rust five-sample gate and lower-bound scan on aligned channels. The upper theorem covers the inclusive endpoint or absence given correctly reversed slices. A regenerated remap fault returned [5, 6] on two inputs whose correct ends are [4, 5]. [Endpoints](https://github.com/turian-2027/2f-model/pull/57#issuecomment-7697768456) · [Remap control](https://github.com/turian-2027/2f-model/pull/87#issuecomment-7699244552) | WAV decoding and the native caller's buffer reversal sit outside the upper theorem. |
| [Frame selection](torch2fmodel/frames.py), McGill | Torch matched Octave's ordered frame indices on 12 probes, 32 structured cases and six SASSEC pairs (2,748 retained indices). Delaying one channel's onset by one sample on a block boundary moved the native start 2,043 samples earlier. [Six pairs](https://github.com/turian-2027/2f-model/pull/50#issuecomment-7696816592) · [Structured cases](https://github.com/turian-2027/2f-model/pull/49#issuecomment-7696942109) · [Block-boundary witness](https://github.com/turian-2027/2f-model/pull/80#issuecomment-7699011643) | Torch agreement here is empirical. |
| [Waveform read schedule](torch2fmodel/read_plan.py), McGill | On six pairs Torch matched the 2,766 ordered paired read addresses and 2,748 retained frames. A synthetic preroll case exercised 64 reads, 63 stored frames and 40 modulation-eligible frames. [Read and clock controls](https://github.com/turian-2027/2f-model/pull/101#issuecomment-7699792155) · [Merged six-pair run](https://github.com/turian-2027/2f-model/actions/runs/49292543763/job/151663440395) | Window contents were checked against decoded PCM at the observed addresses. Octave’s in-memory sample buffers were not captured. |
| Rust forward scan, McGill | Lean proves the extracted Rust stereo selector implements the historical block rule for every pair of equal-length decoded PCM16 channels with at least five samples, including partial final blocks. Its onset can lag the earliest qualifying window by at most 2,043 samples when activity exists. [Merged proof and regenerated mutant](https://github.com/turian-2027/2f-model/pull/108#issuecomment-7700471562) | The proof assumes the pinned extraction and primitive models. The Torch selector and reverse search have separate evidence. |
| [Spectral power](torch2fmodel/power.py) and [band grouping](torch2fmodel/excitation.py), McGill | All four available raw spectra met the FFT budgets. All 111,725 floored unit-basis outputs matched Octave exactly, including the band overlaps. [Merged spectral checks](https://github.com/turian-2027/2f-model/pull/84#issuecomment-7699015944) | The basis check isolates one input bin at a time. General floating-point accumulation and FFT error bounds remain open. |
| [Frequency spreading](torch2fmodel/excitation.py) and [temporal state](torch2fmodel/temporal.py), McGill | Torch reproduced 436 excitation values on two frames from the left reference and test channels. On one fixed-branch probe, the derivative from earlier test PCM to the next emitted band-63 value matched centered differences. Detaching the carried state zeroed the later derivative. [Excitation replay](https://github.com/turian-2027/2f-model/pull/59#issuecomment-7697540329) · [Composed gradient](https://github.com/turian-2027/2f-model/pull/81#issuecomment-7698959742) | This derivative used supplied frame starts and temporal coefficients. The public waveform derivative agreed with centered differences along one direction at two branch-stable step sizes. Crossing a detection truncation boundary changed the measured slope. [Waveform gradient](https://github.com/turian-2027/2f-model/issues/93#issuecomment-7699932378) |
| [Feature reduction](torch2fmodel/reducers.py), McGill | Native Torch produces AvgModDiff1B and ADBB from supplied ordered observations. It reproduced six reducer fixtures and two exceptional outcomes. On McGill observations for the six pairs, both MOVs matched in every historical, earlier-start and complete-frame-only run (36 values). [Fixtures](https://github.com/turian-2027/2f-model/pull/86#issuecomment-7698990523) · [Six-pair replay](https://github.com/turian-2027/2f-model/pull/88#issuecomment-7699590201) | The waveform driver now generates these values. Intermediate comparisons cover selected traces. [Modulation history](https://github.com/turian-2027/2f-model/pull/110#issuecomment-7699968621) · [Detection branches](https://github.com/turian-2027/2f-model/pull/109#issuecomment-7700245770) |
| [Feature-to-score calibration](torch2fmodel/score.py), AudioLabs | From six archived McGill feature pairs and 182 archived Rust feature pairs, Torch reproduced the published rounded scores. A centered difference checked a local feature-space derivative. [Score replay](https://github.com/turian-2027/2f-model/actions/runs/49215899305/job/151406153596) | Waveform parity is measured on the SASSEC corpus below. Training utility and listener agreement on new material remain open. |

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

## License

Original project code is licensed under [Apache-2.0](LICENSE). Third-party materials, including vendored code used for port verification and the McGill band table, retain their upstream terms.
