# torch2fmodel

Compare an audio estimate with an aligned reference using the **2f-model in native PyTorch**.
We implement the April 2020 AudioLabs calibration with the historical McGill Basic
auditory model. Higher scores indicate better quality on a 0–100 scale.
We compute two features and combine them with five fitted coefficients.
`TwoFModel` has no trainable parameters and needs no model download.

[Score WAV files](#score-two-wav-files) · [Batch on CPU or CUDA](#batch-on-cpu-or-cuda) · [Waveform gradients](#waveform-gradients) · [Verification](docs/verification.md)

## Score two WAV files

We are qualifying the first release. From the repository root, install
into a Python 3.11+ environment with a compatible PyTorch 2.13+ build.

```sh
uv pip install .
python examples/score_wav.py reference.wav estimate.wav
```

The [example](examples/score_wav.py) reads PCM16 WAV files and prints the
retained frame count, raw score and clipped score. Scoring needs neither
MATLAB nor Octave.

**A reported 100 can mean there was nothing to score.** A silent or very
short reference can retain zero frames even when the estimate contains
audible errors. Check `len(twof.mcgill_read_plan(reference).retained)` for
a single CPU reference.

## Score normalized model outputs

We follow the [TorchMetrics Audio call convention](https://lightning.ai/docs/torchmetrics/stable/audio/signal_distortion_ratio).
Pass predictions first and the fixed reference second. Both tensors contain
aligned 48 kHz float32 or float64 samples in [−1, 1] on the same CPU or CUDA device.

```pycon
>>> import torch
>>> from torch2fmodel import TwoFModel
>>> from torch2fmodel.functional import two_f_model
>>> target = torch.full((3, 8192), 0.125)  # three mono clips
>>> preds = target.clone()
>>> two_f_model(preds, target, fs=48000).shape
torch.Size([3])
>>> metric = TwoFModel().to(preds.device)
>>> metric(preds, target).item()  # mean of this batch
100.0
>>> metric.update(preds[:1], target[:1])
>>> metric.compute().item()  # mean over all four examples
100.0
>>> metric.reset()

```

Each leading index in `[..., time]` gets its own score. For joint stereo,
pass `channel_dim=-2` to the function or constructor. This turns `[B, 2, T]`
into `[B]` and `[2, T]` into a scalar. Without it, `[2, T]` means two mono clips.
The module uses ordinary PyTorch buffers and accumulates locally within each
process. We require only PyTorch. Use the functional scores for custom reductions.

We multiply by 32,768 in float64, round the target to nearest-even PCM16 and
cap both signals at 32,767 counts. We reject out-of-range or nonfinite input.
Predictions keep fractional counts and local gradients up to saturation.
The return value is clipped to 0–100. For raw scores use the PCM interface.

## Score PCM tensors

```python
import torch2fmodel as twof

result = twof.score(reference, estimate, sample_rate=48_000)
print(result.clipped.item())  # Reported quality
print(result.raw.item())      # Before clipping
```

| To score | Input shape at 48 kHz | Device | API |
| --- | --- | --- | --- |
| One aligned pair | `[channels, samples]` | CPU | `twof.score` or `twof.features` |
| Equal-length pairs | `[batch, channels, samples]` | CPU or CUDA | `twof.score_batch` or `twof.features_batch` |

- Use **48 kHz**, one or two channels, and identical shapes and alignment.
  We apply no resampling, alignment, gain normalization or downmixing.
- Pass the **reference first** as signed `torch.int16`. The estimate can
  be `torch.int16` or `torch.float64` in PCM counts from −32,768 to 32,767.
  We never infer units from amplitude.
- For normalized model output, use `estimate.to(torch.float64) * 32768`
  when −1 represents −32,768 counts. The upper limit is 32,767/32,768.
  Choose an explicit range policy if the model can produce +1.

Use `twof.features` or `twof.features_batch` to inspect `.avg_mod_diff_1b`
and `.adb_b`. Apply `twof.score_from_features` to those values in that order.
We support these five PCM and feature functions alongside the normalized API. Intermediate modules expose diagnostic operations that can evolve.

## Batch on CPU or CUDA

Group clips by their original sample count. Extra padding can change the
historical end-of-file decision. Each example gets its own frame schedule.
We plan reads on CPU and run float64 scoring on the input device.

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

`chunk_frames` defaults to 16. It limits the number of frames in each
spectral calculation. Backward can retain state across chunks.
[Measured throughput and memory](docs/performance.md)

## Waveform gradients

Autograd differentiates continuous test amplitudes along the selected branches.
Frame selection, truncation, maxima and absolute values introduce hard choices.
Clipping gives zero gradient outside the reporting range. We have not validated
these derivatives as a perceptual training objective.

This example adds a disturbance before the first retained frame. The filters
carry its effect into the scored interval.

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

## Implementation status

We reproduced **182 of 182** published SASSEC scores in the
[installed CPU wheel check](https://github.com/turian-2027/2f-model/actions/runs/49466930837/job/152277682264).
The 182 pairs share 14 references. We compared both unrounded features and
raw and clipped scores with the original McGill v1r0 source running under
GNU Octave. On six pairs we also checked **2,748 retained observations**.
A separate [A100 run](https://github.com/turian-2027/2f-model/issues/127#issuecomment-7715522929)
covered CUDA batches on that configuration.

These comparisons measure numerical replication. They do not establish
perceptual validity on new material, full PEAQ conformance or a formal proof
of PyTorch execution. The [verification guide](docs/verification.md) describes
each check and its limits.

### Evidence by computation stage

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

## Development and research

We use uv 0.13.10 and a checked-in lock for project Python. On CI or a warm
devbox, use `uv sync --locked` and `uv run --locked python -m unittest discover -s tests -v`.
The CPU reference job uses Python 3.12.12 and Torch 2.13.0+cpu. The internal
lock covers Linux x86-64 CPU and Apple Silicon. Independent research
reproductions have separate toolchain pins.

- [Independent Rust and Lean verification roadmap](https://github.com/turian/verify2fmodel/issues/1)
- [How the score works](docs/research.md)
- [Why implementations differ](research/implementation-comparison.md)
- [What the Rust and Lean proofs establish](formal-methods-trials.md)
- [What listener studies tell us](research/listening-evidence.md)
- [Research and verification index](docs/omnibus.md)

## Citation and license

We cite the [software](CITATION.cff) separately from the
[AudioLabs model and calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
For an exact revision, run `uv run --script scripts/citation.py --bibtex`
from the clean checkout used in the study.

<!-- citation:start -->
```bibtex
@software{turian_torch2fmodel,
  author = {Turian, Joseph},
  title = {{torch2fmodel}},
  version = {0.9.0},
  note = {Development snapshot},
  url = {https://github.com/turian/torch2fmodel}
}
```
<!-- citation:end -->

We license original project code under [Apache-2.0](LICENSE). We credit the
critical-band table and score calibration in the accompanying notices.
[Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md)
