# torch2fmodel

Compare an audio estimate with an aligned reference using the **2f-model in native PyTorch**.
We implement the April 2020 AudioLabs calibration with the historical McGill Basic
auditory model. Higher scores indicate better quality on a 0–100 scale.

[Score WAV files](#score-two-wav-files) · [Batch on CPU or CUDA](#batch-on-cpu-or-cuda) · [Waveform gradients](#waveform-gradients) · [Verification](docs/verification.md)

## Score two WAV files

We are qualifying version **0.9.0** privately. From the repository root, install
into a Python 3.10+ environment with a compatible PyTorch 2.13+ build.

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

## Score tensors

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
These three functions and the two scoring functions form the supported user
API. Intermediate modules expose diagnostic operations that can evolve.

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

## Development and research

We use uv 0.13.8 and a checked-in lock for project Python. On CI or a warm
devbox, use `uv sync --locked` and `uv run --locked python -m unittest discover -s tests -v`.
The CPU reference job uses Python 3.12.12 and Torch 2.13.0+cpu. The internal
lock covers Linux x86-64 CPU and Apple Silicon. Independent research
reproductions have separate toolchain pins.

- [Independent Rust and Lean verification roadmap](https://github.com/turian/verify2fmodel/issues/1)
- [How the score works](2f-model-research.md)
- [Why implementations differ](research/implementation-comparison.md)
- [What the Rust and Lean proofs establish](formal-methods-trials.md)
- [What listener studies tell us](research/listening-evidence.md)
- [Research and verification index](docs/omnibus.md)

## Citation and license

Cite the [software version](CITATION.cff) and the
[AudioLabs model and calibration](https://www.audiolabs-erlangen.de/resources/2019-WASPAA-SEBASS#NewModelParams).
We license original project code under [Apache-2.0](LICENSE). The historical
band table and vendored verification code retain their own terms.
[Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md)
