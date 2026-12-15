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

We reproduced **182 of 182 published SASSEC scores** on CPU and checked both
unrounded features against McGill PQevalAudio Basic v1r0 under GNU Octave.
Those pairs share 14 references. We also checked 2,748 retained frames on
six of the pairs. These are development measurements. A new wheel needs its
own [release record](docs/release.md).

| Tested configuration | Forward scoring | Backpropagation |
| --- | --- | --- |
| [Linux CPU, Python 3.12.12, Torch 2.13.0+cpu](https://github.com/turian/torch2fmodel/actions/runs/49514544334/job/152437852527) | All 182 pairs individually and in batches | [Fixed-branch and cross-chunk checks passed](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731137501). Samplewise gradients differ near ties. |
| [Linux CPU, Python 3.13.18, Torch 2.13.0 and 2.14.1](https://github.com/turian/torch2fmodel/issues/144#issuecomment-7731227426) | Same scores across builds on two synthetic fixtures | Same-path gradients agreed within tolerance. Scalar and batch gradients differed near ties on both builds. |
| [A100-SXM4 40 GB, CUDA 12.6, Torch 2.13.0+cu126](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715522929) | Earlier batch run passed all 182 pairs | [Asymmetric input passed. The sustained input failed the full-vector comparison.](https://github.com/turian/torch2fmodel/issues/127#issuecomment-7715480172) |
| [Five mono WAV pairs and a stereo duplicate](https://github.com/turian/torch2fmodel/actions/runs/49513867640/job/152435313157) | Both CPU paths matched the original driver across 353 retained frames | Forward-only comparison |

At raw scores exactly 0 and 100, [Torch 2.13.0+cpu on Python 3.12.12](https://github.com/turian/torch2fmodel/actions/runs/49514982029/job/152439379262)
passed the raw derivative through clipping. [Torch 2.14.1+cpu on Python 3.13.18](https://github.com/turian/torch2fmodel/actions/runs/49514982029/job/152439379326)
returned zero. The forward scores agreed.

We report local derivatives. Numerical agreement alone cannot establish
listening quality, training utility or full PEAQ conformance. The Rust and
Lean proofs cover selected discrete algorithms. We test PyTorch empirically.

[Stage evidence](docs/stages.md) · [Verification methods](docs/verification.md) · [Performance profiles](docs/performance.md) · [ODAQ study](https://github.com/turian/verify2fmodel/issues/30)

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
