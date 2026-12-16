# Direction and liveness of waveform gradients

Does the gradient of the 2f score point toward the reference, and where is it exactly zero? [probe.py](probe.py) answers this for seeded synthetic predictions. Its target is one second of white noise smoothed by an 8-tap mean, with a 4 Hz envelope and peak 0.25, on the PCM16 grid. We degrade the target by attenuation, gain, white noise, a 1 kHz tone, hard clipping and low-pass filtering. The probe has three sections:

- `descent`: for each degradation, the autograd derivative along (target − prediction) next to the secant over 1%, 10% and 50% of the way to the target, overall and for ADBB alone.
- `deadzones`: raw and clipped scores, and how many entries of the clipped score's gradient are nonzero.
- `soak`: 100 Adam steps of ascent on the raw score from −1 or −6 dB, recording the raw score, the SNR to the target and the level.

`--straight-through` replaces `torch.trunc` with `x + (trunc(x) − x).detach()` for the whole run. Forward values stay unchanged. This is an intervention for attribution, not a proposed default.

## Run

From the repository root, one section at a time. Each takes under 30 seconds on one CPU thread.

```sh
uv run --locked python experiments/gradient-direction/probe.py descent [seed]
uv run --locked python experiments/gradient-direction/probe.py deadzones [seed]
uv run --locked python experiments/gradient-direction/probe.py soak noise|tone atten1|atten6 [--straight-through]
```

## Results and their scope

The tables in the [comment on #333](https://github.com/turian/torch2fmodel/issues/333#issuecomment-7781657580) come from this probe at `c9002cf`. They were measured only on macOS arm64 with Python 3.12.12 and Torch 2.13.0, in two runs. No workflow runs the probe. The minimal witnesses are pinned in [tests/test_gradient_direction.py](../../tests/test_gradient_direction.py), which CI runs on Linux x86-64. The tables cover synthetic signals only. They establish nothing about audibility or training outcomes.
