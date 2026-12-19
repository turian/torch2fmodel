# Direction and liveness of waveform gradients

Does the gradient of the 2f score point toward the reference, and where is it exactly zero? [probe.py](probe.py) answers this for seeded synthetic predictions. For `descent` and `deadzones`, the target is one second (48,000 samples) of white noise smoothed by an 8-tap mean, with a 4 Hz envelope and peak 0.25, on the PCM16 grid. We degrade that target by attenuation, gain, white noise, a 1 kHz tone, hard clipping and low-pass filtering. The probe has three sections.

- `descent`: for each degradation, the autograd derivative along (target − prediction) next to the secants over 1%, 10% and 50% of the way to the target for the raw score, and the autograd derivative next to only the 1% secant for ADBB alone.
- `deadzones`: raw and clipped scores, how many entries of the clipped score's gradient are nonzero, and the raw-gradient norm.
- `soak`: 100 Adam steps of ascent on the raw score from −1 or −6 dB on a 32,768-sample target, recording the raw score, the SNR to the target and the level. The `noise` target is the smoothed noise at 32,768 samples. The `tone` target is an equal-amplitude mix of 1 kHz and 2,210 Hz sine waves on the PCM16 grid.

`--straight-through` replaces `torch.trunc` with `x + (trunc(x) − x).detach()` for the whole run. Forward values stay unchanged. We use this intervention only to attribute effects and do not propose it as a default.

## Run

From the repository root, one section at a time. Each takes under 30 seconds on one CPU thread.

```sh
uv run --locked python experiments/gradient-direction/probe.py descent [seed]
uv run --locked python experiments/gradient-direction/probe.py deadzones [seed]
uv run --locked python experiments/gradient-direction/probe.py soak noise|tone atten1|atten6 [--straight-through]
```

## Results and their scope

The tables in the [comment on #333](https://github.com/turian/torch2fmodel/issues/333#issuecomment-7781657580) come from this probe at `c9002cf`. They were measured only on macOS arm64 with Python 3.12.12 and Torch 2.13.0, in two runs. No workflow runs the probe. The minimal witnesses are pinned in [tests/test_gradient_direction.py](../../tests/test_gradient_direction.py), which CI runs on Linux x86-64. The tables cover synthetic signals only. They establish nothing about audibility or training outcomes.
