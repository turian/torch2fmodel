# Changelog

## 0.9.0 (unreleased)

- Require Python 3.11 or newer so every supported interpreter can use a patched filelock.
- Use `torch2fmodel` for the distribution and Python import. Replace the
  development checkout’s `import twof` with `import torch2fmodel as twof`.
- Score aligned mono and stereo 48 kHz PCM-count waveforms in native PyTorch.
  Inspect both features and the raw and clipped scores. Evaluate equal-length
  batches on CPU or CUDA and differentiate continuous test amplitudes.
- Test the installed wheel against original McGill observations and published
  SASSEC scores. See [verification](docs/verification.md) for scope.
- Check gradients on fixed branches. At the exact clipping endpoints, the
  tested Torch 2.13 and 2.14 CPU builds select different derivatives. At
  modulation ties, scalar and batch gradients can differ even when scores agree.
- On the A100, the private wheel passed the five frozen score comparisons
  and failed exact agreement on intermediate detection branches.
  See the [measured differences](https://github.com/turian/torch2fmodel/issues/256#issuecomment-7732519366).
