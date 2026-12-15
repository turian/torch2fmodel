# What did the installed wheel compute?

We run these probes with an isolated Python interpreter outside the checkout.
We install the wheel under test first. The probes stay out of both Python
archives. [verify2fmodel](https://github.com/turian/verify2fmodel/issues/110)
pins the probe revision separately from the wheel, supplies the inputs and
checks the observations against its own expectations.

- `observe.py` reads two stereo PCM16 streams, each 65,536 samples per
  channel, and reports the installed module, read plan, features and score.
- `observe_gate.py` reads five-sample windows or portable calibration and
  boundary recipes. It records the wheel and input hashes.
- `odaq.py` records batch and scalar calls, intermediate decisions and
  historical driver outputs. We use `test_observation.py` for the synthetic
  preflight, including observing calls during an interruption.

The [wheel workflow](../../.github/workflows/waveform-score.yml) exercises
the pipes with generated inputs. The verifier owns the comparison,
tolerances, changed inputs and verdicts. We keep private recordings and
per-pair observations on the authorized worker.
