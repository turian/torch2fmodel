# McGill reference observations for wheel tests

We compare the installed scorer with observations from PQevalAudio Basic v1r0
under GNU Octave 8.4.0. The [manifest](inputs.sha256) pins the ten files that
supply the five synthetic traces, six real schedules and reducer inputs.
No recording or upstream driver is included here.

| Observation | Source | What we compare |
| --- | --- | --- |
| [Six SASSEC pairs](mcgill-frame-trace.json) | [Original-driver run at 43c5eec](https://github.com/turian/torch2fmodel/actions/runs/49475727321/job/152306697742) | We keep the six fields per anchor used by the frame replay, including 2,766 ordered reads, 2,748 retained frames and the warmup clock. |
| [Reducer inputs](../first-slice/results/sassec-reducer-inputs.tsv) and [three policies](../first-slice/results/sassec-reducer-arms.json) | [Original McGill experiment](../first-slice/mcgill/sassec-end.md) | We compare per-frame operands and the two features under historical, earlier-start and complete-only selection. |
| [Synthetic cases A–E](frozen-challenge/runs.json) | [Pristine and instrumented runs](https://github.com/turian/torch2fmodel/actions/runs/49479469572) | We retain 763 rows of binary64 words, coordinates, masks, features and scores. The receipt records source and input hashes. |

## Replay and regeneration

The [wheel workflow](../../.github/workflows/waveform-score.yml) verifies the
inventory and SHA-256 digests before replay. We reconstruct synthetic audio
from the [frozen recipes](../frozen-challenge/README.md) and check each real
WAV against the [input manifest](../six-pairs/inputs.json). Run the integrity
checks alone with `python3 -B experiments/mcgill-reference/test_check.py`.
[The trigger test](test_triggers.py) checks that changes to the files these
replays and the frame pilot read start their workflows.

The [reference workflow](../../.github/workflows/mcgill-trace.yml) runs both
original-driver experiments on reference changes or manual dispatch. We
compare the six ordered schedules field by field. The [EOF check](../first-slice/mcgill/eof.py)
compares both reducer files byte for byte. Each synthetic TSV must also match
byte for byte. We compare the full synthetic JSON after excluding only the
checkout revision, which changes with each run. A different Octave version
requires review.

A mismatch fails CI. To investigate, compare the fresh output directory with
the pinned files using `python3 experiments/mcgill-reference/check.py --compare "$DEVBOX_OUT_DIR"`.
For an intentional reference change, document the first difference, retain
the new generator and run provenance, update only the affected observations
and digests, and repeat both checks. We never generate expectations with
the candidate wheel.
