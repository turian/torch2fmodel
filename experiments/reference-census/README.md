# Which frames do the 14 SASSEC references contribute?

Each of the 182 published reference/test pairs uses one of 14 reference waveforms. A reference takes the same path through the default historical boundary detector for every test file. We check all 14 waveforms once against the original McGill v1r0 driver and the public CPU PyTorch frame selector. A separately named reading uses complete file-origin frames and the enabled publication-overlap interpretation. [Preregistered predictions and controls](https://github.com/turian-2027/2f-model/issues/104#issuecomment-7699635725) · [Archived frozen publication reading](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/research/publications-only/PaperFramePolicy.lean)

## Measured results

All 14 historical Torch outputs reproduced the original inclusive bounds and ordered stored frame indices. Each of the 14 decoded references had 13 published pairings. The first and last stored indices from all six development pairs reproduced. The publication reading selected an earlier first sample for 11 references, by 1 to 453 samples, and gave the same upper endpoint for all 14. The largest shift was on `male_inst_sim_3.wav`, from sample 1140 under the publication reading to 1593 under McGill. Both lie in the same 1024-sample hop.

Seven original final reads requested 2048 samples and got 1790 physical samples plus 258 zeros. Seven contained 2048 physical samples. On the common complete-frame grid the ordered selections differed for 11 references. On the full native grid every historical selection differed from the complete-frame publication reading. For example, `wdrums_inst_sim_3.wav` agreed on both bounds and every complete frame. Its sole difference was the historical frame at index 467, which extends beyond EOF. The project can now fix these quantities independently of any end-to-end score. [Measured reference identities and coordinates](results.json) · [Original capture](https://github.com/turian-2027/2f-model/actions/runs/49292161950/job/151662112354)


| Reference under `orig/` | McGill sample bounds | Paper sample bounds | McGill frames | Paper complete frames | Last-read right padding | First common-grid difference, position (McGill/paper) |
|---|---:|---:|---:|---:|---:|---|
| female_inst_sim_1 | 60–440688 | 0–440688 | 0–429 | 0–430 | 0 | 430 (end/430) |
| female_inst_sim_2 | 8934–479985 | 8933–479985 | 8–467 | 7–466 | 258 | 0 (8/7) |
| female_inst_sim_3 | 6–479995 | 1–479995 | 0–467 | 0–466 | 258 | same |
| female_inst_sim_4 | 15786–477638 | 15475–477638 | 15–465 | 14–466 | 0 | 0 (15/14) |
| male_inst_sim_1 | 1806–479997 | 1804–479997 | 1–467 | 0–466 | 258 | 0 (1/0) |
| male_inst_sim_2 | 2470–420597 | 2470–420597 | 2–409 | 1–410 | 0 | 0 (2/1) |
| male_inst_sim_3 | 1593–468297 | 1140–468297 | 1–456 | 0–457 | 0 | 0 (1/0) |
| male_inst_sim_4 | 617–417455 | 506–417455 | 0–406 | 0–407 | 0 | 407 (end/407) |
| nodrums_inst_sim_1 | 1870–479997 | 1862–479997 | 1–467 | 0–466 | 258 | 0 (1/0) |
| nodrums_inst_sim_2 | 51414–479995 | 51413–479995 | 50–467 | 49–466 | 258 | 0 (50/49) |
| nodrums_inst_sim_3 | 94–479997 | 0–479997 | 0–467 | 0–466 | 258 | same |
| wdrums_inst_sim_1 | 3343–477693 | 3273–477693 | 3–465 | 2–466 | 0 | 0 (3/2) |
| wdrums_inst_sim_2 | 0–417475 | 0–417475 | 0–406 | 0–407 | 0 | 407 (end/407) |
| wdrums_inst_sim_3 | 0–479997 | 0–479997 | 0–467 | 0–466 | 258 | same |

All sample and frame indices are zero-based and inclusive. “End” in the comparison means the sequence is exhausted at that position.

## Method

The census hashes each 48 kHz stereo WAV and its decoded little-endian, interleaved signed PCM16 separately. The JSON records the published reference path, ZIP member, count of ordered pairs using it, and both hashes. McGill reads each reference as both input streams. A hook records the absolute index after each upstream precursor store and captures the last reference frame immediately after the actual read. We check its bytes against the corresponding PCM suffix and explicit zero padding, then discard the frame bytes. The driver returns before the two feature averages. This experiment measures framing.

The first historical versus Torch difference in either sample bounds or ordered frame indices fails the run. Benchmarks from the six development pairs independently check bounds, selected frames, file length and padding for five distinct references. Two inclusive endpoints encode each ordered frame list only after the code checks that it equals the full unit-stride range. The paper reading uses a separately implemented integer gate that finds the first and last complete five-sample windows with a channel magnitude sum above 200. It retains available complete frames overlapping that inclusive activity interval. The receipt flags the earliest differing rule and first differing frame on the common complete-frame grid, and reports historical frames requiring EOF padding separately. An absent bound and an empty selected list have separate fields.

## Reproduction

We run two independent checks against the [same receipt](results.json).

- The [wheel job](../../.github/workflows/waveform-score.yml) runs [the replay](replay_wheel.py) outside the checkout. We check the receipt digest, published pair counts, archive and WAV hashes, all 14 ordered schedules and the final PCM reads including any zero padding. Dropping the final frame from an expectation must fail the comparison.
- The [census workflow](../../.github/workflows/reference-census.yml) runs `python3 experiments/reference-census/census.py` with the original driver on changes to the reference inputs or instrumentation. It compares the new observations with the receipt. We retain source digests as provenance and compare the numerical observations independently of the checkout revision. Use `--capture` only to obtain a new measurement.

[Release qualification](../../.github/workflows/release-qualification.yml) runs both checks at the same revision.
