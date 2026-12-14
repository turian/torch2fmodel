# Expert feedback on the expanded literature and porting report

## What the panel concluded after the measurements

All three reviewers returned to the same evidence packet after the Rust mutation and restoration, the six start-frame interventions, the first four-implementation boundary run and the blinded English comparisons. The packet also gave them every first-round response, the generated Rust window and loop declarations and the requested frame-grid data. When the panel met, the later upstream MOV reduction measurements and the translator’s detailed read disclosure were still pending. The translator subsequently confirmed that it read the assigned declarations and its own drafts on a shared filesystem. [All three follow-up replies](https://github.com/turian-2027/2f-model/pull/33#issuecomment-7692503797) · [Completed experiment summaries](formal-methods-trials.md#follow-up-on-the-borrowed-scanner-and-frame-selection) · [Blinded comparison](research/publications-round-trip/README.md)

| Reviewer | Decision and reason | Proposed next check |
| --- | --- | --- |
| Opus 5.5 | Conditional go for onset and frame boundaries. The eight-run proof establishes a universal planar contract; the native tests also caught the mutant. The two exposed recordings do not support the synthetic score difference as a typical effect. | Prove that pairing the channels gives the same predicate as the frozen paper specification. Suggested a three-run cap. |
| Astra 6.3 | Conditional go for discrete decisions with an independent specification. A Lean-to-English match establishes scope only under its stated assumptions. The choice of ADB numerator illustrates an unresolved question of interpretation. | Compose the representation theorem with the checked public scanner on arbitrary aligned inputs. Duplicate one channel and use a right-only hit to challenge the mapping. |
| Neon High | Conditional go for length guards, indices, onsets and frame selection. The universal result adds coverage, but engineer-time savings were never measured. Prioritizes the observed differences across four implementations outside the discrete proof. | Bound the representation trial and record effort. Stop this Rust/Lean trial if the bridge requires changing the Rust or the frozen publication specification. |

**Tally.** Three of three favor investigating the channel representation and deferring Aeneas on the floating-point ear model. This advice concerns proving a *numerical implementation*. English and Lean specifications of published numerical equations remain useful for defining and checking individual contracts. The panel did not establish end-to-end conformance or listener validity.

**Correction to a proposed control.** Opus suggested swapping the two channels should break the representation proof. Swapping them preserves the either-channel onset predicate. Duplicating the left channel instead can erase a right-only hit. The swap is a positive symmetry check, and the duplication is a distinguishing negative control. [Existing symmetry theorem](experiments/first-slice/lean/PcmBounds.lean)

## Review of the merged Rust and PyTorch evidence

The three project panelists independently received the same brief on merged commit `4a2f463`, including the actual Rust gate and scan, Lean theorem statements, six-pair results and scope of the PyTorch gradient check. They used their subscription CLIs at high effort. The SHA-256 of the common brief was `cd8e8f3f1be6bf5b4f910df6fe6cddcdf1ef5d7796a4a7785053c53681baddca`. The CI receipts and exact trial definitions are in the [trial register](formal-methods-trials.md#results-from-the-rust-to-lean-trial).

| Reviewer | What earned another experiment | Where the reviewer would stop or redirect effort |
| --- | --- | --- |
| Opus 5.5 | Prove both branches of the generated body. Specify the frame by minimum among covering frames. If that is too large, isolate the one-channel reads. Challenge the frame formula separately. | Suggested ten remote proof attempts as a cap. Would keep an executable Lean oracle and Rust differential tests if indexing stalls. Wants the start-frame intervention measured on real recordings before assigning it practical importance. |
| Astra 6.3 | Prove successful checked loads at any complete cursor. Replace the fifth relative read with an absolute index in Rust to test that the proof constrains indexing. | Suggested one engineer-day. A rerunnable proof with measured maintenance effort would justify another kernel. Prioritizes independent waveform-to-spectrum forward and derivative checks if the proof stalls. |
| Neon High | Aim for the public scanner on arbitrary aligned slices, with a complete loop-body theorem as the intermediate result. A two-sample increment misses the first hit in the six-sample right- or left-only witness. | Most conservative on continued proof work after an unsuccessful PR cycle. Would switch to Rust properties and the next upstream Torch intermediate. Wants frame and raw-score deltas on the fixed recordings. |

**Tally.** Three of three favor a bounded borrowed-window trial. Opus and Neon prioritize testing the recording-level consequence of the frame rule. Astra prioritizes interrogating waveform gradients; the existing derivative is at a chosen stable branch with supplied band excitation. None reports a new defect in the original Rust or evidence of faster development. The proposed stop rules and competing audio priorities are reviewer judgments.

**Source checks prompted by the reviewers.** The standalone earliest-onset theorem in PR 22 specifies the sample. The Rust differential oracle independently enumerates covering frames, including planted starts at 1023, 1024, 2047 and 2048. Four samples of 41 stay below threshold, so the five-41 runs used in that suite first qualify where intended. Five consecutive samples of 201 starting at 1024 would already trigger an earlier window. A single 201 at 1028 distinguishes frame 0 from frame 1 at actual onset 1024. The six stored recording rows contain the historical raw scores and sample bounds. The paired retention-policy scores in that receipt belong to the separate synthetic case. [Independent oracle](experiments/first-slice/rust/tests/differential.rs) · [Archived trace](experiments/first-slice/results/mcgill-trace-49228900211.json) · [Onset theorem](experiments/first-slice/lean/PcmBounds.lean)


All three reviewers received the [same manuscript](https://github.com/turian/2f-model/blob/1d25bb7b53f217899919ecafd245ed5a6933c429/2f-model-research.md) independently. Each subsequently received all three replies and the same source and waveform checks. The follow-up replies below supersede tentative claims in the first round. Their answers are reproduced as received.

The [revised report and first experiment](2f-model-research.md#11-panel-review-of-the-expanded-report-and-follow-up-work) records the resulting changes and the six preselected cases.

### Claude Opus 5.5 xhigh

<details><summary>Full independent manuscript review</summary>

# Panel review: porting the 2f-model to PyTorch

## 1. Most consequential issue: the oracle is asserted, not established

The Recommendation says "Port the April 2020 AudioLabs calibration paired with McGill PQevalAudio Basic v1r0." The manuscript never quotes which McGill program, version or options AudioLabs used to produce `ReferenceNumbers.csv`. It also never gives the sample rate and bit depth of the SASSEC WAVs that were scored.

- **[judgment]** As far as I know, SASSEC 2007 was distributed at 16 kHz. If the SEBASS copies are not already at 48 kHz, an unstated resampler is part of the oracle.
- **[author-measured]** Seabass misses the CSV by up to 0.72143. That miss fits a port defect equally well as a configuration mismatch. Yet §9 picks that row as the first divergence to trace.

**Proposed wording:** "Target the April 2020 coefficients with a McGill PQevalAudio oracle. MATLAB v1r0 with default options is the *candidate* configuration. The supplement [does/does not] name the program and options, and the SASSEC files are [rate, bit depth]. Treat v1r0 as the oracle only after its unmodified run reproduces a preregistered set of interior CSV rows within ±0.0005."

## 2. Retain: numerical parity and listener validity as separate deliverables

- **§8 [author-measured]:** The CSV has only three-decimal scores. Seabass lands within the half-step on just 15 of 182 rows, and its AvgModDiff1B differs by up to 2.348. A matching score therefore cannot certify the features.
- **Literature guide, Kastner Tables 7.13–14 [published]:** SASSEC was the set the coefficients were fitted on (r = 0.89). PEASS-DB transferred at only r = 0.64. Agreement on SASSEC shows replication, not perceptual validation.

## 3. Next tasks, ranked

**1. Oracle receipt.** Run it on a build box and post the result to [issue 1](https://github.com/turian/2f-model/issues/1).

*Inputs:*
- the v1r0 archive `3ea1d0d6…`
- the runtime version and the diff of any compatibility shim
- SHA-256 hashes and headers of the SASSEC WAVs
- the full 10-second lsg1213 pair
- five interior rows chosen before running (including `Algo7/wdrums_inst_sim_3.wav`), plus one identity pair

*PASS only if all three hold:*
- The unmodified and instrumented runs print identical `%g` MOVs.
- Every preregistered row is within ±0.0005 of the CSV.
- The lsg1213 pair reproduces 65.2213 / 3.06878 at printed precision.

If the CSV rows fail with a shared sign or pattern, the oracle configuration is wrong, not the ports.

**2. Torch boundary, frame-membership and score-head parity.** Require exact integer matches on synthetic fixtures, plus mutation tests.

**3. ADB and modulation branches fed with recorded excitation.** Check exact masks, `fix` cells, and the `nd=0` and −0.5 branches.

## 4. What would change my position

**DeePAQ vs 2f for music.**
- **[published]** 2f leads on pooled separation. DeePAQ leads on USAC/ODAQ coding.
- I would rank DeePAQ ahead for separation only under these conditions: official weights with a verified hash, a mapping frozen on disjoint songs, and within-song Spearman beating 2f on GenSVS or the Bake-Off with a paired-bootstrap interval that excludes zero.

**Using the exact 2f gradient as a loss.**
- **[judgment]** Avoid it. Two problems are already measured: the score plateau up to m ≈ 31.97 and the jump at P = 0.5.
- A third problem follows if the code computes `qc = abs(fix(e))/s`. Then the in-branch ADB gradient flows only through `s`, a step size that depends on the test level. So the dominant 27.1 × ADB term would reward shifting levels rather than shrinking the dB error.
- I would change my view if a port that passes parity showed that small gradient steps improve exact 2f on held-out audio, and blinded listeners preferred the result over a multi-resolution STFT baseline.

**Lean.** Defer everything beyond the score-head theorem. I would revisit once a real-audio frame falls within its propagated error budget of 0.5 on two backends.

## REQUESTS FOR COORDINATOR
1. The verbatim AudioLabs supplement text: which program, version, options and resampling were used to produce the CSV.
2. The sample rate, bit depth and channel count of the SEBASS SASSEC WAVs as downloaded.
3. The McGill v1r0 lines that compute `qc`, `s` and `L`. Confirm `abs(fix(e))/s` and that `s` depends on the test level.
4. Where Seabass's MOV reference columns and lsg1213's 65.2213 / 3.06878 come from: which program and which options.

</details>

<details><summary>Follow-up after the source and WAV checks</summary>

**Correct or retract.** Drop the 16 kHz resampling concern: all 182 members are PCM16, 48 kHz, stereo. The supplement names MATLAB PQevalAudio Basic, so AFsp C is a comparator, not a second candidate oracle. v1r0 remains only a *candidate*, because no version, options or reader is given. Remove lsg1213's 65.2213/3.06878 as a PASS gate, since nothing records which program produced it. "Mostly warm-up" becomes an untested hypothesis. On gradients, q = abs(fix(error))/s means the gradient can flow only through s. s depends on L, and so on test level, or is the constant 1e30. That is a possible route, not observed level-shifting.

**Still standing.**
- Pinned runtime, source, reader and WAV hashes.
- Identical decoded samples across all evaluators, with float32 legacy-reader handling tested separately.
- Unmodified and instrumented runs print identical MOVs.
- The six preregistered rows fall within ±0.0005, with identity at 100.
- Numeric confirmation of the 14 anchor→anker_mix pairs.
- Parity comes before any gradient, DeePAQ or Lean work.

**Principal uncertainty.** Nobody knows yet whether a MATLAB PQevalAudio Basic configuration that can be lawfully run reproduces the CSV. None has run, so a miss cannot yet separate oracle configuration from a port defect.

</details>

### Astra 6.3 xhigh

<details><summary>Full independent manuscript review</summary>

## 1. Most consequential omission

The proposed first experiment lacks a sufficiently precise waveform contract. Section 9 says, “Start with the public Torch excerpt above,” but §8 identifies the original files as ten-second floating-point WAVs, while §1 reports that `EndS` appears unused and proposes validating the compatibility reader with PCM16 fixtures. Requesting a shorter endpoint could accidentally evaluate the entire recording. Converting the excerpt to PCM16 could introduce a different discrepancy.

**Replace that instruction with the following wording.**

> Create separate 33,792-sample WAVs from the original floating-point files, preserving the original sample representation. Record hashes and verify decoded samples and scaling across all three implementations before comparing features. Confirm the actual frame sequence independently of the requested endpoint. If McGill cannot read the original format, document that limitation and rerun all three implementations on identical, explicitly converted fixtures. Report that experiment separately from the original floating-point comparison.

This is an unresolved compatibility risk. The manuscript establishes neither failure yet.

## 2. Contribution worth retaining

Keep the distinction between numerical replication and perceptual validation. Two observations make it unusually persuasive.

- **Author measurement, §8.** The short-excerpt scores differ by 0.284751. From the reported rounded MOVs and published formula, approximately 0.026 points come from ADB and 0.259 from modulation. My calculation suggests prioritizing modulation membership and state on this fixture, despite ADB’s larger global sensitivity coefficient.
- **Published evidence, §10.** Kastner’s dissertation distinguishes coefficient fitting on SASSEC from feature selection across pooled SEBASS. The other four datasets therefore test coefficient transfer while retaining development overlap. This materially qualifies the apparent independence of historical separation benchmarks.

## 3. Ranked next tasks

1. **Establish a reproducible McGill trace.** Use the short excerpt and full ten-second pair, synthetic active identity and distortion pairs, and the SASSEC drums discrepancy with published score 63.714. Pin runtime, source, reader and waveform hashes. Require identical decoded samples across evaluators, identical printed outputs between untouched and instrumented McGill, reproducible binary64 MOVs across repeated instrumented runs, and exact agreement on repeated frame indices and masks. Require identity 100 and drums within 0.0005 of publication for the external cross-check. Record any failure separately before claiming the published pairing reproduced.
2. **Localize both existing ports’ first divergence.** Compare bounds, warm-up, excitation histories, modulation weights and detection decisions. Replay recorded intermediate inputs to distinguish upstream errors from reducer errors.
3. **Implement eager CPU float64 Torch.** Advance through independently tested stages, then evaluate all 182 anchors. Defer optimization, additional backends and gradient modifications.

## 4. What would change my position

I would favor DeePAQ for music coding provisionally. Jiang’s published USAC2 music Spearman advantage, 0.774 versus 0.458, warrants testing. I would adopt it after a checkpoint-verified, independently calibrated comparison with a positive paired song-bootstrap confidence interval for within-song ranking improvement, including separate stereo and high-band results.

For training, I would require controlled improvement over multi-resolution STFT under blinded listening. The author’s successful PAQM backward establishes computational feasibility alone. I would prioritize Lean once a recorded branch disagreement admits a useful, independently justified interval certificate.

## REQUESTS FOR COORDINATOR

- Fetch the original WAV format metadata and McGill reader compatibility results for those files.
- Fetch the AudioLabs reference execution settings, if available, including preprocessing, runtime and boundary options.

</details>

<details><summary>Follow-up after the source and WAV checks</summary>

**Corrections.** I retract the resampling concern. All 182 released SASSEC files are 48 kHz stereo PCM16. AudioLabs identifies Kabal’s MATLAB PQevalAudio Basic, but v1r0 defaults remain provisional. AFsp C is an independent comparator. I also withdraw the warm-up diagnosis and predicted optimizer behavior. Modulation explains approximately 0.258 points of the excerpt discrepancy, which prioritizes tracing that branch. The ADB formula establishes a possible local gradient through `s` only.

**Acceptance criteria retained.** Pin source, runtime, options, reader and waveform hashes. Verify decoded samples, scaling and actual frame sequences for both float32 lengths. Require identical printed MOVs before and after instrumentation, reproducible binary64 traces and masks, all five preselected interior scores within ±0.0005, and identity at 100. Treat upstream printed MOVs as secondary cross-checks.

**Principal uncertainty.** Can a legally runnable MATLAB configuration reproduce the published calibration? Even agreement across all 182 rows, after confirming the 14 directory mappings, would leave feature parity and perceptual validity independently unverified.

</details>

### Gemini 4 Neon High

<details><summary>Full independent manuscript review</summary>

**1. Most consequential overstatement and omission**
Recommendation ¶1–2 commits to *"McGill PQevalAudio Basic v1r0"* (MATLAB) and calls *"a three-way comparison with McGill on a specific case where the two ports disagree"* (the 0.704 s `lsg1213`/Seabass slice) *"the most informative first experiment."* By the author's measurements (§1, §8), no McGill binary has run yet, MATLAB-vs-AFsp C agreement is unmeasured, and `lsg1213` hardcodes zero warm-up and mono input. On a 32-frame slice with a 24-hop delay, that gap mostly reflects a known warm-up bug. Meanwhile, Seabass misses 167/182 published SASSEC scores beyond `±0.0005` (max `0.72143` on stereo `Algo7/wdrums_inst_sim_3.wav`), while AudioLabs's McGill build remains unverified.

*Proposed corrective wording (Recommendation ¶1–2):*
> "Provisionally target AudioLabs's April 2020 calibration with McGill PQevalAudio Basic, first verifying whether MATLAB v1r0 or AFsp C v9r0 matches all 182 SASSEC scores within `±0.0005`. Start with an oracle-versus-Seabass stage trace on `Algo7/wdrums_inst_sim_3.wav` plus synthetic boundary/threshold cases; compare `lsg1213` only after fixing warm-up or running full-length audio."

**2. Contribution worth retaining**
In my judgment, the manuscript's sharpest contribution is separating **numerical parity**, **listener validity**, and **training-loss utility** via direct audits:
- *Main manuscript (§8, author measurements):* `lsg1213` had a live `grad_fn` that crashed on `.backward()`, and an isolated probe showed a 1-ULP step past `P=0.5` drops the score from `100` to `83.5011`.
- *Literature guide (§10, published comparisons and author measurement):* Kastner's dissertation (Table 7.13) documents SEBASS selection overlap and SASSEC fitting (RMSE `8.00` vs. transfer `10.58–15.90`), while *PESQetarian*, Asonitis et al., GenSVS, and the author's finite-gradient test on GPL-3.0 `torchpaqm` ground training-loss choices.

**3. Ranked next three tasks (PyTorch fidelity first)**
1. **Verify oracle and emit trace receipt (Milestone 1).**
   *Inputs:* Pinned MATLAB v1r0 (`3ea1d0d6...`) and AFsp C v9r0 (`5e9c257e...`) in a clean build-box/CI runner (outside Git); 2 synthetic 48 kHz stereo pairs (identity; asymmetric onset, near-`P=0.5` frame); 5 SASSEC pairs including identity and `Algo7/wdrums_inst_sim_3.wav` vs. `ReferenceNumbers.csv` (`9aeeb2b5...`).
   *Falsifiable pass criteria:* Unmodified and instrumented runs agree identically; one oracle matches all selected SASSEC scores within `±0.0005` (else stop and diagnose); binary64 traces (`bounds`, `Es`, `Ehs`, `Pc`, `Q`, `nd`, `Qsum`, both MOVs) isolate Seabass's first frame/band divergence.
2. **Staged eager CPU float64 PyTorch port:** Clean-room code closed per stage on injected traces, then all 182 SASSEC anchors and stereo/polarity/boundary invariants.
3. **Autograd audit and downstream gate:** Check interior gradients and safe `where` masking post-parity before benchmarking learned metrics or surrogates.

**4. What would change my position**
- **DeePAQ vs. 2f for music** *(judgment: keep 2f for parity/separation; DeePAQ for coding)*: Verified checkpoints with frozen out-of-sample mappings beating 2f by paired song bootstrap on ODAQ-Collection spatial, >12 kHz, and Bake-Off/GenSVS sets.
- **2f gradient as loss** *(judgment: avoid exact-2f backprop)*: A smooth or STE surrogate beating MR-STFT/PAQM on both exact 2f and blinded listening without reward hacking.
- **Lean** *(judgment: defer; no TorchLean codegen)*: An observed cross-backend binary64 flip near `P=0.5`/`fix` needing an interval certificate, plus verified TorchLean float64 RFFT+recurrence emission.

REQUESTS FOR COORDINATOR
1. Which McGill build (MATLAB v1r0 vs. AFsp C v9r0) and build-box runtime (MATLAB/Octave) can legally run offline against `ReferenceNumbers.csv`?
2. Are SASSEC WAVs acquired, and what training-loss or license constraints (e.g., GPL-3.0) apply to `turian/2f-model`?
3. Are official DeePAQ checkpoints obtainable from any mirror or author contact?

</details>

<details><summary>Follow-up after the source and WAV checks</summary>

**Corrections and retractions:** I retract blaming warm-up for the excerpt gap; no trace proves it, and rounded MOVs put ~0.258 points in modulation versus ~0.026 in ADB. I drop SASSEC resampling concerns because all 182 WAVs are 48 kHz stereo PCM16. AFsp C is a comparator, not a candidate AudioLabs oracle (the supplement names MATLAB PQevalAudio Basic), and `lsg1213`'s reference values become a cross-check lacking an options receipt. `PQmovPD.m` confirms only a local `test_dB` gradient route via `s`, not optimizer behavior; unverified weights keep DeePAQ deferred.

**Standing first acceptance criteria:** On a build host with pinned archive, runtime, shim diff, and WAV hashes: unmodified and instrumented MATLAB runs match at `%g` with repeatable binary64 traces, verified samples, 32768 scaling, and frame sequences; all six preregistered SASSEC cases match the CSV within `±0.0005`, followed by confirming the 14 `anchor`/`anker_mix` pairs.

**Principal remaining uncertainty:** Whether an authorized MATLAB or Octave runtime executing unversioned PQevalAudio Basic reproduces the AudioLabs CSV within `±0.0005`, alongside unresolved runtime, CC BY-NC-SA, and project licensing scope.

</details>

## TorchLean and the current plan

Each reviewer received the full [current-at-review manuscript](https://github.com/turian/2f-model/blob/dc8ad7a8a7959b260fe286c35d1b11a68822b907/2f-model-research.md) and the same upstream evidence. The follow-up supplied the emitter dispatch, CI status, McGill signature and devbox receipts alongside the three independent replies. These are reviewer replies. Their proposals, suggested runtimes and time limits are judgments. The [report](2f-model-research.md#12-torchlean-maturity-and-the-next-smoke-test) records what was independently checked.

### Claude Opus 5.5 xhigh on TorchLean

<details><summary>Independent review</summary>

**1. Maturity by layer**

- **Project (observed).** It is active and MIT-licensed, with six tags in seven months. The StableHLO importer at HEAD is four days old and in no tag. The Python package is 0.1.0. Pin a SHA.
- **Toolchain (documented).** Lean, Mathlib and FloatLib are pinned, so builds are reproducible in principle. No devbox manifest declares Lean, and it has not been built.
- **Operators (documented).** rfft, complex128 as paired binary64 with restricted readers, and trunc/fix/log10 are present. Coverage looks plausible for this scorer but is untested.
- **Importers (documented).** The ONNX fragment excludes DFT, Loop, Scan and bool/int data, so it cannot carry this scorer. The 15 StableHLO modules are upstream's own examples.
- **Assurance (documented).** Emitted PyTorch is checked by differential tests, with no theorem about native execution. Interop CI skips unless `TORCHLEAN_REQUIRE_INTEROP=1`, so a green run proves nothing about interop.

**Verdict:** a credible research library with immature interop. It should not be the canonical source.

**2. Smoke test: go, with conditions**

Run it after the McGill six-pair run finishes provisioning, and after a devbox manifest PR declares Lean/Lake and Python 3.12. Time-box it to one devbox day.

- **Case.** Export three float64 kernels separately:
  - K1: 2048-point rfft to power.
  - K2: a four-frame unrolled recurrence from a fixed starting state.
  - K3: the ADB tail, covering strict `>0.5`, `fix`, `nd=0`, `Qsum=0` and `log10`.
- **Positive control.** One upstream example through the same capture, import, execute and emit path, with the interop flag set.
- **Negative controls.** Mutants using `>=`, `floor`, or a float32 constant must be caught at `nextafter(0.5,±∞)`, at exactly 0.5, and at `edB=−2.5`.
- **Pass.** Emitted code stays float64 with 1,025 bins and exact masks, integers and branches. FFT bins fall within a tolerance set in advance against an independent high-precision DFT.
- **Stop.** Stop at the first unsupported, downcast or reformulated operation, at any need to patch TorchLean, or when the day runs out.
- **What to do with the result.**
  - Pass: keep K3 for a later interval certificate, but only after a measured branch ambiguity.
  - Fail: record it on issue 1, and limit Lean to the scalar score theorem.
  - Either way, the reference-first milestone is unchanged.

**3. This plan**

**Change:** §11 step 1 has no runtime contract and no branch for a miss ("Investigate any miss"; §1 says "Use MATLAB if available"). Suggested replacement text:

> "Run on turian/devbox with the runtime its manifest declares (Octave pinned; MATLAB only if the operator approves a license). On any interior miss beyond ±0.0005, change no options; run AFsp C v9r0 on identical decoded samples and record both. Advance only when one runtime passes all six."

**Retain:** the six pairs fixed before any run, with explicit handling of rounding ties.

**4. Shared implementation and ONNX**

My advice is unchanged: build Torch first, eager, on CPU in float64, and add adapters only when a second backend is scheduled. TorchLean's ONNX gaps say nothing about the ONNX format itself, but an ONNX Runtime float64 DFT still needs a measured run.

One cheap design choice: keep complex values only in the rfft-to-power step, so any later export carries real float64 alone.

**REQUESTS FOR COORDINATOR**

1. The TorchLean file showing torch.export capture of float64 `rfft`, boolean comparisons and unrolled loops, and whether any CI job sets the interop flag.
2. Which operations the "restricted downstream readers" of complex128 accept.
3. Why the McGill provisioning stopped, and which oracle runtime devbox can declare.
4. The Mathlib build and cache size on devbox.

</details>

<details><summary>After the source and devbox checks</summary>

**Timing.** No Lean build minutes or cache size have been measured, so B's 90 minutes and C's 3 hours are guesses. Cap TorchLean at one devbox day, starting after a manifest PR declares Lean/Lake. TorchLean stays off the critical path.

**Minimum smoke test.** Defer it until the oracle passes. Then run only the float64 score head and the ADB tail, with `TORCHLEAN_REQUIRE_INTEROP=1`. Drop rfft-through-emit, because `PyTorch.emit` has no rfft case; that refusal is source-based and expected.

Label results this way:
- **BLOCKED:** provisioning failed. The two earlier devbox runs are BLOCKED.
- **STOPPED:** an unsupported operation or a refusal.
- **SKIPPED:** a test without the interop flag. It counts as not run.
- **FAIL:** a mask, branch, dtype or value mismatch beyond a tolerance set in advance.

**Recommendation.** The reference-first milestone is unchanged: build Torch first and defer TorchLean.

**Disagreements I retain.**
- With A: AFsp C passing cannot advance the oracle gate.
- With C: the anchor pair stays outside the frozen six.

**First actionable test.** After a manifest PR declares a pinned Octave, run pair 1 through both the untouched McGill code and an instrumented copy. Pass means two things. The instrumented MOVs reprint identically under `%g`. The full-precision score matches the CSV within ±0.0005.

**Evidence that would change this:**
- Measured Lean/Mathlib build time on devbox.
- Whether the Lean interpreter executes rfft.
- The cause of the provisioning reset.

</details>

### Astra 6.3 xhigh on TorchLean

<details><summary>Independent review</summary>

## 1. TorchLean maturity

**OBSERVED upstream.** TorchLean is a promising, actively developed research framework. Six source releases, pinned Lean/Mathlib 4.36.0 and FloatLib dependencies, and configured build, lint and test workflows justify an engineering experiment. The December StableHLO importer postdates v1.5. The optional Python bridge remains at 0.1.0, and framework tests can silently skip missing dependencies.

**Documented capabilities.** ATen RFFT capture, paired binary64 complex components, truncation and `log10` make this scorer plausible. Restricted complex-value consumers remain a concern. The 15 recorded StableHLO examples establish specific interoperability successes. Graph capture, interpreter execution and PyTorch emission each need separate qualification. Differential testing of generated code leaves native execution equivalence unproved.

**UNMEASURED.** This scorer’s FFT, indexed boundaries, recurrence, masks and exported gradients remain unverified. I would classify TorchLean as research-ready and production readiness for 2f as unresolved.

## 2. Conditional go for a smoke test

Finish the interrupted six-pair McGill checkpoint first. Once `turian/devbox` has a declared Lean/Lake workload, allow **90 minutes including setup**, pinned to `41562cf`, with required interoperability tests enabled.

- **Positive control.** Capture, interpret and re-emit the float64 score head. Require `(10,1)` to reproduce approximately 83.501085689 and exercise both clipping limits.
- **Minimal substantive case.** Add one ADB accumulator update with incoming count and sum. Inject the binary64 predecessor, exact value and successor of 0.5, signed fractional dB differences, and zero disturbance. Exercise both exceptional finalization branches.
- **Negative control.** Mutate `>` to `>=` and require the equality fixture to fail. Replacing truncation with floor must fail on a negative fractional input.

Require exact masks, counts, truncations and dtypes, plus predeclared numerical tolerances against independent calculations and eager Torch. Reject skipped tests. Record provisioning failure as BLOCKED. Stop at the deadline, unsupported lowering or semantic mismatch.

Passing earns a subsequent real FFT-and-recurrence experiment after Torch parity. Failure parks TorchLean. Neither outcome changes the reference-first milestone.

## 3. Most important manuscript correction

**§9 and §11.1 need a more precise oracle acceptance rule.** McGill prints `%g` MOVs. Near ADBB = 3, six-significant-digit printing alone introduces up to approximately 0.000136 score uncertainty. Capture full-precision returned MOVs externally if available. Otherwise distinguish printed-output agreement from the instrumented calculation used for the CSV gate.

Retain §11’s preregistered pairs and sample-verified physical crops.

## 4. Shared implementation and ONNX

Keep eager Torch first and narrow adapters when another consumer materializes. Explicitly distinguish ONNX’s DFT/Scan expressiveness from TorchLean’s current static importer exclusions. Direct ONNX deployment remains independently testable.

## REQUESTS FOR COORDINATOR

- Fetch McGill v1r0’s top-level return signature and MOV-printing statements.
- Obtain the declared devbox toolchain availability and six-pair execution results, including full-precision MOV provenance.

</details>

<details><summary>After the source and devbox checks</summary>

**Recommendation:** Keep milestone 1 reference-first, followed by eager CPU float64 Torch. Defer TorchLean, ONNX and additional backends.

**First actionable test:** Once devbox declares an authorized runtime, run frozen McGill pair 1 both untouched and instrumented. Require identical `%g` output, capture full-precision `MOVB` before printing, and compare the derived score against the three-decimal CSV using the preregistered rounding rule. Extend unchanged to all six pairs. Both provisioning attempts were BLOCKED before runtime discovery. No numerical result exists.

**TorchLean timing and minimum smoke:** Defer until McGill parity and declared Lean/Lake provisioning. Budget 90 minutes including setup, an unmeasured cap. At `41562cf`, directly exercise `PyTorch.emit` on valid float64 2048-point RFFT IR alongside a supported positive control with required interop enabled. Source inspection predicts refusal, which remains untested. Unsupported emission stops the experiment. Skips are inconclusive. Numerical failure requires executed outputs violating predefined tolerances.

**Remaining disagreements:** AFsp cannot replace McGill, Octave requires compatibility qualification, and an anchor belongs outside the frozen six. I would reconsider full TorchLean export only after demonstrated RFFT emission with 1,025 independently validated bins.

</details>

### Gemini 4 Neon High on TorchLean

<details><summary>Independent review</summary>

**1. TorchLean Maturity Verdict**
- **Lean/Mathlib core (early-stable research):** *Observed:* created May 11, MIT, releases `v1.0`–`v1.5` (no binaries), pinning Lean/Mathlib `4.36.0` and `FloatLib` (arXiv:2602.22631). Strength: active cadence and IEEE base. Limit: no theorem equates native execution to graph semantics.
- **Python frontend & importers (alpha):** *Observed:* `pyproject` `0.1.0` (Python ≥3.12); Dec 9 StableHLO importer covers 15 upstream examples; `_structure.py` pairs binary64 `rfft`/`complex128` with restricted downstream readers; `_pointwise.py` has `trunc`/`fix`/`log10`; `onnx.py` excludes `DFT`/`Loop`/`Scan`/bool/int; interop tests skip unless `TORCHLEAN_REQUIRE_INTEROP=1`. *Hypothesis:* 2048-point `rfft` power spectra, loops, and bool/int masks hit unsupported gaps.
- **Emission & devbox (unproven/unprovisioned):** *Documented:* `PyTorch.emit` relies on differential testing only; no evidence for this scorer's FFT, loops, masks, or gradients. *Observed:* `turian/devbox` manifests omit Lean/Lake; McGill's six-pair runtime is unverified.

**2. Devbox Smoke Test: Defer**
**Verdict: Defer** until McGill's six-pair gate passes on `turian/devbox` and a GitOps PR declares Lean/Lake in a devbox manifest. Effect on reference-first milestone: zero blocking delay; TorchLean stays off the critical path.
- **Minimal case:** Two probes with `TORCHLEAN_REQUIRE_INTEROP=1`: (i) binary64 head plus 2-frame ADB threshold/`fix`/`log10`; (ii) 2048-point `rfft` into a 2-step recurrence.
- **Controls:** *Positive:* interior `Pc`, `nd=0`, and `Qsum=0` matching eager Torch binary64. *Negative:* `Pc=0.5` vs next binary64 above `0.5`, mutated `fix`/sign, and an unsupported op failing loudly rather than skipping.
- **Pass/fail & stop rule:** 3-hour devbox cap after manifest lands. Pass requires capture, exact mask/truncation parity, and `PyTorch.emit` differential match without rewrites. Stop immediately on toolchain failure, `rfft` reader blocks, or missing loop/bool/int lowering.
- **Operator action:** *Pass:* scope proofs to the score bound or an observed branch flip. *Fail:* drop TorchLean capture/codegen; use plain Lean/`FloatLib` only if real branch disagreements occur.

**3. Plan Feedback (Besides TorchLean)**
- **Top change — Section 11 (Steps 1–2):** Step 1 omits a pinned devbox runtime/shim plan (MATLAB vs Octave `wavread`/`inline`) and any `Signals/anchor/` (`anker_mix`) pair; Step 2 prioritizes debugging unlicensed, mono-only `lsg1213/PEAQ_python` on float32 WAVs before our port. *Correction:* qualify the devbox oracle plus one `anker_mix` pair in Step 1, keep Seabass's `63.714` stereo pair as sole comparator, and proceed straight to Step 3 (clean-room staged CPU float64 Torch).
- **Retain:** Section 2's staged, injected-input CPU float64 parity plan—exact masks/truncation, unclipped raw scores, and stage budgets before precision, batching, or GPU.

**4. Shared Implementation & ONNX**
TorchLean's alpha Python layer, restricted `rfft` readers, and missing soundness theorems reinforce staying **Torch-first** with thin adapters later (JAX next). *Observed:* `torchlean/onnx.py` excludes `DFT`/`Loop`/`Scan`/bool/int, blocking ONNX-to-TorchLean bridging; ONNX remains inference-only and deferred until a non-Python consumer exists.

REQUESTS FOR COORDINATOR
1. Failure cause and target runtime (MATLAB vs Octave shim) for interrupted McGill `turian/devbox` provisioning.
2. Downstream ops permitted after `rfft` in `_structure.py`, and whether `PyTorch.emit` lowers float64 constants, loops, and bool/int masks.
3. Whether JAX/TF or a non-Python ONNX consumer is required for Milestone 1.

</details>

<details><summary>After the source and devbox checks</summary>

**Timing and plan:** Defer TorchLean until devbox provisioning works, `turian/devbox` declares Octave (with `wavread` shim) and Lean/Lake, and the six frozen McGill pairs pass. Keep Milestone 1 eager CPU float64 Torch-first; no ONNX, JAX, or TF consumer is required. Revise §11.1 to read full-precision `MOVB` via `PQavgMOVB` on saved `MOVC`, `Nchan`, and `Nwup` (or an instrumented copy), verifying untouched `%g` print parity before checking the AudioLabs CSV.

**Minimum smoke test:** Drop `rfft` emission (`IR.lean` lacks an `rfft` case: source-based expected refusal). Run a 90-minute devbox test (`41562cf`, `TORCHLEAN_REQUIRE_INTEROP=1`) on the real float64 ADB tail and score head: capture, interpret, and `PyTorch.emit`, with `0.5`, `nextafter`, `fix`, and mutant controls.

**Retained disagreements:** Reject Expert A promoting diagnostic AFsp C to oracle, Experts A and C probing `rfft` emission, and Expert C adding `anker_mix` inside frozen Step 1.

**First actionable test:** Fix devbox provisioning, declare Octave, and run untouched versus instrumented `PQevalAudio` on the six frozen pairs. Classify provisioning aborts, unhandled-op refusals, or skipped checks as `BLOCKED`, distinct from numerical `FAIL`.

REQUESTS FOR COORDINATOR
- Devbox provisioning root cause, MATLAB availability, and measured devbox Lean build time.

</details>

## Rust, Lean and the first PyTorch deliverable

Neon (agy, Gemini 4 Neon High), Claude Opus 5.5 and GPT-6.3 Astra were each requested at high effort through their subscription CLIs. They received the same 30,352-word research manuscript at commit `34812923f20a786602b5c59e66e116635856a611`, SHA-256 `48fd9c76c1f4443480bfc1d4a709f2f8de0d677b38b6fa42ef66347647fcf46a`. Neon reported that its initial input was truncated. All three received the same follow-up containing the complete text of sections 12–15, all three first-round replies, the trace and licensing answers, and the partial-block counterexample. All three returned a final response confirming receipt of the Anneal and Invariant DB material. The replies below are advice. The suggested proof and instrumentation remain unexecuted. [Reviewed manuscript](https://github.com/turian/2f-model/blob/34812923f20a786602b5c59e66e116635856a611/2f-model-research.md) · [Synthesis in the report](2f-model-research.md#16-what-the-three-experts-would-build-first)

The quoted “Expert A/B/C” follow-up labels denote Astra, Opus and Neon respectively. The 59.8% and 80.5% figures for all 87 paraphrases apply to the default retrieval path that includes clusters. The quoted raw 118.5309 value follows from two zero features and was observed on the identity in the six-pair set. The clipped score is what was checked on all 14 identities.

### Gemini 4 Neon on the first implementation

<details><summary>Final reply, high effort requested</summary>

**Receipt confirmed:** Received §§12–15, including **Google Anneal** (alpha scalar MIR-to-Lean verifier) and the **Invariant DB 48-paraphrase subset** (60.4%/85.4%/89.6% recall@1/3/5; card retrieval, not McGill truth).

### Ranked Plan (Private Research)

1. **Octave traces (empirical check):** On devbox, export `Es`, `Ehs`, `Pc`, `edB`, and starts from McGill-on-Octave for the six anchors, a degraded staggered-onset fixture, and all 182 SASSEC pairs (all-182 boundary agreement and staggered score impact remain unmeasured). Keep McGill-derived work internal (licensing unverified).
2. **First deliverable — eager CPU `float64` PyTorch scorer:** Ship `features()`, `score_from_features()`, and `score()` for 48 kHz mono/stereo audio, ported stage-by-stage against Octave (independent `audioeval-rs` comparator). Require exact bounds (frame 0 on staggered onset), masks, truncations, frozen MOV tolerances, unclipped raw identity (~118.5309), and 182/182 within 0.0005 in a devbox journey report.
3. **Theorem (formal assurance, core Lean 4):** On devbox Lean 4.36.0 without Mathlib, prove (zero `sorry`, axioms printed) that for equal-length `Int16` stereo arrays with widened 5-sample `|x|` sums `>200` and 2,048-sample blocks stepping by 2,044, once the first *complete* active block fixes start `s`, any equal-length suffix preserves `s`.
4. **Linkage (empirical check, not formal refinement):** Diff Lean `#eval` against PyTorch and Octave via Cedar-style fuzzing and mutations (`>`→`>=`, `trunc`→`floor`, Rust's frame-3 rule, partial-block appends, detached tensors). Reserve Aeneas or scalar Anneal only if shipping Rust; park TorchLean (no RFFT emitter, open AD-tape issue, unproven allocator).
5. **Gradients and portability (deferred):** Check exact-branch directional finite differences on unclipped inputs separately from smooth training surrogates. Defer Keras 3/adapters until 182/182 passes with a named JAX/TF consumer.

**Stopping condition:** Halt porting on any unlocalized stage mismatch after two devbox rounds; cap the Lean proof at three days; block gradients, optimization, and multi-backend work until 182/182 passes.

**Unique follow-up finding:** The hand-derived 8→9 sample partial-first-block counterexample (start 0→4) refutes unrestricted prefix stability (Expert B), requiring the *complete*-block hypothesis; logged `Pc` margins (Expert C) are empirical checks, not formal branch-stability assurance, absent a proved binary64 enclosure.

**Strongest dissent:** Core Lean proves one discrete rule (SASSEC impact unmeasured) while continuous FFT/excitation drift and PyTorch equivalence remain empirically checked; a patched Rust binding ships forward scores faster, albeit without native gradients.

</details>

### Claude Opus 5.5 on the first implementation

<details><summary>Final reply, high effort requested</summary>

**Receipt confirmed.** I received §§12–15 in full, including the Google Anneal discussion (alpha status, the pointer-free scalar profile, the five-scalar PCM16 experiment) and the Invariant DB benchmark. Its 60.4/85.4/89.6% recall at ranks 1, 3 and 5 applies only to the 48-paraphrase subset. On the full 87-fixture split the figures are 59.8/80.5%.

**Ranked plan**

1. **First deliverable: a McGill-on-Octave trace export.** For the six pairs plus synthetic fixtures, export the start index, frame membership, `Es`, `Ehs`, per-frame `Pc` and both unrounded MOVs. Fixtures:
   - the staggered onset
   - the coordinator's 8→9-sample partial block
   - `−32768`
   - window sums of 199, 200 and 201

   Also record McGill and Rust start indices for all 182 pairs. Both the minimum `Pc` margin and start-index agreement are currently unmeasured, and the Torch port's acceptance criteria depend on them. This is an empirical result.

2. **Eager CPU binary64 PyTorch port, stage by stage, boundary stage first.** Accept on:
   - exact start index (frame 0 on the staggered fixture)
   - exact masks and truncations
   - preregistered MOV tolerances
   - 182/182 pairs within 0.0005
   - identity raw score 118.5309

   Training is of interest, so test gradients separately with directional finite differences inside a fixed branch.

3. **Theorem in standalone Lean, core only, no Mathlib.** Over equal-length PCM16 arrays: *if the first active 2,048-sample block (2,044 advance, strict five-sample sum > 200) is complete within the input, appending any equal-length suffix preserves the start.* The Lean kernel checks it (formal). The hypothesis that the block is complete is necessary. The coordinator's hand example shows that without it the start moves from 0 to 4. Expert B's "any n" statement is false as written.

4. **Linkage.** Run the Lean spec with `#eval` against the Torch boundary function and McGill on generated inputs, Cedar-style. This is empirical. No formal link to Torch is claimed. Anneal's five-argument predicate check (one day) is optional.

5. **Parked:** TorchLean, which is at most one 15-minute allocator retry once devbox connectivity returns, and Keras, which has no named consumer.

**Stopping conditions**
- Stop and write up any stage divergence that is still unlocalized after two days.
- Time-box the theorem to three days.
- Stop the theorem if it holds only over block summaries.

**Unique to this follow-up**
- Expert C's linkage, which checks logged `Pc` margins against the theorem's hypotheses, does not yield a formal result. A measured `Pc` without a valid error enclosure proves nothing about branch stability, and a clipped identity hides drift.
- AFsp's two misses fall outside six-digit printing bounds.
- Licensing for reusing McGill-derived material is unverified, so keep the Lean spec private.

**Strongest dissent (Expert B).** No SASSEC pair is known to exercise the boundary corner, and continuous drift in excitation and modulation is the likelier risk. I accept the risk. The trace export in step 1 addresses it directly, which is why it comes first.

</details>

### GPT-6.3 Astra on the first implementation

<details><summary>Final reply, high effort requested</summary>

**Final recommendation:** Build an eager binary64 PyTorch scorer, retain Rust as an independent comparator, and use standalone Lean to formalize the first demonstrated algorithmic disagreement.

I received the complete discussion of Anneal and Invariant DB, including the 48-independent-paraphrase subset and the larger 87-fixture split.

### Ranked plan

1. **First deliverable — an executable reference journey.** Produce a private research package exposing `features`, `score_from_features`, and `score` for aligned 48 kHz waveforms. Re-run McGill under Octave to capture missing intermediate arrays, frame indices, detection probabilities and branch decisions. Include the six anchors and a staggered-onset pair with early degradation. Measure the boundary disagreement’s downstream score impact by replaying both starting positions.

2. **Implement the native Torch forward path.** Compare stages sequentially against those traces. Require exact discrete decisions, preregistered numerical tolerances, both unrounded MOVs and raw scores, and all 182 published scores within 0.0005 with exact identities. Preserve McGill behavior wherever Rust disagrees.

3. **Prove the boundary theorem in standalone Lean.** For equal-length PCM16 channels, if the earliest active 2,048-sample block is complete, appending arbitrary channel suffixes preserves the selected start. Define the 2,044-sample advance, five-sample widened magnitude sum, strict threshold and within-block channel maximum. Prove the executable scanner refines that definition.

   **Linkage:** Differentially test Lean, McGill and Torch through waveform inputs. Require rejection of whole-channel search and threshold-equality mutations. This establishes empirical implementation agreement. Formal assurance extends only to the kernel-checked Lean definitions and theorem.

4. **Validate training separately.** Check waveform directional derivatives on unclipped, branch-stable examples. Treat threshold crossings and surrogate objectives separately. Defer Keras until a named consumer exists. Reserve Aeneas for shipping Rust and Anneal for a scalar MIR experiment. Park TorchLean.

**Stopping condition:** Freeze expansion at the first unexplained structural mismatch. Time-box the initial Lean work to three engineering days.

**Strongest dissent:** Excitation and modulation drift could matter more to training than boundary correctness. Prioritize trace acquisition over extending the proof.

**Follow-up finding:** The eight-to-nine-sample counterexample invalidates unconditional prefix stability. Both starts nevertheless map to frame zero, demonstrating that even exact frame-index agreement can conceal a boundary defect. Retain sample-level assertions independently.

</details>

## Publications, McGill defects and process

Neon, Opus 5.5 and Astra 6.3 each received a new, identical research brief on the stereo and frame question, with high effort requested on their subscription CLIs. The second round added the actual 2001 boundary and channel clauses, results from PADP, the project’s open tooling question and anonymized first-round replies. The panel considered a publications-only reading independent of McGill. The text below records advice. In the source, a boundary check has an explicit applicability condition. The same-block 1504 case is a source-derived prediction. General conformance, perceptual superiority, and the historical AudioLabs runtime are unverified. References in the replies to a changed ODG should be understood as a request to measure **the 2f MOVs and raw/clipped 2f output** for this project; PEAQ ODG is a separate output. The five devbox controller receipts are [available here](experiments/torchlean/results/allocator-retry.json). The applicability and availability of the full ITU conformance inputs here require separate verification. [Proposed process and test cases](2f-model-research.md#preliminary-plan-and-first-smoke-tests)

### Neon on formalizing publications and finding McGill defects

<details><summary>Initial stereo and frame assessment</summary>

**What “correct” means.** Separate three targets without crowning any a standard: (1) *empirical replication* of historical McGill PQevalAudio calibrated to AudioLabs’ 2020 2f weights (profile `2f-mcgill-v1r0`); (2) *normative conformance* to ITU-R BS.1387-1 clauses (distinct from Kabal’s 2003 explanatory report); (3) *perceptual validity* on listening tests (**observed**: no evidence yet favors alternate stereo rules).

**Four separate layers.**
- *Sample boundaries*: v1r0 scans reference-only 2048-sample blocks (hop 2044), taking per-block max of active channel starts (**observed**), vs global-earliest or global-max.
- *FFT-frame inclusion*: `floor(start/1024)` (**observed** code) vs earliest 2048/hop-1024 frame containing `start` (Kabal text).
- *Filter initialization*: pre-start frames update filter state while discarding precursors (**observed**).
- *True stereo MOV reduction*: downstream stereo aggregation, kept orthogonal to boundaries.

When report and code disagree, freeze exact code behavior in `2f-mcgill-v1r0`, log the divergence, and isolate report/ITU variants in separate named profiles—never silently “fix” McGill.

**First two PRs (devbox-only via `devbox run` + `make verify`).**
- *PR 1*: Cross-engine waveform-stage trace harness (McGill Octave/AFsp C, Rust, minimal PyTorch) running **proposed experiments**: positive smokes (SASSEC 182; L/R-swap invariance), negative smokes (≤200 silence rejection; ref/test swap non-symmetry), and discriminators—`L=0, R=1504, amp=400` (**hand prediction**: McGill `1500` vs global-any `0`), synced `1500` (`floor=1` vs frame `0`), 32768-sample staggered reproducer (**observed** Rust `4092/f3` vs McGill `0/f0`), and 8→9 partial-block append.
- *PR 2*: Eager native PyTorch `2f-mcgill-v1r0` matched to waveform-stage traces and SASSEC 182, plus raw-sample Lean 4 boundary proofs compiled on devbox.

**Formal spec, refutable theorem, proof boundary.** Define `mcgill_start(L,R)` on PCM16 sequences (not pre-summarized blocks), conditioning prefix stability on an earliest complete active block. Prove L/R-swap invariance; state **refutable theorem** `mcgill_start(L,R) = min(first(L), first(R))`, refuted by `(L=0, R=1504)` (**hand prediction**, unexecuted; **formal proof** unmeasured on devbox). Proof stops at discrete index/frame arithmetic; float FFTs, filter numerics, WAV I/O, Torch parity, and perceptual validity require empirical tests.

**Adjudication, versioning, critique.** Adjudicate McGill defects by thresholds: source contradiction or explicit BS.1387-1 violation, ≥2 independent implementations agreeing, plus measurable 2f deltas and significant held-out listening gains. Never mutate `2f-mcgill-v1r0`; publish any competing metric under a new versioned profile only after refitting 2f weights on unclipped multi-corpus listening data. *Critique*: Rust matching SASSEC 182 despite `4092` vs `0` shows SASSEC under-tests staggered boundaries, making “McGill bug” claims premature. Normative BS.1387-1 text, real-corpus deltas, or listening gains would change this verdict.

REQUESTS FOR COORDINATOR
1. Normative ITU-R BS.1387-1 boundary/framing clauses.
2. AudioLabs 2020 supplement’s exact McGill version/runtime.
3. Failure logs for the 5 blocked devbox dispatches.

</details>

<details><summary>Final process and tooling recommendation</summary>

**Spec format: English primary, Lean secondary.** Keep the normative spec in English (equations, BS.1387-1 citations, float tolerances) because prose captures intent, ambiguity, and calibration assumptions. Use standalone Lean 4 only for small discrete kernels. A Lean kernel proof covers only discrete invariants inside the formal model (window indexing, L/R symmetry, complete-block prefix stability, frame bounds)—never prose faithfulness, WAV I/O, float DSP, Torch/Rust parity, or perception.

When English is ambiguous, log: quoted clause (BS.1387-1 §5.2.4.4 vs Kabal §5.1), candidate readings, profile assignment (`2f-mcgill-v1r0` vs `bs1387-1`), and a discriminating vector.

**Ordered plan (roles, freeze/unblind, deliverables, stop criteria):**
1. **First—unblock devbox:** Fix the 5-preflight, 0-worker-second failure. Stop: `devbox run` passes a smoke check.
2. **Freeze blind spec:** The publications-only agent (reads only BS.1387-1, Kabal, 2f papers; no code/notes) writes the English spec, ambiguity log, and adversarial vectors; **freeze** by commit hash before unblinding.
3. **Unblind & trace oracle:** A harness agent reads the frozen spec, McGill v1r0/Octave, and Rust on devbox, emitting stage traces, SASSEC 182, and ITU §7 checks. Stop: every split is reproduced and classified.
4. **Production Torch & Rust verification:** Build eager PyTorch `2f-mcgill-v1r0` stage-by-stage against traces, retaining Rust as independent verifier. Add optional backends or BS.1387-1 variants as separate versioned profiles only after Torch parity.
5. **Bounded Lean:** Add raw-sample boundary/framing proofs only after discrete rules stabilize on devbox; stop before floats.
6. **Challenge set:** Mono PADP (12 ODAQ items) cannot resolve stereo; add a stereo boundary challenge set to measure ODG deltas before any listening study or refit.

**Falsification & bugs:** Independent builds of the frozen spec plus adversarial tests (staggered channels, overlap edges, pre-roll) falsify spec clarity when compliant builds diverge. *Normative bug*: violates explicit BS.1387-1 text (§5.2.4.4 first-hit-any-channel contradicts McGill’s block-max and Rust’s global-max). *Replication bug*: breaks pinned v1r0. *Variation*: stays within clause silence (e.g., warmup).

**Differences & biggest miss:** Unlike Experts A–C (starting with traces/early Lean), this gates on devbox repair and pre-unblind freeze. Biggest miss: unknown AudioLabs 2020 runtime provenance and unmeasured real-world stereo listener sensitivity.

REQUESTS FOR COORDINATOR
1. Devbox preflight failure logs.
2. ITU §7 conformance vector availability.

</details>

### Opus 5.5 on formalizing publications and finding McGill defects

<details><summary>Initial stereo and frame assessment</summary>

**Panelist reply: what "correct" means, first PRs, smoke tests, defect adjudication**

**What "correct" can mean.** There are three separate targets, and none should be called "the standard":
- **(a) McGill v1r0 behaviour.** This is the calibration target, because the April 2020 2f parameters were fit against it.
- **(b) The normative BS.1387-1 text.**
- **(c) Perceptual validity.**

Only (a) is reproducible today. A "corrected" score is a different metric that needs a re-fit of the 2f parameters. Name the profile `2f-mcgill-v1r0` as a *replication* profile, pinned to a source hash and runtime. That pin is a hypothesis about the AudioLabs runtime, not a fact about it.

**Critique of the hypothesis.** OBSERVED: Rust matches all 182 scores but disagrees with McGill on boundaries. That shows Rust diverges from McGill, not that McGill is buggy. The 182 matches are weak evidence because of three-decimal rounding and clipping.

HAND PREDICTION: the 1504 case gives both McGill and Rust the value 1500, so it does not separate them. Add a case with right first active at 4600. McGill would stop in block 0 and give 0, Rust would give about 4596, and earliest-any-channel would give 0.

**PR1 (devbox).** Run McGill under Octave as a trace oracle that emits:
- start and end samples,
- frame indices,
- per-frame filter state,
- MOVs.

Add synthetic fixtures. Smoke cases:
- Amplitude 41 qualifies (sum 205 > 200); amplitude 40 does not (sum exactly 200).
- The 2044/2048 block-overlap edge.
- An all-silent file.
- A 4-sample file, where the partial window applies.
- L/R swap, which should give an equal start sample.

**PR2.** Eager PyTorch implementation of the boundary and frame stages only, differential-tested against the PR1 traces. MOVs come later.

**Formal definition and theorem.** Model the reference as per-channel hit offsets per block. Define `start = max{hit_c(b*)}`, where `b*` is the first block with any hit.

Refutable theorem: once the earliest *complete* active block exists, appending samples does not change `start`. The 8→9 sample case must fall outside the premise.

Proof stops at block summaries. It does not cover PCM decoding, the audioread fork, float FFT, or filters.

**Each stage handled separately:**
- **Sample boundaries:** the code's block-local max versus the report's first group.
- **FFT-frame inclusion.** HAND-DERIVED: sample 1500 lies in frames 0 and 1. Kabal's reading gives frame 0; `floor` gives frame 1. The end formula also looks like it may not pick the last frame that contains the end sample; trace it.
- **Filter warm-up:** vary sub-threshold pre-roll content and check whether the MOVs move.
- **Stereo MOV reduction:** the per-channel averaging order. Do not assume mono equals L=R stereo.

**If the report and the code disagree:** the code defines the profile. Kabal's reading becomes a named variant, and the issue quotes both sources.

**Defect thresholds.** Call something a "defect" only when it contradicts quoted normative BS.1387-1 text. Agreement between McGill and AFsp does not count as independent because they share ancestry. Call it "score-relevant" only if it changes the 3-decimal ODG of at least one real item. Call it "perceptual" only with listener data.

**Before publishing a competing score:**
- a distinct name,
- a semver profile with source hashes,
- a re-fit of the 2f parameters,
- the SASSEC correlation delta reported with confidence intervals,
- MEASURED/UNMEASURED labels, tracked in GitHub issues.

**What would change my verdict:**
- the normative stereo-boundary clause,
- results on the ITU conformance items,
- AudioLabs' actual runtime,
- listener data on start-aligned items.

**REQUESTS FOR COORDINATOR**
1. BS.1387-1 normative text on data boundary and stereo.
2. Whether v1r0 excludes non-hitting channels from the block max.
3. The EndMin derivation for the end-frame formula.
4. The availability of ITU conformance vectors.

</details>

<details><summary>Final process and tooling recommendation</summary>

**Spec language: English is normative, Lean covers only the discrete layer.** Write an English spec with numbered clauses. The source texts (BS.1387-1 and Kabal) are English, and the float, FFT and filter stages are tested empirically, not proven. Lean formalizes only the integer layer: the Q window, block search, start/end selection and frame mapping, all over raw PCM16 sample lists rather than block summaries.

**Ordered plan:**

0. **Unblock devbox.**
   - Stop criterion: one job records nonzero worker seconds.
   - Until then, every result below is UNMEASURED.
1. **Blind spec, written by the publications-only agent.**
   - Inputs: BS.1387-1, Kabal, the 2f paper and the AudioLabs supplement. No code, no prior findings.
   - Deliverable: SPEC-blind plus an ambiguity register. Each entry records the quoted clause, the candidate readings, the chosen default with its reason, and one fixture that tells the readings apart.
   - Freeze it by commit before the agent sees anything else.
2. **McGill trace oracle, built by a separate agent.**
   - Octave traces for the fixtures and for SASSEC.
   - Freeze these too.
3. **Unblind.**
   - Diff the blind spec against the traces.
   - Map each difference to a register entry. Code behaviour becomes `2f-mcgill-v1r0`; the text reading becomes `bs1387-1-text`.
   - Neither profile is declared the standard.
4. **Production eager Torch, once the boundary and frame stages match the traces exactly.**
   - Declare float tolerances before comparing the later stages.
5. **Rust, re-derived from the frozen spec only.**
   - It acts as a differential tester, not as an oracle.
6. **Lean.**
   - Prove L/R-swap invariance and prefix stability under the complete-active-block premise.
   - Refute "McGill start = earliest any-channel" with a concrete witness.
   - Kernel proof covers: the definitions satisfy the theorems.
   - Kernel proof does not cover: that the definitions match McGill, Torch or listeners. Only fixture differential tests bridge that gap.
7. **Other backends** only after all of the above.

**Bug versus variation:**

| Classification | Condition |
|---|---|
| Bug | An implementation disagrees with its own declared profile: any integer-stage difference, a float stage beyond its declared tolerance, or a violated proven invariant. |
| Variation | A difference between profiles that traces to a registered ambiguity. |
| Candidate McGill nonconformance | Contradicts a quoted normative clause. |
| Score-relevant | Changes the ODG of a real item. |

**Critique of other experts:**
- The 1504 case gives Rust and McGill the same start (both 1500). It only separates them from earliest-any (0). HAND PREDICTION.
- Under §5.2.4.4 ("stops on first ... in any corresponding channel"), earliest-any may *be* the normative reading. That makes 1504 a candidate McGill nonconformance with unknown score impact.
- Expert B's 4600 case does separate Rust (about 4596) from McGill (0).
- I disagree with Expert C on two points: putting Lean in PR2 is premature, and Lean should come after the spec freeze.

**PADP belongs only in a perceptual hold-out.** It is mono, has 9 and 8 listeners, and its rank results sit near ties. It is not evidence for either profile.

**Where I differ from the others:** devbox first and the blind-spec freeze before any harness PR.

**Biggest miss:** the blind agent and McGill read the same ambiguous English, so they can share a misreading. AudioLabs' actual runtime may also not be v1r0. Finally, filter warm-up and stereo MOV averaging, which likely dominate score effects, get no proofs.

**REQUESTS FOR COORDINATOR:** the controller preflight failure logs.

</details>

### Astra 6.3 on formalizing publications and finding McGill defects

<details><summary>Initial stereo and frame assessment</summary>

**Adopt `2f-mcgill` as a versioned replication profile.** Correctness has four distinct targets: historical score reproduction, executable McGill compatibility, conformity to a specified standard edition, and prediction of human judgments. Success on one establishes none of the others.

### First two PRs

1. **Reference harness and fixtures.** Pin source revisions, Octave adapters, PCM conversion, offsets and the April 2020 head. Export per-channel window hits, block decisions, retained frame indices, initialization history, channel-specific precursors, reduced MOVs and unclipped scores. Preserve Rust as an independent comparator. The 182 rounded matches are observed regression evidence with limited discriminatory power.
2. **Native eager PyTorch boundary and framing implementation.** Compare stage traces against the harness before porting downstream processing. Run every check exclusively on devbox.

Executable smoke fixtures, with hand-predicted outcomes pending execution:

- Five samples of 40 fail. Change one to 41 and expect a hit. Test-only activity must leave reference boundaries unchanged.
- Left active from zero and right from 1504 at amplitude 400 predicts McGill start 1500 versus earliest-channel start zero. Swap both signals’ channels and require equivalent decisions.
- Repeat the known staggered case, expecting McGill zero versus observed Rust 4092.
- Both channels starting qualification at 1500 predict retained frame 1 under McGill versus first containing frame 0. Exercise the trailing boundary independently.
- Compare warmed and cold filter traces using a pre-retention transient. Check asymmetric stereo MOV reduction separately against source equations and intermediate values.

### Formalize the disagreement

Define \(Q_c(i)=\sum_{j=0}^{4}|x_c[i+j]|>200\) on complete reference windows. McGill selects the maximum defined channel minimum in the earliest successful 2044-stride block. Specify partial tails and reverse anchoring separately. Encode retained indices using the supplied floor formulas, independently of initialization.

**Refutable theorem:** appending samples preserves the forward start once the earliest successful block is complete. Prove from waveform indexing through block selection in Lean. The existing summary-level candidate remains unchecked and establishes neither waveform equivalence nor perceptual validity.

### Adjudication and publication

[Kabal §5.1](https://www.mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf) supports a competing interpretation. Preserve reproduced discrepancies as fixtures. Require an applicable historical normative clause and reproducible counterexample before alleging nonconformance. Shared ancestry weakens corroboration. Independent implementations and historical runtime traces could change attribution.

Publish alternatives under separate experimental versions. Freeze the head for paired ablations, then recalibrate on disjoint listening data and require held-out improvement with uncertainty estimates before claiming perceptual superiority.

### REQUESTS FOR COORDINATOR

Fetch BS.1387-1 clauses covering boundaries, frame alignment, initialization and stereo MOV aggregation, plus any AudioLabs runtime provenance.

</details>

<details><summary>Final process and tooling recommendation</summary>

**Write the specification in English first. Use Lean to settle precise, consequential questions that survive independent review.** Maintain separate versioned specifications for McGill replication and the historical ITU interpretation.

### Ordered plan

1. **Freeze the blind reading first.** The publications-only agent writes a clause-indexed English specification, mathematical definitions, worked examples and an ambiguity register. Give it no implementation results. Independently, a source reader documents v1r0 behavior and a test designer commits adversarial fixtures with predicted outcomes. Freeze all three artifacts before exchanging them.

2. **Unblind and reconcile.** Record each disagreement with its citation, competing executable interpretations, smallest distinguishing waveform, expected intermediate values and unresolved assumptions. Separate sample detection, overlapping FFT-frame inclusion, filter initialization and stereo MOV reduction. Preserve ambiguity where the text permits multiple readings.

3. **PR1 — executable evidence.** Build the pinned Octave trace harness and fixture suite. Run exclusively on devbox. Include threshold equality, staggered onset, reverse boundaries, partial blocks, warmed versus cold filters, and asymmetric channels that distinguish default averaging from equations (79)–(80). Stop when discrepancies are reproducible and localized.

4. **PR2 — production eager PyTorch.** Implement the replication profile incrementally against frozen traces. Have an independent Rust author implement the publications-derived rules without reading Torch. Compare intermediate values before rounded scores. Add other backends only for demonstrated performance, portability or independent verification needs.

5. **Bounded standalone Lean experiment.** Prove forward-start prefix stability when the earliest successful block is complete, starting from PCM sequences. A kernel-checked proof establishes that proposition for its encoded definitions. It cannot certify transcription fidelity, runtime equivalence, floating-point behavior or listening quality. Existing proof status remains UNMEASURED. Stop if formalization produces no additional discrimination beyond executable tests.

### Verdict

Section 5.2.4.4 makes the predicted within-block maximum a credible McGill defect candidate. Reproduce the counterexample before declaring a clause violation. Section 7 conformance remains untested. Underspecified initialization choices remain implementation variations.

I differ from the consensus by freezing independent interpretations before implementation. The biggest remaining risk is shared misunderstanding of the publications. Reserve a blinded stereo challenge set for perceptual adjudication and independently validate any recalibrated competing profile. PADP’s mono results cannot resolve stereo behavior.

</details>

## Tool trials under the equal learning and porting objectives

Each seat received a fresh blind brief stating that learning Rust and Lean formal methods carries equal weight with the port. The follow-up shared all initial replies, documented compiler and input types, available measurements, the unknown devbox recovery time and a proposed split of 8 shared, 16 formal-methods and 16 Torch hours. All three subscriptions returned both replies at the high-effort setting requested. This round reviewed the proposed **experiments**, not a new implementation. The panel recommends trials; their recommendations do not constitute operator approval of a production tool or time budget. [Decision register](formal-methods-trials.md)

The current Rust scanner takes per-channel normalized samples, calls the start finder separately for each channel, and uses the whole-file maximum. The measured 4092 result is consistent with that path. A complete census of real onset patterns and partial active blocks across all 182 audio pairs is still pending. In the verbatim replies below, references to an “oracle” mean a comparator for its named profile. A blocked devbox does not license local kernel execution. A MIR receipt does not by itself verify the linked native binary. Earlier-stage experiment rows need the trace outputs named in the register before any full-score claim.

### Neon on the tool trials

<details><summary>Initial candidate matrix</summary>

### Preliminary Sequence & First 3 Experiments
Run **Stage 0 now (no workers needed)**: freeze the publications-only spec + ambiguity ledger (`replication` vs `publications` profiles) and lock the 5-mutation suite. Once devbox workers return, authorize three bounded experiments in parallel/sequence:
1. **Exp 1 (Lean 4/Lake oracle — Ped + Prod):** Compile the Lean PCM/block-summary specs, prove full-block prefix stability and the partial-block counterexample, and emit fixtures for `1504` (`1500` vs `0`) and later-channel (`4092` vs `0`).
2. **Exp 2 (Eager PyTorch + stage traces — Prod):** Implement eager `float64` PyTorch 2f (binary64 RFFT, ordered recurrence, strict masks, two input lengths, finite-diff + backward gradient controls) and diff stage traces against McGill/Rust under mutations.
3. **Exp 3 (Rust-to-Lean vs SMT bake-off — Ped):** Run **Charon+Aeneas**, **Verus**, and **Kani** on the identical Rust onset scanner (6 eng-h each, ex-setup).

---

### Common Benchmark & Anti-Gaming Protocol
Use a **two-tier onset benchmark** (BS.1387-1 Annex 2 §5.2.4.4: stereo PCM, 2048-block / 2044-hop, 5-sample `|x|` sum > 200):
- **Tier A (Scalar kernel):** 5-sample window sum, threshold, `i16::MIN` overflow safety. Exposes SMT/arithmetic ergonomics without penalizing pointer-free tools.
- **Tier B (Borrowed-slice stereo scanner):** Both `replication` (McGill max-channel-in-block) and `publications` (first-channel) profiles, proving full-block prefix stability, partial-block non-stability, and exact fixture divergence (`1504`, `4092`).

**Rules:** Zero `sorry`/`admit`/unchecked `unsafe` in Tier A/B; explicit assumption ledger (PCM scaling, binary64, trusted kernel/SMT). **Mandatory mutations** (each must fail proof or differential check): (1) hop `2044→2048`, (2) `>200→>=200`, (3) swap `max↔min` or drop a channel, (4) window `+5→+4`, (5) `i16::MIN` abs overflow. **Anti-false-pass:** Separate 2h devbox setup cap—toolchain failure = `BLOCKED`, never a method loss; skipping Tier B or verifying a hand-transcribed unlinked model caps at `PARTIAL`.

---

### Candidate Matrix (Caps = eng-h ex-setup; Ped = pedagogical, Prod = production)

| Candidate | Go / No-Go (Ped / Prod) | Smallest Matched Trial & Cap | Pass / Falsifier / Retain on Stop |
|---|---|---|---|
| **Pub-only freeze + ambiguity ledger** | **GO** (Ped+Prod) | Lock 2 profiles + 2 fixtures (2h, offline) | Pass: zero unlabelled McGill vs paper diffs. Falsifier: hidden divergence in trace. Retain: ledger + fixtures. |
| **McGill/Rust/Torch traces + mutations** | **GO** (Prod+Ped) | Stage dumps on 2 lengths + 5 mutations (6h) | Pass: parity within tolerance; all mutations caught. Falsifier: unlocated score drift. Retain: diff harness. |
| **Cedar VGD (pattern only)** | **GO** (Ped+Prod) | Co-evolve Lean spec + differential fuzzing (4h) | Pass: finds ≥1 spec/code mismatch cleanly. Falsifier: high harness overhead. Retain: fuzz drivers. |
| **Journey reports + LeanCov** | **COND** (Prod) | Wire after Exp 1–2 into `make verify` (3h) | Pass: reproducible coverage + ClickHouse receipt. Falsifier: flaky/unmaintained. Retain: verify script. |
| **Translation validation; Perceptual holdout** | **COND** (Prod) | Post-parity only: IR check (4h); holdout set (3h) | Pass: zero regression on unseen audio / lowered graph. Falsifier: overfit calibration. Retain: holdout set. |
| **C-GRiD (TLA+/TLC); Invariant DB mining** | **NO-GO** | None | Wrong domain (concurrency vs deterministic DSP) and insufficient codebase corpus. Retain: nothing. |
| **Core Lean 4 / Lake spec + theorem** | **GO** (Ped+Prod) | Tier A+B + prefix theorem on devbox (6h) | Pass: kernel-checked theorem + executable oracle matches fixtures. Falsifier: proof debt blocks iteration. Retain: spec + tests. |
| **Charon + Aeneas** | **GO** (Ped / No Prod) | Extract Tier A+B Rust scanner to Lean + prove (6h) | Pass: clean extraction + Tier B theorem without hand-edits. Falsifier: slice/loop translation blocks. Retain: Lean spec + notes. |
| **hax Lean** | **COND** (Ped) | Fallback only if Aeneas blocks on Tier B (4h) | Pass: extracts where Aeneas stalls. Falsifier: noisier Lean output than Aeneas. Retain: comparison log. |
| **Verus (SMT); Kani/CBMC (bounded)** | **GO** (Ped; Kani Prod if Rust) | Tier A+B specs (Verus 6h) + bounded harness (Kani 3h) | Pass: proves Tier A+B / catches all 5 mutations. Falsifier: quantifier timeouts (Verus) or state blowup (Kani). Retain: Rust specs/harnesses. |
| **Google Anneal alpha** | **COND** (Ped only) | Tier A scalar MIR + trust receipt only (3h) | Pass: clean scalar receipt. Falsifier: alpha breakage or zero insight over Verus. Retain: scalar MIR benchmark. |
| **Creusot/Why3; RefinedRust/Rocq; Dafny; Gobra/Perennial; Cedar DSL** | **NO-GO** | None | Creusot duplicates Verus/Aeneas with Why3 overhead; others leave Rust/Lean axis and dilute learning. |
| **FloatLib** | **COND** (Ped/Prod) | Later: 1 isolated binary64 rounding lemma (4h) | Pass: meaningful bound on one filter/RFFT step. Falsifier: proof effort >> empirical error check. Retain: lemma. |
| **SciLean; TorchLean; lean-mlir/tiny IR; lean-unique; lean-bincheck/AsmVerify** | **NO-GO** | None | TorchLean failed 2× on 2xlarge; SciLean/lean-unique immature; MLIR/binary proofs solve a non-bottleneck. |
| **Native eager PyTorch** | **GO** (Prod) | Full 2f binary64 port, 2 lengths, RFFT, recurrence, masks, gradcheck (12h) | Pass: matches McGill scores + passes finite-diff/mask grad checks. Falsifier: unacceptable speed or unfixable autograd instability. Retain: product code. |
| **Rust core (oracle vs shipped FFI)** | **GO oracle / NO-GO FFI** | Keep existing Rust as differential oracle; defer FFI (0h now) | Revisit FFI only if PyTorch ordered recurrence fails latency target. Retain: oracle binary. |
| **Thin adapters (Keras 3/manual) vs Ivy / ONNX / StableHLO** | **COND adapters / NO-GO others** | Defer until PyTorch parity | Ivy brittle on recurrences; ONNX/StableHLO struggle with dynamic lengths, `float64` RFFT, and autograd. |

---

### Rust-to-Lean Without Shipping Rust?
**Yes—run one capped (6h) Charon+Aeneas trial strictly for pedagogy**, even if PyTorch ships alone. Ownership-to-pure-functional extraction on a real borrowed-slice scanner teaches lessons standalone Lean cannot; isolate it completely from the product critical path.

### Awaiting Experiment, Top Risk & Strongest Dissent
- **Awaits experiment:** Score impact of `replication` vs `publications` onset divergence; PyTorch recurrence latency/gradient stability; Aeneas vs Verus learning-per-hour.
- **Most serious risk:** Formalizing the onset slice across three tools while devbox workers are stalled could crowd out end-to-end PyTorch waveform parity and score calibration.
- **Strongest dissent:** *Product-first dissent*—drop Exp 3 entirely (no Rust-to-Lean or Verus) and pair Lean 4 solely with PyTorch differential testing, since Rust won't ship. Reject *only* because Rust+Lean learning is an explicit co-equal goal; if priorities shift, cut Exp 3 first.

### REQUESTS FOR COORDINATOR
1. Expected ETA for devbox worker capacity returning (>0 worker-seconds) so setup caps can be scheduled.
2. Whether full-waveform reference fixtures + McGill intermediate stage dumps already exist for PyTorch binary64 parity and gradient checks.

</details>

<details><summary>Final priority and learning gate</summary>

**Allocation objections (8h shared, 16h FM, 16h Torch; setup separate):** Uncapped setup hides version-pin drag (Lean 4.36.0 vs verifier sets, Rust 2024, no devbox ETA)—cap setup at 4h/tool (else `BLOCKED`). Without Octave stage dumps, 8h shared must census 182 AudioLabs pairs for partial blocks and align reference columns before Torch spends 16h unanchored. Require differential equivalence between the owned PCM16 Rust function and `audioeval-rs` (`AsRef<[f32]>`, `f64`) to avoid proving an isolated toy.

**Most informative go/no-go:**
- **Shared:** Whether partial-block or profile onset differences shift published AudioLabs feature columns.
- **FM:** Kernel-checked Lean 4.36.0 `Std` spec plus one Aeneas slice refinement killing mutations and matching `audioeval-rs`.
- **Torch:** Eager `float64` parity on two lengths against AudioLabs columns and 6 McGill MOV pairs, passing finite-diff gradients.

**Priorities:** **Yes—learning justifies one capped Rust-to-Lean trial even if no Rust ships**, off Torch's critical path. Do offline shared work now; parallelize Lean+Aeneas and Torch once devbox returns. **Contingent:** hax (Aeneas fallback), Verus/Kani (SMT/bounded contrast), Anneal (Tier-A scalar MIR receipt only; v2 slices incomplete), FloatLib (post-parity), TorchLean (parked). **Negative results are useful** if separated from setup `BLOCKED`, bounding idiom and toolchain limits.

</details>

### Opus 5.5 on the tool trials

<details><summary>Initial candidate matrix</summary>

# Panel reply: tooling bake-off for the dual objective (formal-methods learning + faithful Torch port)

## Recommended first authorizations

1. **E1: Core Lean 4/Lake executable spec over raw PCM.** Cap: 12 eng-h.
   - Write both profiles as executable Lean: **Publications** (first qualifying 5-sample sum, any channel) and **McGill replication** (2048-sample blocks advancing by 2044, maximum channel start in the first active block).
   - Prove T1–T5 (below). Needs only Lean core and Lake, so no TorchLean.
   - It can start while workers are down, because the kernel check is light.
2. **E2: Rust-to-Lean via Charon+Aeneas on the actual Rust scanner, with hax as a matched sibling.** Caps: Aeneas 16 eng-h, hax 8 eng-h.
   - Prove the extracted function refines E1's McGill profile.
   - **Do this even if no Rust ships.** Rust already serves as the independent oracle, and the E1 spec is reused. Learning to verify Rust is half the objective, and a Rust shipping decision does not change that.
3. **E3: Product gate.** Cap: 20 eng-h.
   - Build an independent McGill/Rust/Torch stage-trace harness with mutation and negative controls.
   - Use two input lengths, binary64 RFFT, ordered recurrence and strict masks.
   - Keep an ambiguity ledger keyed by profile.
   - This is the faithful-port track and runs in parallel.

**Optional add-on: Kani, 4 eng-h.** Bounded checks for i16 overflow and for equivalence of the scalar predicate. It is a cheap contrast to the Lean proofs.

## Common challenge: a two-tier scanner

- **Tier A (warm-up): the scalar 5-sample PCM16 predicate.** Every tool must clear it. It is too easy to discriminate between tools on its own.
- **Tier B (the real comparison): a borrowed-slice stereo scanner over `&[i16]` per channel.** This tier exposes the differences: slices, loops, indexing, `abs(i16::MIN)`, block advance, channel max/first, and partial blocks.

A tool that passes only Tier A has **not** passed the challenge. Record that as scope, not as success.

**Required theorems**
- **T1:** The Publications profile is equivalent to its declarative "least index" definition.
- **T2:** The McGill block scan refines its declarative definition.
- **T3:** There is a divergence witness: on the later-channel fixture the outputs are 4092 vs 0, and the 1504 onset gives 1500 vs 0. Proven by `decide` or eval.
- **T4:** Prefix stability holds whenever the active block is fully determined. Also show a counterexample for a partial block under suffix append.
- **T5:** There is no overflow; the sum is computed in i32 or wider.

**Accepted assumptions**
- Integer PCM, n ≥ 1 channels, and channels of equal length.
- The Charon/Aeneas/hax trusted computing base.
- No floats in this challenge.

**Mutations that must kill the proof**
- `>` changed to `≥`
- window of 4 or 6 instead of 5
- advance 2048 instead of 2044
- min channel instead of max
- any-block instead of first-active-block
- boundary off-by-one
- abs overflow on `i16::MIN`
- partial block treated as determined

A proof that survives a mutation is vacuous for that property.

**Protections against a false "pass"**
- Freeze theorem statements (with a hash) before any proving starts.
- Require `#print axioms` to show only the declared list, with no `sorry`.
- Require a positive control (the unmutated code passes) and the mutation kill matrix.
- Require the extracted Rust to be the same function that matches the 182 scores, or one differentially tested against it.
- Count a setup failure as BLOCKED, never as FAIL, and track it under a separate setup cap of 4 h.

## Candidate matrix

| Candidate | Decision | Smallest trial / observable pass | Falsifier | Retain if stopped |
|---|---|---|---|---|
| Publications freeze + ambiguity ledger | GO (prod) | Each ambiguity has both readings, a fixture and an owner | An entry without a fixture | Ledger |
| Stage traces + mutations | GO (prod, E3) | Every injected mutation is detected at its stage | A mutation passes the traces | Harness and fixtures |
| Cedar-style verification-guided development | GO as a pattern (Lean model + differential tests) | E1 + E3 combined | Spec and implementation diverge without detection | The method |
| C-GRiD / TLA+ / TLC | PARK | Only if a stateful streaming scanner appears | — | — |
| Invariant DB mining | PARK | It can only suggest candidates for T-lemmas | Noisy invariants | — |
| Journey reports / LeanCov | GO for reports; LeanCov conditional on it existing and running | Report shows the theorem-to-code map | Uncovered branches go unreported | Report generator |
| Translation validation | GO later, per stage of the Torch port | Stage equivalence within declared tolerance | — | Validators |
| Perceptual holdout | GO post-port (prod only) | Holdout scores track McGill | Overfitting to the 182 | Holdout set |
| Core Lean 4 | GO (E1) | T1–T5 kernel-checked | Any theorem needs an undeclared axiom | Spec |
| Aeneas / hax | GO (E2) | Tier B refinement proof | Extraction requires rewriting the scanner into code nobody runs | Extracted model, gap notes |
| Anneal alpha | CONDITIONAL: Tier A only, with trust receipts | Scalar proof plus receipt | Receipt does not match the binary | Receipt format |
| Verus | Optional SMT contrast, 8 eng-h | Tier B proof | SMT timeouts | Notes |
| Kani / CBMC | GO (add-on) | Bounded checks for T5 and Tier A | — | Harnesses |
| Creusot / Why3 | PARK (one SMT tool is enough; pick Verus) | — | — | — |
| RefinedRust / Rocq, Dafny | PARK (off the Rust+Lean axis) | — | — | — |
| Gobra / Perennial, Cedar policy tooling | NO-GO (not relevant here) | — | — | — |
| FloatLib | PARK until an RFFT or filterbank stage is targeted | — | — | — |
| SciLean, lean-mlir, tiny IR | PARK | — | — | — |
| TorchLean | NO-GO now; retry only after a worker sizing proof | Two failures were setup, not method | — | Failure logs |
| lean-unique, lean-bincheck / AsmVerify | PARK (learning stretch, no product need) | — | — | — |
| Native eager PyTorch | GO (the product) | E3 passes on two lengths, gradients finite and checked | — | — |
| Rust as tested oracle | GO | — | — | — |
| Rust as shipped core with FFI and backward | NO-GO now (custom autograd, gradients unmeasured) | — | — | — |
| Keras 3 / thin adapters, ONNX, StableHLO / IREE | PARK until a deployment target exists (they won't preserve binary64 or ordered-recurrence guarantees) | — | — | — |
| Ivy source generation | NO-GO | — | — | — |

## Pedagogical success vs production adoption

- **Pedagogical success:** T1–T5 kernel-checked, plus one Rust-to-Lean refinement on Tier B, with a mutation kill matrix.
- **Production adoption:** E3 green on the Torch port against **both** profiles and a perceptual holdout. A Lean proof never substitutes for score-level fidelity.

## Awaiting experiment

- Which profile is the product default. McGill is the calibration anchor; Publications is the candidate.
- Aeneas vs hax.
- Anneal's coverage of slices.
- Whether TorchLean is feasible at all.

## Most serious risk in this recommendation

Aeneas or hax may reject the real scanner's idioms (iterators, `chunks`). We would then prove an "extraction-friendly" rewrite that nobody runs. Mitigation: require differential identity with the scorer that matches the 182 scores, and record the rewrite as a gap.

## Strongest dissent

Onset detection is the easy, low-impact corner. The fidelity risk lies in the float numerics (RFFT, filterbank, recurrence), where Lean proofs are impractical today. Formal work may eat port time while looking productive.

Counter: hard caps, E3 running in parallel, and FloatLib queued as the next formal target once E1 and E2 land.

## REQUESTS FOR COORDINATOR

- Current worker availability and sizing for the Lean, Aeneas and hax builds.
- Whether the Rust scanner uses iterators, `chunks` or `unsafe`, and its edition.
- The pinned Lean toolchain version, and whether the uncompiled raw-PCM Lean candidate targets it.
- What the 182 fixtures cover: channel counts, lengths, and whether any have partial active blocks.
- Anneal alpha's documented scope for slices and its trust-receipt format.

</details>

<details><summary>Final priority and learning gate</summary>

# Panelist reply: dual-objective tooling bake-off

## One fact that changes the plan

On the later-channel fixture, Rust returns 4092 and McGill returns 0. **Rust is therefore not the McGill profile on that case.** Its per-channel scan plus whole-file maximum looks like a third behaviour that the 182 rounded scores never exercise. The ledger should carry three profiles: **Publications**, **McGill-replication** and **Rust-as-built**. The 182 matches give no evidence about onset.

audioeval-rs takes `f32` channels with `f64` sums. The proposed owned PCM16 function is a new artifact. Its bridge to the crate holds only on PCM16-representable `f32` inputs, where conversion and summation are exact, and only if tested there.

## Sequence

0. **Now, with no workers.** Freeze and hash the theorem statements and the three-profile ledger, and hand-derive the expected outputs for each fixture. Write the mutation table.
1. **First worker minutes.** Kernel-check the frozen Lean candidate against 4.36.0 with Std only. Census the 182 pairs for profile-discriminating onsets and partial active blocks.
2. Run the three authorized tracks below in parallel. Setup is capped separately: two attempts or 3 h per tool, whichever comes first. Exceeding it is BLOCKED, never FAIL. TorchLean's two failures and the five zero-second dispatches are BLOCKED. They are not evidence about any method.

## Common challenge

The common challenge is the **borrowed-slice stereo scanner**, with the scalar five-sample predicate as Tier A.

**Required proof coverage**

| Tier | What must be proved |
|---|---|
| A | Widened `\|x\|` including −32768; strict `>200` |
| B | Each profile equals its declarative "least index / block rule" reference; fixture witnesses 4092/0 and 1500/0 by `decide`; suffix stability only for a fully determined active block, plus a partial-block counterexample |

**Accepted assumptions:** equal-length channels, n ≥ 1, the tool's trusted base, and `#print axioms` showing only the declared list.

**Mutations that each must break a proof or a check**

- `>` changed to `≥`
- window of 4 or 6 instead of 5
- hop 2048 instead of 2044
- max changed to min
- any block instead of the first active block
- missing widening
- partial block treated as final

**False-pass guards**

- Tier-A-only work scores PARTIAL.
- A hand-rewritten scanner that is not differentially tied to the owned function scores PARTIAL.
- A surviving mutation means the proof is vacuous for that property.

## Candidate matrix

Caps are engineering-hours excluding setup.

| Candidate | Ped / Prod | Trial and cap | Pass / falsifier / retain |
|---|---|---|---|
| Publications freeze + ledger, three profiles | GO / GO | Shared, 3 h | Every divergence has a fixture and a profile label; retain the ledger |
| Stage traces with mutation controls | GO / GO | Shared, 5 h; Rust stage plus published MOV columns (no Octave dumps exist) | All mutations detected; retain the harness |
| Core Lean 4/Lake | GO / GO (as oracle) | 6 h, Tier A+B | Kernel-checked with clean axioms; retain the spec |
| Charon+Aeneas | GO / — | 6 h, Tier B on the owned PCM16 scanner | Extraction runs unmodified and the refinement is proved; retain the unsupported-idiom list |
| hax Lean | COND / — | 4 h, only on the Aeneas fixture | Same bar; a comparison log is useful even if negative |
| Kani | GO / COND | Uses the remaining FM hours | Bounded equivalence, n ≤ ~16, between the owned PCM16 function and audioeval-rs on the exact-`f32` domain; this is the cheapest real bridge |
| Anneal alpha | COND / — | 3 h, Tier A plus receipt | Slices are out of v1 scope by design; not a Tier B verdict |
| Verus | Later / — | 6 h | SMT contrast |
| Creusot, RefinedRust, Dafny, Gobra/Perennial, Cedar policy tooling | PARK | — | Each is off the Rust-Lean axis or redundant with another tool |
| Cedar verification-guided development | GO as a method | Used inside the Lean and traces tracks | — |
| TLA+/TLC, Invariant DB | PARK | — | The stateful streaming property is already covered by the Lean suffix theorem |
| Journey reports / LeanCov | COND | After the tracks land, if LeanCov actually runs | — |
| Translation validation | COND | Per Torch stage after parity | — |
| Perceptual holdout | Post-parity, Prod only | — | — |
| FloatLib | Next formal target | One recurrence or RFFT error lemma | — |
| SciLean, TorchLean, lean-mlir, tiny IR, lean-unique, bincheck | PARK | Retry TorchLean only with sized, isolated workers | — |
| Native eager PyTorch | GO (product) | 16 h vertical slice | See Torch result below |
| Rust | Oracle GO / shipped FFI+backward NO-GO now | — | — |
| Adapters, Keras 3, Ivy, ONNX, StableHLO/IREE | PARK | Until a deployment target exists | Each must re-pass binary64 and the two-length checks |

## The proposed 8/16/16 allocation

Accept it, with three objections:

- The 16 Torch hours buy a **vertical slice**, not a port. Without per-stage McGill dumps, "faithful" can only be judged at the MOV columns.
- Ring-fence the setup budget. Otherwise worker outages will silently consume formal-methods time.
- Do not let the formal track gate the Torch track.

## Most informative go/no-go result per track

- **Shared:** the census. If no item among the 182 discriminates the profiles, then the profile choice cannot be settled from that corpus. It needs synthetic or holdout data.
- **Formal methods:** whether Aeneas extracts the *unmodified* owned slice scanner and closes the Tier B refinement. A negative result is useful: retain the idiom gap list.
- **Torch:** binary64 reproduction of the published MOV columns at two input lengths, or the first divergence localized against Rust stage traces. Onset must also show zero or stop-gradient behaviour while gradcheck passes elsewhere.

## Strongest dissent and my top risk

**Strongest dissent:** onset is a low-impact corner. The real fidelity risk sits in the RFFT, filterbank and recurrence numerics, where proofs are expensive.

**My top risk:** the bridge. A clean Lean proof about the owned PCM16 function could be read as verifying audioeval-rs. Only the Kani or differential tie on the exact domain licenses that claim, and only for that domain.

## Final judgment

Authorize three tracks:

1. The shared freeze, three-profile ledger and census.
2. Core Lean plus Aeneas on the borrowed-slice scanner, with Kani as the bridge to the real crate.
3. An eager binary64 PyTorch vertical slice graded at the MOV columns.

**Yes, do a real Rust-to-Lean exercise even if no Rust ships.** Turning ownership and slices into a theorem, and learning exactly where that correspondence stops, is the Rust half of the learning goal. Standalone Lean cannot teach it. Score it pedagogically, and claim nothing about production.

**Contingent tools:**

- hax, if Aeneas stalls.
- Anneal, Tier A only.
- Verus, as a later contrast.
- FloatLib, as the next formal target.
- TorchLean, only with sized workers.

Negative results are useful if they are attributed correctly: a method failure, an idiom gap or BLOCKED. Pedagogical success means kernel-checked Tier B, a mutation-kill matrix and an honest trust inventory. Production adoption requires Torch parity on the 182 MOVs, a profile chosen on discriminating evidence, and a perceptual holdout.

## REQUESTS FOR COORDINATOR

- Whether the 4092 result comes from audioeval-rs's whole-file maximum, which would make Rust a distinct profile.
- Census results once workers return.

</details>

### Astra 6.3 on the tool trials

<details><summary>Initial candidate matrix</summary>

## Recommendation

**Yes, try Rust-to-Lean even if no Rust ships.** Learning how a real Rust program becomes a theorem, and where that correspondence ends, is independently valuable. Give that experiment its own success criterion and budget.

Authorize three experiments first, with **32 engineering-hours total**, excluding installation and worker queues. All execution stays on devbox. While workers are unavailable, prepare specifications, fixtures, proof obligations and mutation expectations.

| First experiment | Cap | Observable success | Stop and retain |
|---|---:|---|---|
| Independent publications freeze, ambiguity ledger and executable comparison | 8h | Freeze predictions before examining implementation traces. Explain both onset discrepancies under explicitly named profiles. Mutations demonstrate sensitivity. | If publications leave multiple interpretations, retain competing readings and discriminating fixtures. |
| Lean 4/Lake plus Rust extraction bake-off | 14h | Kernel-check a substantive standalone theorem, then attempt the same obligation through Aeneas and hax. Record exactly what each establishes. | Stop an individual route after its allocation. Retain proof, generated definitions, unsupported constructs and trust inventory. |
| Native eager PyTorch vertical slice | 10h | Compare intermediate values at two lengths through onset, binary64 RFFT, one ordered recurrence and strict masking. Exercise gradients independently. | At first unexplained divergence, retain minimized inputs and stage traces. No whole-port claim. |

## Common challenge

Use a **borrowed-slice stereo scanner**, with the scalar five-sample PCM16 predicate as its entrance test. Scalar arithmetic alone conceals most differences between verification tools.

Require widened magnitude arithmetic including −32768, strict `>200`, bounds safety, earliest qualifying window per channel, selection of the first active block, and the specified channel reduction. Prove equivalence to a simple declarative reference for arbitrary admissible inputs. Prove suffix stability only once the decisive block is fully determined. Specify incomplete blocks separately.

Accept explicit input/layout bounds and documented library semantics. Inventory axioms, extraction assumptions, solver reliance and generated-code correspondence. Reject unexplained assumptions, admitted obligations and proofs over a replacement implementation presented as extraction.

Mutate `>` to `≥`, magnitude widening, channel minimum/maximum, stride 2044, final window inclusion and partial-block handling. Require counterexamples or failed obligations for applicable mutations. Include the 4092/0 and 1500/0 distinctions. **Bounded evidence earns bounded credit.** Setup failures earn no methodological verdict.

## Remaining candidate matrix

Caps below are proposed follow-up engineering-hours per trial.

| Candidate | Decision and smallest trial | Pass / falsifier / retained value |
|---|---|---|
| Lean 4/Lake, Charon+Aeneas, hax Lean | **Go**, split first proof budget 6/4/4h | Standalone scanner theorem, then actual Rust correspondence. Scalar-only success is educational partial credit. Retain comparative proof burden and shared dependencies. |
| Anneal | **Go second**, 3h scalar MIR | Check arithmetic and trust receipts. Park scanner adoption if slice support prevents correspondence. Retain MIR example. |
| Verus, Kani/CBMC, Creusot/Why3 | **Go second**, 4/3/4h | Verus and Creusot attempt scanner invariants. Kani finds seeded bugs within declared bounds. Stop on vacuity or excessive modeling. Retain contracts and witnesses. |
| RefinedRust/Rocq, Dafny, Gobra/Perennial, Cedar policy tooling | **Park**, 0h | Reconsider for unsafe Rust, independent algorithm specification, Go concurrency or authorization respectively. None currently addresses the principal learning gap efficiently. |
| Cedar verification-guided development | **Go**, 2h | Apply its obligation-first workflow to one recurrence. Keep it if it exposes a defect or missing contract. Otherwise retain the checklist. |
| C-GRiD with TLA+/TLC, Invariant DB | **Conditional**, 3h each | Model streaming append behavior or mine trace invariants. Require a novel counterexample or independently validated invariant. Retain witnesses. |
| Journey reports, coverage/LeanCov, translation validation | **Go**, 4h combined initially | Reproduce profile-specific traces and expose seeded divergence or unexercised branches. Retain reusable reports. Coverage alone cannot establish correctness. |
| FloatLib, SciLean, TorchLean | **Conditional**, 4h each | Try one numerical bound, derivative identity or operator correspondence respectively. Retain local lemmas. Resume TorchLean only with functioning workers and isolated dependency setup. |
| Tiny Lean IR, lean-mlir/SSA, lean-unique, binary validation | **Park** | Reopen if lowering or compiled-code trust becomes a demonstrated problem. Start with one operation before experimental compiler or lean-bincheck/AsmVerify work. |
| Rust executable / shipped FFI core | **Go / park** | Keep an independent oracle. Require measured performance need and backward parity before shipping. |
| Thin adapters, Keras 3, Ivy, ONNX, StableHLO/IREE | **Park pending demand**, 4h per contender | Prefer thin adapters first. Require the same two-length numerical and applicable gradient checks before adopting abstraction, generation, export or compilation. |
| Perceptual holdout | **Go after waveform parity** | Compare frozen profiles on unseen judgments. Retain uncertainty and subgroup results even if inconclusive. |

**Strongest dissent.** The scanner could become an absorbing formal-methods exercise while the consequential errors live in spectral arithmetic, recurrence and gradients. I would enforce the proof budget and move the next challenge to a numerical recurrence regardless of scanner progress.

Keep McGill replication as the provisional calibration baseline. Publications fidelity, perceptual superiority, production verifier choice and Rust deployment remain open. The 182 rounded matches establish none of those independently.

</details>

<details><summary>Final priority and learning gate</summary>

**Authorize the proposed 8 + 16 + 16 engineering-hours**, with setup separately capped and worker starvation recorded as BLOCKED. Begin the independent freeze immediately.

| Track | Single most informative go/no-go result |
|---|---|
| Shared, 8h | Frozen profiles correctly predict both discrepancy fixtures, and independent traces localize seeded mutations. Retain the ambiguity ledger and counterexamples regardless. |
| Formal, 16h | Kernel-check a meaningful Lean theorem and demonstrate actual Rust-to-Lean refinement through Charon+Aeneas. Use the scalar predicate as admission, then attempt the owned PCM16 scanner. Record partial coverage and assumptions explicitly. |
| Torch, 16h | Demonstrate two-length waveform-stage agreement through binary64 RFFT, ordered recurrence and strict masks, with independent gradient controls. Retain the earliest minimized divergence. |

**Yes, learning justifies Rust-to-Lean even if no Rust ships.** A failed extraction that identifies a concrete semantic limitation is valuable. It does not invalidate formal verification.

Reserve hax for a matched comparison, Anneal for scalar trust receipts, and Kani for bounded counterexamples. Defer other frameworks and deployment decisions.

**Strongest dissent:** The scanner may be formally interesting yet perceptually immaterial. Protect the Torch allocation and measure score impact before expanding scanner proofs.

</details>
