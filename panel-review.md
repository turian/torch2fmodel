# Expert feedback on the expanded literature and porting report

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

<details><summary>Final reply at high effort</summary>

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

<details><summary>Final reply at high effort</summary>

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

<details><summary>Final reply at high effort</summary>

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
