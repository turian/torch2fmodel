# Blind comparison of the English accounts

| Pair | Equivalence supported by the words | Whole-text verdict |
| --- | --- | --- |
| 1 | Identical inclusive bounds on the same decoded stereo reference. Identical frame decisions for the same nonnegative candidate starts with boundary rejection enabled. | Different scope. B also allows disabling the gate, discusses the choice of candidate frames, and specifies later stages. A supplies an independently callable predicate and helper. |
| 2 | The same complex coefficients in exact real arithmetic on the same indexed samples, frames, bins, full-scale tone in the same units, and playback level, with positive normalization. The complete-frame counts agree. | Different contracts. B specifies evaluation using arbitrary supplied operations, including cases where A's mathematical conclusions fail. A supplies physical assumptions and identifies some decisions as conventions. |

## Pair 1

| Clause | What A and B actually commit to |
| --- | --- |
| Samples and units | A converts a code by subtracting 32,768 before taking magnitude. B starts with signed PCM16 and also gives an equivalent normalized threshold. The two representations agree under that conversion, including magnitude 32,768 for the most negative sample. Applying both accounts directly to the same unsigned integer without decoding would compare different samples. B also covers mono and describes alignment and rate. A's input is a finite stereo list. |
| Window test | Both sum five absolute sample values in one fixed channel, compare strictly to 200 and take the logical OR of the two channel results. Neither permits switching channels within a window. A additionally defines a channel helper on lists of any length. Both restrict candidate windows to five complete reference samples. |
| Bounds | Both use the first passing start and the last passing start plus four, enclose internal gaps and yield absent bounds when no window qualifies. A's threshold, impulse and short-list examples follow from B's rule. B's half-open printing omits an opening bracket, but its explicit inclusive formula resolves the endpoints. |
| Frame decision | For ordered bounds and the same nonnegative start, both use s ≤ hi and lo < s + 2048. In A no bounds means false. B's enabled candidate policy agrees. B discusses the alternative of turning rejection off. A will also evaluate a supplied reversed pair, for which B gives no rule. For example, A accepts start 0 for the pair (100,0), which cannot be returned by either bounds search. |
| Enumeration | A accepts an arbitrary nonnegative start and returns one Boolean. B describes a 1024-sample grid and alternatives for padding, file origin and end-of-file. B can name a file-relative start of −1024 after leading padding. There is no such input to A. On a 2048-sample file with activity at both ends, B permits candidate lists {0} and {0,1024} under different policies. A's Boolean at start 1024 does not decide whether the second frame exists. |
| Reference dependence | Both exclude the test signal from the bounds calculation. A describes a theorem about an extra ignored argument. B identifies fixed grid/settings as premises for retained-frame independence and discusses channel-swap symmetry. Changing a test length can affect B's candidate set under one policy. It cannot affect the common bounds formula. |
| Later stages | Only B addresses feature-history initialization, the modulation averaging clock and empty average, per-channel weighted modulation averages, across-channel maxima preceding ADB pooling, alternatives for the ADB numerator and the calibrated score. Its later symmetry statements and arithmetic examples have no whole-pipeline counterpart in A. A's absent-bound result alone says nothing about a score. |

**Separating case.** Give both accounts a 2048-sample all-zero reference and an existing candidate at start 0. Both find no bounds. A must return false. B returns false with the gate enabled and permits that frame to pass this gate with rejection disabled. The latter is an additional mode. On the common enabled mode there is no conflicting decision. A grid or a downstream average cannot be reconstructed from A even when both texts agree about every Boolean submitted to it.

## Pair 2

| Clause | What A and B actually commit to |
| --- | --- |
| Samples and frames | Both address sample 1024n+k at offset k and agree on all overlap and finite complete-frame counts. B explicitly gives a total waveform on nonnegative indices and a separate count function. A also distinguishes the indexed transform from a complete-frame adapter. Neither fixes padding for a particular recording. A requires a common aligned 48 kHz grid for interpreting reference and test. B accepts a single indexed waveform with no rate or alignment argument. |
| Window and DFT | Both specify the symmetric Hann denominator 2047, the factor (1/2)√(8/3), the 2048-term forward DFT with negative imaginary sine, and the 1/2048 scaling. B explicitly reduces phases modulo a period. With ordinary real trig its reduced arguments have exactly the values of A's unreduced formulas. |
| Arithmetic and consequences | A states real identities, including window symmetry, zero endpoint weights, and the imaginary quarter-turn impulse response. A distinguishes these mathematical probes from statements about supplied operations. B imposes no trigonometric or algebraic laws. It establishes identical endpoint expressions and a specialized quarter-turn expression without assigning them the real numerical values. B fixes left multiplication, a sequential addition order and initialization from converted zero. A's real finite sums do not determine a particular floating-point reduction order or error bound. |
| Tone and normalization | A supplies the physical calibration target of a 1019.5 Hz full-scale sine, while declaring phase and digital rendition choices. Its constructor selects a phase-zero sine of 2039/96000 turns per sample and accepts the peak in the waveform's units. B has the same constructor after modulo reduction. The two accounts scan frames 0–9 and bins 0–2047 using complex modulus. With real operations, starting B's maximum at zero gives the same peak. B's arbitrary binary maximum has no order law. Both allow a separate waveform to be scanned, distinct from the combined constructor's fixed tone. |
| Gain and outputs | Both multiply both coefficient components by 10^(level/20)/Norm. A describes 92 dB SPL as a recommendation for an unknown level. B selects exactly 92 for an absent optional argument. A's gain and calibrated-peak statement have a mathematical interpretation for positive Norm. B accepts zero peak and handles a zero denominator however the supplied division does. A does not prescribe an output for zero normalization. |

**Separating case.** Use ordinary real arithmetic throughout but supply cosine as the constant 2 and sine as zero; B places no law on either operation. At offset 2047 the weight is then −√(8/3)/2. For a frame containing only a unit impulse at this offset, the real part of B's raw DC coefficient is −√(8/3)/2048. A's real Hann/DFT equations require exactly zero. The example separates an unconditional claim about all of B's accepted operations from the mathematical claim in A. A itself conditions its interpretation of the operations on their usual meanings. Substituting the ordinary cosine and sine restores equality. Independently, zero peak and a division operation assigning zero to division by zero can produce a calibrated zero by B's combined routine. This is a defined extension where A supplies no real-valued result.

**Limits.** These are comparisons of the four English texts. In pair 1 there is no identified numerical disagreement after fixing the shared input representation, mode and candidate. In pair 2 there is none after fixing matching real arithmetic and calibration inputs on the defined domain. Bitwise floating-point equality, actual proofs in an artifact, publication fidelity, agreement of implementations and recording-level scores cannot be established from these words.

## Input isolation

Only the provided 1-A, 1-B, 2-A and 2-B texts were read. No repository files, source publications, identity information beyond what the texts themselves contain, external sources, prior verdicts or test results were used. Their SHA-256 digests in that order are as follows.

~~~text
1-A  5719b93216ce9e7106834af2f77def4c1a6781c256ea5c2e871b860042d1eddf
1-B  f4d53f7b346513f930669d09556a0f99a8d2afa1976c24377133757292c1f51b
2-A  16b2ea016da7fc139303e58aed8fcb773e92085d91f1b74638b725f2711a6a32
2-B  85516376efdb47841e052a142ba582f06d110e4bb841e82940e152bd5f834000
~~~
