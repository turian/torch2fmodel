# What we can prove about frame selection

A quality score can agree with a reference even when the implementation reads
the wrong frame. To study that risk we isolate the discrete search in Rust,
state the required result independently in Lean and compare the extracted
Rust semantics with that statement. We also test the corresponding PyTorch
code against recorded inputs. Each method establishes a different claim.

## Differential testing before extraction

**The Rust baseline detected all four seeded faults.** Its 386,733 scalar comparisons and 5,569 stereo onset comparisons include overlapping input families. Accepting equality at 200, taking the magnitude in narrow signed arithmetic, skipping alternate windows and ignoring the right channel each failed its expected behavior check. Restoring the original strict threshold made the same test pass again. The entire Rust/Lean job took 16 seconds. Comparing that time directly with the extraction job would mix different workloads and would omit the cost of authoring and maintaining the proofs. [Rust results and negative controls](https://github.com/turian-2027/2f-model/pull/23#issuecomment-7689811499) · [Verified on main](https://github.com/turian-2027/2f-model/actions/runs/49228426974)

## Results from the Rust-to-Lean trial

| Question | What we establish | Boundary of the claim |
| --- | --- | --- |
| Can magnitude overflow on −32,768? | [Widened arithmetic](https://github.com/turian/verify2fmodel/blob/main/formal/aeneas/MagnitudeRefinement.lean) gives the intended absolute value for every signed PCM16 input. The five-sample test uses a strict sum greater than 200. | The theorem covers every five-sample tuple under the extracted integer semantics. |
| Does the search read the right samples? | [Borrowed indexing](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/window/README.md) connects five checked loads to the mathematical window. | A correct predicate on supplied values would leave the indexing question open. |
| Is this the first qualifying window? | The [loop invariant](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/borrowed/README.md) excludes earlier hits and covers absence on aligned channels. | This is the publication-derived search. |
| What does reversal establish? | The [representation bridge](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/paper/README.md) relates planar signed samples to the frozen paired representation. The reversed-input theorem characterizes the original-time inclusive endpoint. | The caller must supply the actual reversal. This does not prove a historical backward scanner. |
| Which onset does McGill select? | The [historical refinement](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/mcgill/README.md) covers the extracted forward driver on aligned channels of at least five samples. | The proof concerns the owned Rust function. It gives no general theorem about the third-party scorer or Torch kernels. |

## Why the two search rules matter

We characterize the publication-based result as a qualifying window preceded
only by failures. The McGill rule needs more information. We find each
channel’s earliest qualifying start and determine which 2,044-start block
contains it. Only starts in the earliest active block compete, and the later
one wins. The largest possible displacement from the earliest start is
2,043 samples.

A one-sample change can attain that bound. Delaying the right onset from
4,091 to 4,092 moves its qualifying window into the next block. The selected
start jumps from 4,087 back to 2,044. An implementation that always selects
the earlier channel or always selects the later channel misses part of this
behavior. [Concrete witnesses](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/first-slice/aeneas/mcgill/README.md)

## How we challenge a proof

We change a real read or comparison, regenerate the extracted semantics and
look for an input that falsifies the intended property. A proof script can
fail after a harmless refactor, so a broken script alone tells us little.
For the [threshold mutation](https://github.com/turian/verify2fmodel/blob/main/formal/aeneas/EqualityMutant.lean)
five magnitudes of 40 sum to exactly 200. The original rejects the window
and the inclusive mutant accepts it. A separate indexing mutation reads
absolute sample four in place of the fifth sample relative to the cursor.
The Rust tests and Lean witnesses expose different consequences of that error.

We also compare the meaning of a formal statement with its intended English
contract. The [independent reconstruction](research/publications-round-trip/README.md)
exposed a limitation of the generic numerical interfaces. A parameter called
cosine can be an arbitrary function unless its laws are hypotheses. An equality
of two endpoint expressions therefore need not show that either endpoint is zero.

## What we trust

The kernel checks the theorem for its stated definitions and hypotheses.
Connecting that result to a Rust build depends on extraction, the modeled
library operations and the correspondence between the source and generated
code. Connecting it to an audio file adds decoding, channel layout and
calling conventions. We check those boundaries with independent fixtures
and [differential measurements](research/next-port-and-fuzzing.md).

We can gain more assurance either by extending a proof or by measuring a new
failure mode. For example, a theorem about the backward McGill endpoint could
settle an indexing question for every supported reference. Controlled
numerical inputs are more useful for locating a difference in a particular
FFT or modulation history. We choose the method according to the claim.

## When another tool would help

- **Rust verification.** We use Aeneas and Charon for the existing search
  proofs. A bounded checker could answer a specific counterexample question.
  A behavior-preserving refactor would measure proof maintenance cost.
- **Numerical reasoning.** A certified probability interval entirely above
  0.5 forces detection. An upper endpoint at or below 0.5 forces rejection.
  An enclosure crossing the threshold cannot settle the decision. The useful
  next step is to establish a sound bound for the actual operations.
- **Tensor execution.** The [archived TorchLean experiment](https://github.com/turian/torch2fmodel/blob/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/torchlean/README.md)
  established limits of the tested setup. A successful eager addition and an
  incomplete toolchain build provide no theorem about the waveform scorer.
  We would revisit this approach for a specific operation that the available
  system can represent and check.

We evaluate formal-methods learning independently of the product release.
A useful counterexample, a stronger theorem or a measured tool limitation can
justify an experiment even when the shipped package needs no proof toolchain.

See the [complete trial data and tool references](https://github.com/turian-2027/2f-model/blob/8cc7ebf8492bcc21d8666a0f827bbbcfbb6be525/formal-methods-trials.md)
for the baseline environments, measurements and source citations.
