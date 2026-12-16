# Borrowed Rust onset scanner

The input is two borrowed slices of signed 16-bit samples. The theorems import the Lean module freshly generated from the public Rust `publications_start` entry point. The function returns an outer Aeneas computation with an inner Rust `Result<Option<Start>, LengthMismatch>`. An unequal-length input therefore has two observable properties. The computation terminates successfully, and its returned Rust value is the expected error.

| Theorem | Inputs and conclusion |
| --- | --- |
| `unequal_lengths` | Any two slices of different lengths produce exactly the Rust `LengthMismatch` error, regardless of their contents. |
| `short_tail_body` | At any cursor from zero through the left length, fewer than five remaining samples make one generated loop iteration return `done none`. The right channel may contain any values and have any length. |
| `short_tail_loop` | Under those same conditions the generated loop terminates with no onset. |
| `short_channels` | Any pair of equal lengths from zero through four makes the public function return Rust `Ok(None)`. This includes four samples at the largest possible magnitude. |

The conditional `scanned_prefix` theorem addresses traversal. For any initial cursor and a finite stop index, suppose the actual extracted body advances by exactly one at every earlier cursor and finishes with a given answer at the stop. Then the generated loop returns that answer. The proof uses the strictly decreasing distance to the stop. A complete first-hit proof must establish which actual windows satisfy each premise.

**Negative control.** CI copies the production crate, changes the unequal-length branch to return `Ok(None)`, regenerates Lean, and checks that this different return holds for every unequal pair. The original contract must fail in its unequal-length theorem while the short-tail checks continue to pass.

**Follow-on proof.** The [window refinement](../window/README.md) now discharges these forward-scanning obligations. It establishes that the five borrowed reads are in bounds and pick precisely the reference samples before applying the separately checked scalar predicate. For each earlier cursor both channels are below or at the threshold, and the generated loop advances exactly one sample. At the first hit, the result preserves the cursor and the frame calculation `max(floor(i/1024) - 1, 0)`. These obligations cover every matching and nonmatching window through the final complete one. The short-tail result supplies the case where no complete window remains. They concern the publications profile. McGill has a separate short-input policy.

The proof concerns the checked semantics of the pinned Charon/Aeneas translation. Native Rust code generation, the tensor implementation and the perceptual validity of the metric need their own evidence. [Actual translation](https://github.com/turian-2027/2f-model/pull/20) · [Experiment](https://github.com/turian-2027/2f-model/issues/27)
