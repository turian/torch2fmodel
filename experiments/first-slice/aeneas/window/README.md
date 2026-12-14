# Borrowed PCM window refinement

The two implementations interpret a window in different numeric types. The reference indexes a finite list by natural numbers and sums mathematical PCM magnitudes. The Rust program indexes a borrowed slice with checked `usize` offsets, widens each sample and uses a signed 32-bit accumulator. A window needs five samples. One channel qualifies exactly when its sum is greater than 200. A stereo window qualifies if either channel qualifies.

The primary theorem is quantified over every borrowed channel and every cursor whose complete window fits. Its precondition is a mathematical inequality, so it covers windows ending exactly at the final sample. The existing scalar theorem supplies the magnitude and threshold calculation. Aeneas supplies the relationship between an in-bounds Rust borrow and the corresponding list element.

The negative control changes the fifth read from `channel[i + 4]` to `channel[4]` in a temporary copy of the production Rust. At cursor 1 on `[0,0,0,0,0,201]`, the correct score sees a sum of 201. The mutant sees zero. The check regenerates the translated functions and requires the unchanged theorem to fail in its own proof. It then restores the original Rust bytes, compares the freshly generated Lean source with the original, and rechecks the theorem.

The pre-existing Rust differential scanner test also detected this edit, with a different witness. It found a false positive at cursor 1 for left channel `[0,-41,-41,-41,-41,0]` and a silent right channel. The correct sum is 164. Repeating sample index 4 raises the mutant sum to 205. The contribution of the formal proof is coverage of every complete window, including machine arithmetic and indexing, while the native test exercises compiled Rust. [Matched control](https://github.com/turian-2027/2f-model/actions/runs/49236622386/job/151472931422)

The extracted loop-body theorem joins the two independently verified channel windows. A qualifying window returns its cursor and frame. When both channels miss, the cursor advances by one. The public proof uses the distance to the mathematical first hit, or to the first incomplete window, as a decreasing termination measure. A miss at every index gives a successful `None`. The unequal-length input case has its own checked Rust error contract. [Boundary proofs](../borrowed/README.md)

The frame specification asks for the least nonnegative frame covering the onset sample, with 2048 samples per frame and 1024 per hop. The stock Lean result establishes coverage and minimality for every sample index. The pure theorem and implementation checks have different subjects. Native Rust compilation and the correspondence between the publication's terminology and this specification are separate evidence questions.

[Preregistered experiment](https://github.com/turian-2027/2f-model/commit/f837a2436012798134a39ae549adbc182866a252) · [Experiment record](https://github.com/turian-2027/2f-model/issues/32)
