# Extract the PCM16 scanner with Charon and Aeneas

**Measured on Blacksmith.** The pinned toolchain translated the actual Rust entry points `five_sample_hit`, `publications_start` and `mcgill_start` independently. Lean 4.36.0 elaborated all three resulting modules with warnings treated as errors. The first run took 78 seconds on a four-vCPU x86-64 Ubuntu 24.04 runner, including 50 seconds to install Lean and restore and build the backend. The three translations together took two seconds and elaboration took three seconds. Each translation log contains the complete emitted Lean module and SHA-256 hashes of its LLBC and Lean source. [Blacksmith job](https://github.com/turian-2027/2f-model/actions/runs/49226076247/job/151438700941) · [Trial receipt](https://github.com/turian-2027/2f-model/issues/16#issuecomment-7689680335)

The [workflow](../../../.github/workflows/aeneas.yml) runs for changes to this experiment or the crate, and supports manual dispatch. Its [extraction script](extract.sh) calls Charon on the checked-out crate. It places each generated module and its compiled Lean output in `$RUNNER_TEMP/pcm-aeneas/<entry>/PcmStart.lean` and `PcmStart.olean`. The matching backend directory is available as `$AENEAS_BACKEND` for consuming proofs. A completed translation and elaboration establishes tool compatibility. Establishing agreement with the independent PCM16 specification requires a refinement theorem.

## What the scalar proof checks

For each of the five Rust `i16` arguments, take its mathematical integer value and its absolute magnitude. The reference Boolean is true exactly when the five magnitudes sum to **more than 200 PCM counts**. The publications scanner calls the same handwritten predicate for each channel. It uses natural numbers for the sum, independently of the Rust accumulator. Five copies of −32768 give the maximum sum, 163840. [Mathematical contract and bound](../lean/PcmBounds.lean)

`pcm_magnitude_refines` states that Rust widening and checked negation succeed and return the exact magnitude, between 0 and 32768. `five_sample_hit_refines` states successful return and equality with the reference Boolean for every tuple, including signed minima and equality at the threshold. The proof imports the module generated from the checked-out Rust crate. Aeneas discharges the four checked additions using the magnitude bounds. [Magnitude proof](MagnitudeRefinement.lean) · [Gate proof](GateRefinement.lean)

The runner changes the Rust comparison to `>=` in a fresh copy and repeats extraction. Lean checks that the mutant returns success and true on five samples of 40, where the independent threshold is false. It also reruns the original universal proof unchanged and requires a diagnostic in that theorem. The checked original theorems use Lean's standard `propext`, `Classical.choice` and `Quot.sound`. Charon, Aeneas and their Rust primitive models remain trusted for the connection to Rust execution. The borrowed stereo loop, audio decoding and the floating-point score need separate evidence. [Replay and axiom checks](check-refinement.sh) · [Equality witness](EqualityMutant.lean)

The stock warm Lean devbox has the required Lean version and lacks the pinned Rust nightly and the two extractors. Its saved-input recipe below applies when those dependencies are present. [Devbox workload](https://github.com/turian-2027/devbox/blob/8e5d17d0d1ee5506c8eeaa8b32b418bd946e3f85/workloads/lean.json)

## Matching versions

| Component | Pin |
| --- | --- |
| Aeneas | `b89ab1eb38812ae8d668fae9974bbb92ca3eb37f`, release `nightly-2026.12.13-b89ab1e` |
| Charon | `f981ec142c425fd41aa6b1087112af0cb55c9409` as selected by Aeneas |
| Charon toolchain | `nightly-2026-11-25`, host `x86_64-unknown-linux-gnu` |
| Lean backend | `leanprover/lean4:v4.36.0`, Mathlib `fc4f59e577feb1a4956671bc04ac18aaaf8cd842` and the remaining packages in its Lake manifest |

The upstream tutorial pairs a Rust crate with generated Lean definitions and proofs. Upstream builds the release with the paired Charon binaries and `backends/lean`. The published SHA-256 of `aeneas-linux-x86_64.tar.gz` is `d661466249327c371c45b4f3e07acccc9e0df3242091f0b9a3576579726bf0f9`. Its packaging script removes `.lake/packages`. A closed-network worker needs matching Lean dependencies for elaboration as well as the Rust sysroot for extraction. [Tutorial Rust](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/tests/src/tutorial/src/lib.rs) · [Tutorial Lean](https://github.com/AeneasVerif/aeneas/tree/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/tests/lean/Tutorial) · [Charon pin](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/charon-pin) · [Rust pin](https://github.com/AeneasVerif/charon/blob/f981ec142c425fd41aa6b1087112af0cb55c9409/charon/rust-toolchain) · [Release digests](https://github.com/AeneasVerif/aeneas/releases/expanded_assets/nightly-2026.12.13-b89ab1e) · [Release packaging](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/scripts/ci-precompile-lean.sh) · [Lake manifest](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/backends/lean/lake-manifest.json)

## Replay on a prepared worker

Run these checks in a devbox job with the digest-verified Aeneas distribution on `PATH` and the pinned nightly already provisioned through rustup. Keep `charon-driver` next to `charon`. Rustup's `run` below checks the installed toolchain. Charon's `toolchain-version` alone prints a build-time string. The stock job has no Rust distribution or GitHub egress. Its one-source-archive option transfers a pinned GitHub *source tree*. The binary release and the compiler must be available separately. [Charon toolchain lookup](https://github.com/AeneasVerif/charon/blob/f981ec142c425fd41aa6b1087112af0cb55c9409/charon/src/bin/charon/toolchain.rs) · [Devbox input contract](https://github.com/turian-2027/devbox/blob/8e5d17d0d1ee5506c8eeaa8b32b418bd946e3f85/cmd/devbox/run.go)

```bash
set -eu
test "$(aeneas -version)" = 'aeneas nightly-2026.12.13-b89ab1e'
test "$(charon toolchain-version)" = nightly-2026-11-25
charon version
rustup run nightly-2026-11-25 rustc -vV
rustup run nightly-2026-11-25 cargo --version
```

From the repository root, extract each entry point separately so a loop or slice failure leaves the scalar experiment interpretable. `--lib` selects the same library that the Rust integration tests call. The explicit compiler sysroot uses the installed standard library and avoids building a Miri sysroot. Preserve any resulting missing-body diagnostic alongside that choice. Each invocation writes to its own new directory and aborts Aeneas on its first translation error. [Pinned Charon CLI](https://github.com/AeneasVerif/charon/blob/f981ec142c425fd41aa6b1087112af0cb55c9409/charon/src/options.rs) · [Pinned Aeneas flags](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/src/Main.ml)

```bash
crate="$PWD/experiments/first-slice/rust"
out=$(mktemp -d "${DEVBOX_OUT_DIR:?}/aeneas.XXXXXX")
git rev-parse HEAD > "$out/source-commit"
sha256sum "$crate/src/lib.rs" "$crate/Cargo.toml" "$crate/Cargo.lock" > "$out/source.sha256"
sysroot=$(rustup run nightly-2026-11-25 rustc --print sysroot)
failed=0
for name in five_sample_hit publications_start mcgill_start; do
    dir="$out/$name"
    mkdir "$dir"
    if ! (cd "$crate" && charon cargo --preset=aeneas --sysroot="$sysroot" \
        --start-from="crate::$name" --dest-file "$dir/pcm_start.llbc" \
        -- --lib --locked --offline) > "$dir/charon.log" 2>&1; then
        echo "Charon failed for $name. See $dir/charon.log."
        failed=1
        continue
    fi
    if ! aeneas -backend lean -abort-on-error -dest "$dir" "$dir/pcm_start.llbc" \
        > "$dir/aeneas.log" 2>&1; then
        echo "Aeneas failed for $name. See $dir/aeneas.log."
        failed=1
        continue
    fi
    if ! test -s "$dir/pcm_start.llbc" || ! test -n "$(find "$dir" -name '*.lean' -type f -size +0c -print -quit)"; then
        echo "Missing LLBC or generated Lean for $name."
        failed=1
        continue
    fi
    find "$dir" -name '*.lean' -print
done
test "$failed" -eq 0
```

For each output, locate the actual definition, inspect its dependencies and preserve its LLBC and Lean source. A zero shell exit records three completed translation commands with nonempty outputs. To check generated code with a prepared backend, run `lake env lean /absolute/path/to/generated.lean` from the matching `backends/lean` workspace with its dependencies built. Record generation and Lean elaboration separately. Once the unmodified modules are elaborated in the paths used by the workflow, run `lake env bash "$GITHUB_WORKSPACE/experiments/first-slice/aeneas/check-refinement.sh"` from the backend. It replays the scalar proof and its regenerated mutation. [Upstream Lean backend instructions](https://github.com/AeneasVerif/aeneas/blob/b89ab1eb38812ae8d668fae9974bbb92ca3eb37f/README.md#usage)
