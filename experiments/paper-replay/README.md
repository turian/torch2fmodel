# Pure-Python publication boundary reference (historical Rust/Lean replay archived)

`replay.py` retains the pure-Python two-channel sliding-sum reference (`materialize` and `expected`) imported by [experiments/reference-census/census.py](../reference-census/census.py).

The historical cross-language replay (`Replay.lean`, `PaperBounds.lean`, `PaperFramePolicy.lean`, and `experiments/first-slice/rust/examples/replay.rs`) is preserved at pre-prune commit [`95d8be291ab04e21fb3537c4ced9b7a5f407d3e1`](https://github.com/turian/torch2fmodel/tree/95d8be291ab04e21fb3537c4ced9b7a5f407d3e1/experiments/paper-replay). Authoritative Rust boundary suites and Comparator-checked Lean 4 proofs live in [verify2fmodel](https://github.com/turian/verify2fmodel) (see also [verify2fmodel#311](https://github.com/turian/verify2fmodel/issues/311)).
