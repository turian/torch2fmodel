#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
support=$(dirname "$here")
scratch=$(mktemp -d "$RUNNER_TEMP/mcgill-winner.XXXXXX")
mkdir -p "$scratch/aeneas" "$scratch/rust/src"
cp "$support/extract.sh" "$scratch/aeneas/"
cp "$support/../rust"/Cargo.{toml,lock} "$scratch/rust/"
cp -R "$support/../rust/src/." "$scratch/rust/src/"
mkdir -p "$scratch/rust/examples"
cat > "$scratch/rust/examples/stereo_winning.rs" <<'RUST'
use pcm_start::{mcgill_start, McGillStart};
fn main() {
    let left = [201, 0, 0, 0, 0, 0];
    let right = [0, 0, 0, 0, 0, 201];
    let Ok(McGillStart::Hit { start, block_start: 0, left_start: Some(0), right_start: Some(1) })
        = mcgill_start(&left, &right) else { panic!("expected the two channel hits in block zero") };
    println!("{} {}", start.sample, start.frame);
}
RUST
witness() {
  cargo run --quiet --manifest-path "$scratch/rust/Cargo.toml" --locked --offline --example stereo_winning
}
[[ $(witness) == '1 0' ]]
python3 - "$scratch/rust/src/lib.rs" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
source = p.read_text()
before = 'Some(if l > r { l } else { r })'
if source.count(before) != 1:
    raise SystemExit("Expected one later-choice expression")
p.write_text(source.replace(before, 'Some(if l < r { l } else { r })'))
PY
[[ $(witness) == '0 0' ]]
echo 'Real Rust winner mutation changed the onset 1 -> 0 with the same block, per-channel hits and frame.'
RUNNER_TEMP="$scratch" bash "$scratch/aeneas/extract.sh" mcgill_start
mutant="$scratch/pcm-aeneas/mcgill_start"
original="$RUNNER_TEMP/pcm-aeneas/mcgill_start"
if cmp -s "$mutant/PcmStart.lean" "$original/PcmStart.lean"; then
  echo 'Changed stereo choice did not change the generated semantics' >&2
  exit 1
fi
# Rebuild dependencies against the mutant so each imported theorem uses this generation.
export LEAN_PATH="$mutant:${1:?expected backend LEAN_PATH}"
compile() {
  lean -DwarningAsError=true --root="$1" -o "$mutant/$2.olean" "$1/$2.lean"
}
compile "$mutant" PcmStart
compile "$support/../lean" PcmBounds
compile "$support/window" WindowSpec
compile "$here" ChannelSpec
compile "$support" MagnitudeRefinement
compile "$support" GateRefinement
compile "$support/window" Window
compile "$here" Channel
if lean -DwarningAsError=true --json "$here/Outer.lean" > "$scratch/errors.jsonl"; then
  echo 'The original block report accepted the concrete min-selection counterexample' >&2
  exit 1
fi
python3 - "$scratch/errors.jsonl" "$here/Outer.lean" <<'PY'
import json, sys
from pathlib import Path
errors = [row for line in Path(sys.argv[1]).read_text().splitlines()
          if (row := json.loads(line)).get("severity") == "error"]
lines = Path(sys.argv[2]).read_text().splitlines()
first = next(i for i, line in enumerate(lines, 1) if line.startswith("theorem public_blocks "))
last = lines.index("#print axioms public_blocks") + 1
if not errors or any(not first <= e["pos"]["line"] < last for e in errors):
    raise SystemExit("Unexpected diagnostics from the winning-block control: " + repr(errors))
PY
cp "$support/../rust/src/lib.rs" "$scratch/rust/src/lib.rs"
[[ $(witness) == '1 0' ]]
RUNNER_TEMP="$scratch" bash "$scratch/aeneas/extract.sh" mcgill_start
cmp "$mutant/PcmStart.lean" "$original/PcmStart.lean"
echo 'Restored Rust reproduced onset 1 and the original checked historical module byte for byte.'
