#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
support=$(dirname "$here")
work=$(mktemp -d "$RUNNER_TEMP/mcgill-channel.XXXXXX")
entry=mcgill_start
original="$RUNNER_TEMP/pcm-aeneas/$entry"
backend=$LEAN_PATH

compile() {
  local root=$1 name=$2
  local TIMEFORMAT="trial_stage=$name duration_seconds=%3R"
  time lean -DwarningAsError=true --root="$root" -o "$work/$name.olean" "$root/$name.lean"
}
# Each arm compiles the witnessed private function from its actual checked-in source.
native_cases() {
  local source=$1 label=$2
  local tmp="$work/native-$label" TIMEFORMAT="trial_stage=native-$label duration_seconds=%3R"
  cp -R "$support/../rust" "$tmp"
  cp "$source" "$tmp/src/lib.rs"
  cat "$here/native-cases.rs" >> "$tmp/src/lib.rs"
  (cd "$tmp"; time cargo test --offline --locked --lib -- --nocapture)
  if [[ "$label" == unmodified ]]; then
    (cd "$tmp"; TIMEFORMAT="trial_stage=native-differential duration_seconds=%3R"; time cargo test --offline --locked --test differential)
  fi
}
native_cases "$support/../rust/src/lib.rs" unmodified
TIMEFORMAT="trial_stage=elaborate-generated duration_seconds=%3R"
time lean -DwarningAsError=true --root="$original" -o "$original/PcmStart.olean" "$original/PcmStart.lean"
export LEAN_PATH="$work:$original:$backend"
compile "$support/../lean" PcmBounds
compile "$support/window" WindowSpec
compile "$here" ChannelSpec
compile "$support" MagnitudeRefinement
compile "$support" GateRefinement
compile "$support/window" Window
compile "$here" Channel | tee "$work/positive.log"
grep -Fx "'FirstSlice.Historical.complete_channel_first' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/positive.log"

mkdir -p "$work/control/aeneas" "$work/control/rust"
cp "$support/extract.sh" "$work/control/aeneas/"
cp "$support/../rust"/Cargo.{toml,lock} "$work/control/rust/"
cp -R "$support/../rust/src" "$work/control/rust/"
python3 - "$work/control/rust/src/lib.rs" <<'PY'
from pathlib import Path
import sys
rust = Path(sys.argv[1])
source = rust.read_text()
start = source.index("fn mcgill_channel_start(")
end = source.index("\n}", start)
body = source[start:end]
guards = [("while end - i >= WINDOW {", "while end - i > WINDOW {"),
          ("while i <= last_start {", "while i < last_start {")]
[(old, changed)] = [(x, y) for x, y in guards if x in body]
if body.count(old) != 1:
    raise SystemExit("Expected one complete-window guard in mcgill_channel_start")
rust.write_text(source[:start] + body.replace(old, changed) + source[end:])
PY
STRICT_MUTANT=1 native_cases "$work/control/rust/src/lib.rs" strict
TIMEFORMAT="trial_stage=extract-strict duration_seconds=%3R"
time RUNNER_TEMP="$work/control" bash "$work/control/aeneas/extract.sh" "$entry"
mutant="$work/control/pcm-aeneas/$entry"
# Neither the original PcmStart nor a theorem importing it is on the mutant path.
export LEAN_PATH="$mutant:$work:$backend"
lean -DwarningAsError=true --root="$mutant" -o "$mutant/PcmStart.olean" "$mutant/PcmStart.lean"
compile "$here" LastWindowMutant | tee "$work/negative.log"
grep -F "'FirstSlice.Historical.drops_last_window' depends on axioms:" "$work/negative.log"
# Regenerating the unmodified control in the same staging crate must restore the
# exact module against which complete_channel_first was checked above.
cp "$support/../rust/src/lib.rs" "$work/control/rust/src/lib.rs"
RUNNER_TEMP="$work/control" bash "$work/control/aeneas/extract.sh" "$entry"
cmp "$original/PcmStart.lean" "$mutant/PcmStart.lean"
echo "Restored Rust regenerated the byte-identical historical entry module."
