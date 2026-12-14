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
  lean -DwarningAsError=true --root="$root" -o "$work/$name.olean" "$root/$name.lean"
}
export LEAN_PATH="$work:$original:$backend"
compile "$support/../lean" PcmBounds
compile "$support/window" WindowSpec
compile "$here" ChannelSpec
compile "$support" MagnitudeRefinement
compile "$support" GateRefinement
compile "$support/window" Window
compile "$here" Channel | tee "$work/positive.log"
grep -Fx "'FirstSlice.Historical.complete_channel_first' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/positive.log"

# Check the disjoint outer-loop and trailing-window obligations in one CI run.
model="$GITHUB_WORKSPACE/experiments/frame-pilot"
compile "$model" McGillBlock
errors=0
for proof in ShortTail Outer McGillWinning; do
  root="$here"
  if [[ $proof == McGillWinning ]]; then root="$model"; fi
  if ! compile "$root" "$proof" | tee "$work/$proof.log"; then
    python3 - "$work/$proof.log" <<'PYERR'
import sys
from pathlib import Path
message = Path(sys.argv[1]).read_text()[-16000:]
print("::error title=Historical scanner proof::" + message.replace("%", "%25").replace("\n", "%0A"))
PYERR
    errors=1
  fi
done
test "$errors" = 0
compile "$here" PublicHistorical | tee "$work/public.log"
for theorem in public_refines public_onset; do
  grep -Fx "'FirstSlice.Historical.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/public.log"
done
bash "$here/selector-control.sh" "$backend"
grep -Fx "'FirstSlice.Historical.covered_short_none' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/ShortTail.log"
grep -Fx "'FirstSlice.Historical.public_blocks' depends on axioms: [propext, Classical.choice, Quot.sound]" "$work/Outer.log"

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
old = "while end - i >= WINDOW {"
if body.count(old) != 1:
    raise SystemExit("Expected one complete-window guard in mcgill_channel_start")
rust.write_text(source[:start] + body.replace(old, "while end - i > WINDOW {") + source[end:])
PY
RUNNER_TEMP="$work/control" bash "$work/control/aeneas/extract.sh" "$entry"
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
