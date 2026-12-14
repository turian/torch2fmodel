#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
support=$(dirname "$here")
pure="$support/../lean"
work=$(mktemp -d "$RUNNER_TEMP/pcm-window.XXXXXX")
# Check every dependency of the upper endpoint against a single freshly generated module.
original="$RUNNER_TEMP/pcm-aeneas/publications_end_from_reversed"
backend_path=$LEAN_PATH
log="$work/proof.log"

# Publish the first actual Lean diagnostic even when GitHub's log archive is slow to load.
report_error() {
  python3 - "$log" <<'PY'
from pathlib import Path
import sys
message = Path(sys.argv[1]).read_text()[-4200:]
print("::error title=Borrowed window proof::" + message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
PY
}
compile() {
  local root=$1 module=$2 out=$3
  lean -DwarningAsError=true --root="$root" -o "$out/$module.olean" "$root/$module.lean" 2>&1 | tee "$log" || { report_error; return 1; }
}
support_for() {
  local dir=$1
  export LEAN_PATH="$dir:$work:$backend_path"
  compile "$support" MagnitudeRefinement "$dir"
  compile "$support" GateRefinement "$dir"
  compile "$here" WindowSpec "$dir"
}
verify_window() {
  local dir=$1
  support_for "$dir"
  compile "$here" Window "$dir"
  grep -Fx "'FirstSlice.Window.full_window_hit_refines' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
}
compile "$pure" PcmBounds "$work"
compile "$here" Frame "$work"
for theorem in earliest_covers earliest_le_of_covers; do
  grep -Fx "'FirstSlice.Frame.$theorem' depends on axioms: [propext, Quot.sound]" "$log"
done
verify_window "$original"
# A failing composition still leaves the independent Rust and Lean controls observable.
set +e
(
  set -e
  compile "$support/borrowed" Boundary "$original"
  compile "$here" Complete "$original"
  grep -Fx "'FirstSlice.Window.complete_body' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
  compile "$here" Public "$original"
  for theorem in public_first public_none public_aligned; do
    grep -Fx "'FirstSlice.Window.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
  done
  compile "$GITHUB_WORKSPACE/research/publications-only" PaperBounds "$original"
  compile "$support/paper" Representation "$original"
  compile "$support/paper" PaperPublic "$original"
  grep -Fx "'FirstSlice.PaperRepresentation.public_agrees' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
  compile "$GITHUB_WORKSPACE/research/publications-only" UpperEndpoint "$original"
  compile "$support/paper" ReversePublic "$original"
  compile "$support/paper" End "$original"
  grep -Fx "'FirstSlice.PaperRepresentation.public_end_agrees' depends on axioms: [propext, Classical.choice, Quot.sound]" "$log"
)
composition_status=$?
set -e

mkdir -p "$work/control/aeneas" "$work/control/rust"
cp "$support/extract.sh" "$work/control/aeneas/"
cp "$support/../rust/Cargo.toml" "$support/../rust/Cargo.lock" "$work/control/rust/"
cp -R "$support/../rust/src" "$support/../rust/tests" "$work/control/rust/"
rust="$work/control/rust/src/lib.rs"
python3 - "$rust" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1])
text = source.read_text()
start = text.index("fn full_window_hit(")
end = text.index("\n}", start)
body = text[start:end]
target = "channel[i + 4],"
if body.count(target) != 1:
    raise SystemExit("Expected one fifth read in full_window_hit")
source.write_text(text[:start] + body.replace(target, "channel[4],") + text[end:])
PY
# Run the repo's previously frozen differential case unchanged on the same Rust source.
scanner=borrowed_onset_matches_independent_windows_and_frames
native_check() {
  cargo test --manifest-path "$work/control/rust/Cargo.toml" --locked --offline --test differential "$scanner" -- --exact
}
if native_check > "$work/native-mutant.log" 2>&1; then
  echo "::notice title=Existing Rust comparator::The frozen native differential test accepted the mutant."
else
  cat "$work/native-mutant.log"
  grep -Eq "^test $scanner .*FAILED$" "$work/native-mutant.log"
  grep -Fq 'assertion' "$work/native-mutant.log"
  echo "::notice title=Existing Rust comparator::The frozen native differential test detected the mutant."
fi
rebuild_control() {
  RUNNER_TEMP="$work/control" bash "$work/control/aeneas/extract.sh" publications_start
  control="$work/control/pcm-aeneas/publications_start"
  compile "$control" PcmStart "$control"
}
rebuild_control
support_for "$control"
compile "$here" AbsoluteMutant "$control"
if lean -DwarningAsError=true --json "$here/Window.lean" > "$work/errors.jsonl"; then
  echo "The absolute-index mutant unexpectedly satisfied the general theorem" >&2
  exit 1
fi
python3 - "$work/errors.jsonl" "$here/Window.lean" <<'PY'
import json
from pathlib import Path
import sys

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
source = Path(sys.argv[2]).read_text().splitlines()
begin = next(i for i, line in enumerate(source, 1) if line.startswith("theorem full_window_hit_refines"))
end = next(i for i, line in enumerate(source, 1) if i > begin and line.startswith("#print axioms"))
errors = [row for row in rows if row.get("severity") == "error"]
if not errors or any(not begin <= e["pos"]["line"] < end for e in errors):
    raise SystemExit("Unexpected mutation diagnostics: " + repr(errors))
print("The unchanged window theorem rejects the freshly translated absolute-index Rust mutant.")
PY

# Restore the original bytes, regenerate in the same staging crate, and rerun the theorem.
cp "$support/../rust/src/lib.rs" "$rust"
native_check
rebuild_control
cmp "$original/PcmStart.lean" "$control/PcmStart.lean"
verify_window "$control"
echo "::notice title=Window restoration::The restored Rust produced identical Lean and passed the original window theorem again."
exit "$composition_status"
