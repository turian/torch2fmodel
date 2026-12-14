#!/usr/bin/env bash
set -euo pipefail

dir="$RUNNER_TEMP/pcm-aeneas/publications_start"
python3 - "$dir/PcmStart.lean" <<'PY'
from pathlib import Path
import re
import sys

text = Path(sys.argv[1]).read_text()
for definition in re.findall(r"^def publications_start(?:_loop(?:\.body)?)?\b.*?(?=^/--|^end pcm_start)", text, re.M | re.S):
    body = definition.rstrip()[:3000].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::notice title=Borrowed scanner declaration::{body}")
PY
lean -DwarningAsError=true --root="$dir" -o "$dir/PcmStart.olean" "$dir/PcmStart.lean"

here=$(cd "$(dirname "$0")" && pwd)
export LEAN_PATH="$dir${LEAN_PATH:+:$LEAN_PATH}"
if ! lean -DwarningAsError=true "$here/Boundary.lean" > "$dir/boundary.log" 2>&1; then
  cat "$dir/boundary.log" >&2
  python3 - "$dir/boundary.log" <<'PY'
from pathlib import Path
import sys

message = Path(sys.argv[1]).read_text()[:3200]
print("::error title=Borrowed proof::" + message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A"))
PY
  exit 1
fi
cat "$dir/boundary.log"
for theorem in unequal_lengths short_tail_body short_tail_loop short_channels scanned_prefix; do
  grep -Fx "'FirstSlice.Borrowed.$theorem' depends on axioms: [propext, Classical.choice, Quot.sound]" "$dir/boundary.log"
done

# Replace only the public error branch, then translate and elaborate again.
work=$(mktemp -d "$RUNNER_TEMP/pcm-borrowed.XXXXXX")
mkdir -p "$work/aeneas"
cp "$here/../extract.sh" "$work/aeneas/"
cp -R "$here/../../rust" "$work/rust"
python3 - "$work/rust/src/lib.rs" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1])
text = source.read_text()
start = text.index("pub fn publications_start(")
end = text.index("\n}", start)
old = "return Err(LengthMismatch);"
body = text[start:end]
if body.count(old) != 1:
    raise SystemExit("Expected precisely one public mismatch error")
source.write_text(text[:start] + body.replace(old, "return Ok(None);") + text[end:])
PY
RUNNER_TEMP="$work" bash "$work/aeneas/extract.sh" publications_start
mutant="$work/pcm-aeneas/publications_start"
lean -DwarningAsError=true --root="$mutant" -o "$mutant/PcmStart.olean" "$mutant/PcmStart.lean"
export LEAN_PATH="$mutant:$LEAN_PATH"
lean -DwarningAsError=true "$here/UnequalMutant.lean"
if lean -DwarningAsError=true --json "$here/Boundary.lean" > "$work/mutant.jsonl"; then
  echo "The original contract unexpectedly accepted the mutated Rust" >&2
  exit 1
fi
python3 - "$work/mutant.jsonl" "$here/Boundary.lean" <<'PY'
import json
from pathlib import Path
import sys

events = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
source = Path(sys.argv[2]).read_text().splitlines()
start = next(i for i, line in enumerate(source, 1) if line.startswith("theorem unequal_lengths "))
stop = next(i for i, line in enumerate(source, 1) if i > start and line.startswith("/--"))
errors = [event for event in events if event.get("severity") == "error"]
if not errors or any(not start <= err["pos"]["line"] < stop for err in errors):
    raise SystemExit("Expected only the unequal-length contract to fail: " + repr(errors))
print("The real Rust mutation returns Ok(None) for unequal lengths and falsifies the checked contract.")
PY
