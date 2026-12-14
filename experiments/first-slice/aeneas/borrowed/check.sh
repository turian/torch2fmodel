#!/usr/bin/env bash
set -euo pipefail

dir="$RUNNER_TEMP/pcm-aeneas/publications_start"
python3 - "$dir/PcmStart.lean" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
lines = source.splitlines()
starts = [i for i, line in enumerate(lines) if line.startswith(("def ", "partial_fixpoint", "structure ", "inductive ", "abbrev ", "mutual", "end "))]
for i, start in enumerate(starts):
    line = lines[start]
    if not (line.startswith(("def publications_start", "structure Start", "structure LengthMismatch", "inductive LengthMismatch", "abbrev LengthMismatch"))):
        continue
    stop = starts[i + 1] if i + 1 < len(starts) else len(lines)
    body = "\n".join(lines[start:stop])[:3600]
    body = body.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::notice title=Borrowed scanner declaration::{body}")
PY
lean -DwarningAsError=true --root="$dir" -o "$dir/PcmStart.olean" "$dir/PcmStart.lean"

here=$(cd "$(dirname "$0")" && pwd)
export LEAN_PATH="$dir${LEAN_PATH:+:$LEAN_PATH}"
rg -n '(theorem|lemma) (loop[.(]|loop_(unfold|eq))' Aeneas | head -24 || true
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
