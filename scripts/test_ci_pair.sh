#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/ci_pair.sh"

pass() { echo "passing witness"; }
fail() { echo "failing witness" >&2; return 17; }

run_ci_pair pass pass
for pair in 'pass fail' 'fail pass' 'fail fail'; do
  read -r first second <<<"$pair"
  if log=$(run_ci_pair "$first" "$second"); then
    echo "Failure was masked in $pair" >&2
    exit 1
  fi
  grep -q 'failing witness' <<<"$log"
  grep -q 'fail=17' <<<"$log"
  if [[ $pair == *pass* ]]; then
    grep -q 'passing witness' <<<"$log"
    grep -q 'pass=0' <<<"$log"
  fi
done
