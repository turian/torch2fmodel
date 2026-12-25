#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/ci_pair.sh"

pass() { echo "passing witness"; }
fail_first() { echo "first failing witness" >&2; return 17; }
fail_second() { echo "second failing witness" >&2; return 23; }

# Checks the status that run_ci_pair reports and the text each command printed.
expect() {
  local first=$1 second=$2 line log
  shift 2
  if log=$(run_ci_pair "$first" "$second"); then
    echo "Failure was masked in $first $second" >&2
    exit 1
  fi
  for line in "$@"; do
    grep -qx -- "$line" <<<"$log" || { echo "Missing '$line' from $first $second" >&2; exit 1; }
  done
}

run_ci_pair pass pass
expect pass fail_second 'passing witness' 'second failing witness' 'pass=0 fail_second=23'
expect fail_first pass 'first failing witness' 'passing witness' 'fail_first=17 pass=0'
expect fail_first fail_second 'first failing witness' 'second failing witness' 'fail_first=17 fail_second=23'

# A cancelled or timed-out Actions step signals only the step's shell, not the commands
# under it. Both partial logs must still be printed.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cat >"$work/step.sh" <<'STEP'
source "$1"
stall_first() { echo "first partial witness"; touch "$2/first"; exec sleep 30; }
stall_second() { echo "second partial witness"; touch "$2/second"; exec sleep 30; }
work=$2
first() { stall_first x "$work"; }
second() { stall_second x "$work"; }
run_ci_pair first second
STEP
for case in 'INT 130' 'TERM 143'; do
  read -r signal expected <<<"$case"
  rm -f "$work/first" "$work/second"
  # Job control keeps SIGINT from being ignored in the background shell.
  set -m
  bash -eo pipefail "$work/step.sh" "$(dirname "$0")/ci_pair.sh" "$work" >"$work/log" 2>&1 &
  step=$!
  set +m
  for _ in $(seq 100); do
    [[ -e "$work/first" && -e "$work/second" ]] && break
    sleep 0.1
  done
  [[ -e "$work/first" && -e "$work/second" ]] || { echo "The paired commands did not start" >&2; exit 1; }
  kill -s "$signal" "$step"
  for _ in $(seq 100); do
    kill -0 "$step" 2>/dev/null || break
    sleep 0.1
  done
  status=0
  if kill -0 "$step" 2>/dev/null; then
    kill -s KILL -- "-$step"
    echo "SIG$signal did not stop the step" >&2
    exit 1
  fi
  wait "$step" || status=$?
  [[ $status == "$expected" ]] || { echo "SIG$signal exited $status, not $expected" >&2; exit 1; }
  for line in 'first partial witness' 'second partial witness'; do
    grep -qx "$line" "$work/log" || { echo "SIG$signal lost '$line'" >&2; cat "$work/log" >&2; exit 1; }
  done
done
echo "Both statuses and both interrupted logs were reported"
