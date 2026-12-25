# Source from a Bash step. Both commands run in the existing job, with separate
# logs. Wait for both before reporting errors so neither exit status is lost.
# scripts/test_ci_pair.sh checks this, and the McGill trace workflow runs it.
ci_pair_group() {
  echo "::group::$1 ($2)"
  cat "$3"
  echo "::endgroup::"
}

# A cancelled or timed-out Actions step signals only the step's shell. This
# function therefore runs in that shell, so that it can print the partial logs.
ci_pair_interrupted() {
  ci_pair_group "$1" interrupted "$logdir/first"
  ci_pair_group "$2" interrupted "$logdir/second"
  kill "$first" "$second" 2>/dev/null || true
  rm -rf "$logdir"
  exit "$3"
}

run_ci_pair() {
  local logdir first second left=0 right=0
  logdir="$(mktemp -d)" || return
  # Python buffers output to a file, which an interrupted command would lose.
  (set -eu; export PYTHONUNBUFFERED=1; "$1") >"$logdir/first" 2>&1 &
  first=$!
  (set -eu; export PYTHONUNBUFFERED=1; "$2") >"$logdir/second" 2>&1 &
  second=$!
  trap 'ci_pair_interrupted "$1" "$2" 130' INT
  trap 'ci_pair_interrupted "$1" "$2" 143' TERM
  wait "$first" || left=$?
  wait "$second" || right=$?
  trap - INT TERM
  ci_pair_group "$1" "exit $left" "$logdir/first"
  ci_pair_group "$2" "exit $right" "$logdir/second"
  echo "$1=$left $2=$right"
  rm -rf "$logdir"
  (( left == 0 && right == 0 ))
}
