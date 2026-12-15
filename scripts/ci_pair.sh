# Source from a Bash step. Both commands run in the existing job, with separate
# logs. Wait for both before reporting errors so neither exit status is lost.
run_ci_pair() (
  set -eu
  logdir="$(mktemp -d)"
  trap 'rm -rf "$logdir"' EXIT
  "$1" >"$logdir/first" 2>&1 &
  first=$!
  "$2" >"$logdir/second" 2>&1 &
  second=$!
  left=0
  right=0
  wait "$first" || left=$?
  wait "$second" || right=$?
  echo "::group::$1 (exit $left)"
  cat "$logdir/first"
  echo "::endgroup::"
  echo "::group::$2 (exit $right)"
  cat "$logdir/second"
  echo "::endgroup::"
  echo "$1=$left $2=$right"
  (( left == 0 && right == 0 ))
)
