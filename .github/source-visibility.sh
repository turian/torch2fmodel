#!/usr/bin/env bash
# Apply only after reviewing reachable history, discussions, Actions and attachments.
# From a clean checkout of merged main, run .github/source-visibility.sh apply <full-sha>.
# No arguments checks the deployed setting without changing it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo=turian/torch2fmodel
id=1494958476
die() { echo "$1" >&2; exit 1; }

identity() {
    gh api "repositories/$id" --jq '[.full_name,.default_branch,.visibility] | join(" ")'
}
desired="$repo main public"
current=$(identity)
case "${1:-check}" in
    check) ;;
    apply)
        [[ $# == 2 && $2 =~ ^[0-9a-f]{40}$ ]] || die 'Supply the reviewed full main commit'
        [[ $current == "$repo main private" || $current == "$desired" ]] || die 'Unexpected repository identity'
        [[ $(git rev-parse HEAD) == "$2" ]] || die 'Wrong local commit'
        changes=$(git status --porcelain)
        [[ -z $changes ]] || die 'Use a clean checkout'
        [[ $(gh api "repositories/$id/commits/main" --jq .sha) == "$2" ]] || die 'GitHub main has changed'
        if [[ $current != "$desired" ]]; then
            gh api --method PATCH "repos/$repo" -f visibility=public --silent
        fi
        ;;
    *) die 'Use check or apply <reviewed main commit>' ;;
esac
[[ $(identity) == "$desired" ]] || die 'Public source setting has not converged'
echo "$desired"
