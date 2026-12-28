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
# Read main as a stranger would: no token, and no user, system or checkout git settings.
remote=$(env -i PATH="$PATH" HOME=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 \
    git -C / ls-remote "https://github.com/$repo.git" refs/heads/main) || die "An anonymous reader cannot read $repo"
sha=${remote%%[!0-9a-f]*}
[[ $sha =~ ^[0-9a-f]{40}$ ]] || die 'The anonymous read returned no main commit'
[[ ${1:-check} != apply || $sha == "$2" ]] || die "The anonymous read of main is not at $2"
echo "RECEIPT source-visibility repo=$repo visibility=public anonymous_main=$sha checked_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
