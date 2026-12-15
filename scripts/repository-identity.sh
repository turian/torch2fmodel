#!/usr/bin/env bash
# Reconcile this project's owner, name and description from merged main.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
id=1494958476
source_repo=turian-2027/2f-model
owner=turian
name=torch2fmodel
destination="$owner/$name"
description='The 2f-model in native PyTorch for aligned 48 kHz audio. Mono and stereo, CPU and CUDA batches, waveform autograd.'
endpoint="repositories/$id"

read_identity() {
    gh api "$endpoint" --jq 'select(.id == 1494958476 and (.private or .full_name == "turian/torch2fmodel") and .default_branch == "main") | [.full_name,.description] | @tsv'
}

current=$(read_identity)
repo=${current%%$'\t'*}
case "$repo" in
    "$source_repo"|"$destination") ;;
    *) echo "Unexpected project identity, visibility or default branch" >&2; exit 1 ;;
esac
case "${1:---check}" in
    --check) ;;
    --apply)
        script=scripts/repository-identity.sh
        reviewed=$(gh api "$endpoint/contents/$script?ref=main" --jq .sha)
        [[ "$reviewed" == "$(git hash-object "$script")" ]] || {
            echo "Only the script on merged main may apply this change" >&2
            exit 1
        }
        if [[ "$repo" == "$source_repo" ]]; then
            [[ "$(gh api user --jq .login)" == "$owner" ]] || {
                echo "Use the destination owner's authenticated account" >&2
                exit 1
            }
            gh api -X POST "repos/$source_repo/transfer" -f new_owner="$owner" -f new_name="$name" --silent
            # A transfer can finish asynchronously. Poll only the immutable ID.
            for delay in 1 2 4 8 15 30; do
                sleep "$delay"
                current=$(read_identity) || continue
                [[ "${current%%$'\t'*}" == "$destination" ]] && break
            done
        fi
        current=$(read_identity)
        [[ "${current%%$'\t'*}" == "$destination" ]] || {
            echo "Transfer pending or unexpected identity. Reconcile on GitHub before another apply." >&2
            exit 1
        }
        if [[ "$current" != "$destination"$'\t'"$description" ]]; then
            gh api -X PATCH "repos/$destination" -f description="$description" --silent
        fi
        ;;
    *) echo 'Usage: scripts/repository-identity.sh [--check|--apply]' >&2; exit 2 ;;
esac
[[ "$(read_identity)" == "$destination"$'\t'"$description" ]] || {
    echo "GitHub owner, name or description differs from the reviewed setting" >&2
    exit 1
}
gh api "repos/$destination" --jq 'select(.id == 1494958476) | .html_url' | grep -Fx "https://github.com/$destination"
