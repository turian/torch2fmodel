#!/usr/bin/env bash
# Reconcile only this project's GitHub name and description from reviewed main.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
id=1494958476
owner=turian-2027
name=torch2fmodel
description='The 2f-model in native PyTorch for aligned 48 kHz audio. Mono and stereo, CPU and CUDA batches, waveform autograd.'
endpoint="repositories/$id"

read_identity() {
    gh api "$endpoint" --jq 'select(.id == 1494958476 and .owner.login == "turian-2027" and .private and .default_branch == "main") | [.name,.description] | @tsv'
}

current=$(read_identity)
case "${current%%$'\t'*}" in
    2f-model|torch2fmodel) ;;
    *) echo "Unexpected identity, owner, visibility or default branch" >&2; exit 1 ;;
esac
case "${1:---check}" in
    --check) ;;
    --apply)
        repo="$owner/${current%%$'\t'*}"
        script=scripts/repository-identity.sh
        reviewed=$(gh api "repos/$repo/contents/$script?ref=main" --jq .sha)
        [[ "$reviewed" == "$(git hash-object "$script")" ]] || {
            echo "Only the script on merged main may apply this change" >&2
            exit 1
        }
        if [[ "$current" != "$name"$'\t'"$description" ]]; then
            gh api -X PATCH "repos/$repo" -f name="$name" -f description="$description" --silent
        fi
        ;;
    *) echo 'Usage: scripts/repository-identity.sh [--check|--apply]' >&2; exit 2 ;;
esac
[[ "$(read_identity)" == "$name"$'\t'"$description" ]] || {
    echo "GitHub name or description differs from the reviewed setting" >&2
    exit 1
}
gh api "repos/$owner/$name" --jq 'select(.id == 1494958476) | .html_url' | grep -Fx "https://github.com/$owner/$name"
