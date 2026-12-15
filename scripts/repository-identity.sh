#!/usr/bin/env bash
# Update the GitHub About section from the reviewed settings on main.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
repo=turian/torch2fmodel
endpoint=repositories/1494958476
description='The 2f-model for audio quality assessment in PyTorch. We reproduce all 182 published SASSEC scores to three decimals and check 2,748 frames from six pairs against McGill PEAQ Basic. CPU and CUDA batches support waveform gradients.'
homepage='https://github.com/turian/torch2fmodel/blob/main/docs/verification.md'

read_about() {
    gh api "$endpoint" --jq '
      if .id == 1494958476 and .full_name == "turian/torch2fmodel" and
         .default_branch == "main" and .visibility == "public"
      then [.description, .homepage] | @tsv
      else error("Unexpected repository identity, default branch or visibility") end'
}

expected="$description"$'\t'"$homepage"
case "${1:---check}" in
    --check) ;;
    --apply)
        script=scripts/repository-identity.sh
        reviewed=$(gh api "$endpoint/contents/$script?ref=main" --jq .sha)
        [[ "$reviewed" == "$(git hash-object "$script")" ]] || {
            echo "Only the script on merged main may apply this change" >&2
            exit 1
        }
        gh api "$endpoint/contents/docs/verification.md?ref=main" --silent
        current=$(read_about)
        if [[ "$current" != "$expected" ]]; then
            gh api -X PATCH "repos/$repo" -f description="$description" -f homepage="$homepage" --silent
        fi
        ;;
    *) echo 'Usage: scripts/repository-identity.sh [--check|--apply]' >&2; exit 2 ;;
esac
[[ "$(read_about)" == "$expected" ]] || {
    echo "GitHub description or verification link differs from the reviewed setting" >&2
    exit 1
}
echo "https://github.com/$repo"
