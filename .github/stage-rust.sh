#!/usr/bin/env bash
# Carry the repository pin into the separately staged source directories.
set -euo pipefail
cd "${GITHUB_WORKSPACE:?}"
version=$(python3 -I -c 'import tomllib; print(tomllib.load(open("rust-toolchain.toml", "rb"))["toolchain"]["channel"])')
[[ "$version" =~ ^[0-9]+[.][0-9]+[.][0-9]+$ ]]
rustup toolchain install "$version" --profile minimal
rustc "+$version" -vV
echo "RUSTUP_TOOLCHAIN=$version" >> "${GITHUB_ENV:?}"
