#!/usr/bin/env bash
# Run after upstream-paper.yml has staged Octave, Rust and the three waveform peers.
set -euo pipefail
cd "${RUNNER_TEMP:?}"
export DEVBOX_DATA_DIR="$RUNNER_TEMP/data" DEVBOX_OUT_DIR="$RUNNER_TEMP"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg

echo 'torch2fmodel==0.9.1 --hash=sha256:1d6c42bcde8a061b7a1b1e256d34a9f75c0db0b31b5e5367ce8e32d588b4e6bd' > expected.txt
uv --no-config pip install --python "$(command -v python)" --only-binary=:all: --require-hashes \
    --no-deps -r expected.txt -r "$GITHUB_WORKSPACE/experiments/six-pairs/requirements.lock"
python -I -c 'import torch, torch2fmodel as m; assert torch.__version__ == "2.13.0+cpu" and "site-packages" in m.__file__'

sudo apt-get -qy install --no-install-recommends gtk-doc-tools libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev gstreamer1.0-tools gstreamer1.0-plugins-good
while read -r name repo sha; do
    git init -q "$name"
    git -C "$name" fetch --quiet --depth=1 "https://github.com/$repo.git" "$sha"
    git -C "$name" archive --format=tar "$sha" > "data/extras/$name.tar"
done <<'SOURCES'
sori p14jeffwest/sori-metrics ef86c13e9b3f8cbe82d945a5970c05d25c066a71
peaqb-fast akinori-ito/peaqb-fast 2fa1c8ddf6f4ee30a0ca206944fd7b180f059400
gstpeaq HSU-ANT/gstpeaq 7397e49f5ede2f2429fb78f6663784e548401fec
eaqual spxnn/eaqual 827130680b4871f8eaeb03f3140588e8198bb506
mcgill-audioread jholfelt/PEAQ 362996fd5041c6bfdf9a5d31d5d137d9ce29d512
SOURCES
curl -fsSL --retry 2 --max-time 70 -o data/extras/afsp.tar.gz https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz
curl -fsSL --retry 2 --max-time 70 -o data/extras/peaqb-beta.tar.gz \
    https://raw.githubusercontent.com/ngtrphuong/peaq/4c54fbb9e7080ce93fb83210163674a21dda94e8/peaqb-1.0.beta.tar.gz

uv run --project "$GITHUB_WORKSPACE" --locked --no-sync --python "$(command -v python)" python -Iu \
    "$GITHUB_WORKSPACE/experiments/wheel-probes/matched.py" --engines "$RUNNER_TEMP/engines"
