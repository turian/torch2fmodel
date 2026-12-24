#!/bin/sh
# Fetch the pinned peers into a new directory and build them with release flags.
# Needs git, curl, cargo, a C compiler ($CC, default cc), make, ar, ranlib, ld and uv.
# Usage: sh build.sh /absolute/path/to/new-directory
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
six=$here/../six-pairs
out=${1:?absolute output directory}
CC=${CC:-cc}
mkdir "$out" "$out/src" "$out/bin"
cd "$out/src"

fetch() {
    git init -q "$1"
    git -C "$1" fetch -q --depth=1 "https://github.com/$2.git" "$3"
    git -C "$1" checkout -q --detach FETCH_HEAD
}
fetch audioeval valadaptive/audioeval-rs bc70c427edd30b88ae4ff166aed37781fc072e0b
fetch sori p14jeffwest/sori-metrics ef86c13e9b3f8cbe82d945a5970c05d25c066a71
fetch pyeval peladeaucome/PyEvalAudio f6850b207a15d5722ae988b1eb169e2f8a7ba68e
fetch seabass kwatcharasupat/2f-model 1e4623ed42d0756f41da81a2193624b6e2e0c225
fetch peaqb akinori-ito/peaqb-fast 2fa1c8ddf6f4ee30a0ca206944fd7b180f059400

curl -fsSL -o afsp.tar.gz https://www.mmsp.ece.mcgill.ca/Documents/Downloads/AFsp/AFsp-v9r0.tar.gz
echo "5e9c257e301b34e1fef3130046dcf9df100ac2dcf42db138aba6d6dad619b36a  afsp.tar.gz" | sha256sum -c
tar xzf afsp.tar.gz
chmod -R u+rwX AFsp-v9r0

cp "$here/audioeval_persist.rs" audioeval/crates/2f/examples/persist.rs
(cd audioeval && cargo build -j2 --release --locked -p audioeval-2f --example persist)
cp audioeval/target/release/examples/persist "$out/bin/audioeval"

cp "$here/sori_persist.rs" sori/examples/persist.rs
(cd sori && cargo build -j2 --release --example persist)
cp sori/target/release/examples/persist "$out/bin/sori"

# AFsp ships COPTS=-O. We raise it to -O3.
(
    cd AFsp-v9r0
    mkdir -p lib bin
    for part in libtsp libAO audio/PQevalAudio; do
        make -C "$part" CC="$CC" COPTS="-O3 -std=gnu89 -w"
    done
    cp bin/PQevalAudio "$out/bin/afsp-cli"
    cd audio/PQevalAudio
    $CC -O3 -std=gnu89 -w -I../../include -I. -ICB -Dmain=pq_main -c PQevalAudio.c -o pq_main.o
    $CC -O3 -w "$here/afsp_persist.c" pq_main.o PQeval.o PQnNet.o CB/*.o Misc/*.o MOV/*.o Patt/*.o \
        ../../lib/libAO.a ../../lib/libtsplite.a -lm -o "$out/bin/afsp"
)

# The peaqb-fast archive ships objects built elsewhere.
(
    cd peaqb
    find . \( -name '*.o' -o -name '*.lo' -o -name '*.a' -o -name '*.la' \) -delete
    CC="$CC -std=gnu89 -fcommon -O3 -w" CFLAGS=-O3 ./configure
    make -j2
    cp src/peaqb "$out/bin/peaqb-cli"
)

uv venv -q "$out/seabass-venv"
uv pip install -q --python "$out/seabass-venv/bin/python" --require-hashes --only-binary :all: -r "$six/seabass.lock"
uv venv -q "$out/pyeval-venv"
uv pip install -q --python "$out/pyeval-venv/bin/python" --require-hashes --only-binary :all: --no-deps \
    -r "$six/requirements.lock"
