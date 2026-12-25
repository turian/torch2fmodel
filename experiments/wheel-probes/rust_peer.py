"""audioeval-rs at 48 kHz. Return native mushra_score (clipped to [0, 100]).

Reuse one TwoFModel across sequential calls, including after a native error.
The pipe carries channels first, preserving the input float32 bits.
"""

import struct
import subprocess
import tarfile
import weakref
from pathlib import Path

import numpy as np
from compare import MANIFEST


EXAMPLE = r"""
use audioeval_2f::TwoFModel;
use std::io::{self, BufRead, Read, Write};

fn signal(input: &mut impl Read, channels: usize, len: usize) -> io::Result<Vec<Vec<f32>>> {
    let mut bytes = vec![0; len * 4];
    let mut rows = Vec::new();
    for _ in 0..channels {
        input.read_exact(&mut bytes)?;
        let (samples, _) = bytes.as_chunks::<4>();
        rows.push(samples.iter().copied().map(f32::from_ne_bytes).collect());
    }
    Ok(rows)
}

fn main() -> io::Result<()> {
    let model = TwoFModel::new();
    let mut input = io::stdin().lock();
    while !input.fill_buf()?.is_empty() {
        let mut header = [0usize; 3];
        for field in &mut header {
            let mut bytes = [0; 4];
            input.read_exact(&mut bytes)?;
            *field = u32::from_ne_bytes(bytes) as usize;
        }
        let [channels, nr, np] = header;
        let reference = signal(&mut input, channels, nr)?;
        let degraded = signal(&mut input, channels, np)?;
        match model.run(&reference, &degraded) {
            Ok(result) => println!("{}", result.mushra_score),
            Err(error) => println!("error {error:?}"),
        }
        io::stdout().flush()?;
    }
    Ok(())
}
"""


def prepare(engines: Path, scratch: Path, *, release: bool = False):
    source = engines / "rust"
    pin = MANIFEST["revisions"]["audioeval-rs"]
    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != pin:
        raise ValueError(f"Expected audioeval-rs {pin}")

    checkout = scratch / "audioeval"
    archive = scratch / "audioeval.tar"
    subprocess.run(["git", "-C", source, "archive", "--output", archive, pin], check=True)
    with tarfile.open(archive) as committed:
        committed.extractall(checkout, filter="data")
    (checkout / "crates/2f/examples/wheel_probe.rs").write_text(EXAMPLE)
    target = scratch / "target"
    subprocess.run(
        ["cargo", "build", "--locked", "--target-dir", target,
         "--package", "audioeval-2f", "--example", "wheel_probe", *(["--release"] if release else [])],
        cwd=checkout, check=True,
    )
    worker = subprocess.Popen(
        [target / ("release" if release else "debug") / "examples/wheel_probe"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )

    def score(ref, pred) -> float:
        if any(x.ndim != 2 or x.dtype != np.float32 for x in (ref, pred)):
            raise ValueError("Expected float32 (channels, samples)")
        if ref.shape[0] not in (1, 2) or ref.shape[0] != pred.shape[0]:
            raise ValueError("Expected matching mono or stereo inputs")
        worker.stdin.write(struct.pack("=III", *ref.shape, pred.shape[1]))
        worker.stdin.write(ref.tobytes())
        worker.stdin.write(pred.tobytes())
        worker.stdin.flush()
        reply = worker.stdout.readline().decode().strip()
        if not reply:
            raise RuntimeError(f"audioeval-rs exited with status {worker.wait()}")
        if reply.startswith("error "):
            raise RuntimeError(reply)
        return float(reply)

    def close():
        worker.stdin.close()
        worker.stdout.close()
        worker.wait()

    weakref.finalize(score, close)
    return score
