"""Compare upstream boundary finders on a stereo input with staggered onsets."""
import hashlib
from pathlib import Path
import struct
import subprocess
import wave

from compare import DATA, MANIFEST, record


def write_staggered_wav(root):
    path = root / "staggered.wav"
    with wave.open(str(path), "wb") as f:
        f.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        f.writeframes(struct.pack("<hh", 400, 0) * 4096 + struct.pack("<hh", 400, 400) * 28672)
    return path


def octave_boundary(source, root):
    path = write_staggered_wav(root)
    quoted = lambda p: "'" + str(p).replace("'", "''") + "'"
    expr = (f"addpath(genpath({quoted(source)})); w=PQwavFilePar({quoted(path)}); "
            "b=PQdataBoundary(w,2,0,w.Nframe); printf('RESULT %d %d\\n',b(1),b(2));")
    result = subprocess.check_output(["octave", "--quiet", "--no-gui", "--eval", expr], cwd=root, text=True)
    line = next(line for line in result.splitlines() if line.startswith("RESULT "))
    start, end = map(int, line.split()[1:])
    record(diagnostic="staggered stereo onset", implementation="McGill-audioread-on-Octave",
           wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), start=start, end=end, first_frame=start // 1024)


def rust_boundary(root):
    path = write_staggered_wav(root)
    # Compile only the verbatim private functions from the same verified upstream source.
    name = "audioeval-rs/crates/2f/src/lib.rs"
    content = (DATA / name).read_bytes()
    if hashlib.sha256(content).hexdigest() != MANIFEST["sha256"][name]:
        raise ValueError("Unexpected Rust source for boundary probe")
    src = content.decode()
    start = src.index("fn data_boundaries<")
    end = src.index("#[cfg(test)]", start)
    harness = """
fn main() {
    let pcm = std::fs::read(std::env::args().nth(1).unwrap()).unwrap();
    let mut channels = [Vec::new(), Vec::new()];
    for frame in pcm.chunks_exact(4) {
        for (channel, sample) in channels.iter_mut().zip(frame.chunks_exact(2)) {
            channel.push(f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0);
        }
    }
    let (start, end) = data_boundaries(&channels).unwrap();
    println!("{} {}", start, end);
}
"""
    probe = root / "boundary.rs"
    probe.write_text(src[start:end] + harness)
    exe = root / "boundary"
    subprocess.run(["rustc", probe, "-o", exe], check=True)
    raw = root / "staggered.pcm"
    with wave.open(str(path)) as f:
        raw.write_bytes(f.readframes(f.getnframes()))
    start, end = map(int, subprocess.check_output([exe, raw], text=True).split())
    record(diagnostic="staggered stereo onset", implementation="audioeval-rs",
           wav_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), start=start, end=end, first_frame=start // 1024)
