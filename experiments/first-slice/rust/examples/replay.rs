// Read decoded stereo PCM16 represented as little-endian interleaved samples.
use std::{env, fs, io};

fn main() -> io::Result<()> {
    for path in env::args().skip(1) {
        let bytes = fs::read(path)?;
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "partial stereo pair"));
        }
        let mut left = Vec::with_capacity(bytes.len() / 4);
        let mut right = Vec::with_capacity(bytes.len() / 4);
        for pair in bytes.chunks_exact(4) {
            left.push(i16::from_le_bytes([pair[0], pair[1]]));
            right.push(i16::from_le_bytes([pair[2], pair[3]]));
        }
        match pcm_start::publications_start(&left, &right).expect("channels decoded in pairs") {
            Some(hit) => println!("[{},{}]", hit.sample, hit.frame),
            None => println!("null"),
        }
    }
    Ok(())
}
