use audioeval_2f::TwoFModel;
use std::{env, fs, io};

fn stereo_pcm(path: &str) -> io::Result<[Vec<f32>; 2]> {
    let bytes = fs::read(path)?;
    if bytes.len() % 4 != 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated stereo PCM16"));
    }
    let mut channels = [Vec::new(), Vec::new()];
    for frame in bytes.chunks_exact(4) {
        for (channel, sample) in channels.iter_mut().zip(frame.chunks_exact(2)) {
            channel.push(f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0);
        }
    }
    Ok(channels)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args().collect();
    let result = TwoFModel::new().run(&stereo_pcm(&args[1])?, &stereo_pcm(&args[2])?)?;
    println!("{} {} {} {}", result.mushra_score, result.raw_mushra_score, result.avg_mod_diff1, result.adb);
    Ok(())
}
