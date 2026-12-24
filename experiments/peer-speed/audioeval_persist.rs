//! Arguments: reference and test paths, pair after pair. Each input line lists pair indices to score.
use audioeval_2f::TwoFModel;
use std::{env, fs, io, io::BufRead};

fn pcm(path: &str) -> Vec<Vec<f32>> {
    let bytes = fs::read(path).unwrap();
    // The driver stages canonical 44-byte headers.
    let mut channels = vec![Vec::new(), Vec::new()];
    for frame in bytes[44..].chunks_exact(4) {
        for (channel, sample) in channels.iter_mut().zip(frame.chunks_exact(2)) {
            channel.push(f32::from(i16::from_le_bytes([sample[0], sample[1]])) / 32768.0);
        }
    }
    channels
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let model = TwoFModel::new();
    let pairs: Vec<_> = args.chunks(2).map(|p| (pcm(&p[0]), pcm(&p[1]))).collect();
    for line in io::stdin().lock().lines() {
        for index in line.unwrap().split_whitespace() {
            let (reference, test) = &pairs[index.parse::<usize>().unwrap()];
            print!("{} ", model.run(reference, test).unwrap().mushra_score);
        }
        println!();
    }
}
